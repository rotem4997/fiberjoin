"""Cut the papyrus to either side of a gap out of surface volumes, straightened so that rows run along the fibres."""

import copy
import json
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from fiberjoin.segment import View, _read
from scipy.ndimage import gaussian_filter, gaussian_filter1d, uniform_filter1d

PIXEL_UM = 9.362  # the grid the networks were trained on, across the fibres and in depth
BANDS = 8  # rows of half a millimetre, counted from the gap
DEEP_MM = 4.0
DEPTHS = 15
SEARCH = 138  # sideways search, in pixels: 1.3 mm
CONTEXT = 192
MIDDLE_LAYER = {28: 13, 31: 15, 33: 16, 109: 13}  # where the sheet lies in the published surface volumes


@dataclass(frozen=True)
class Strip:
    fibres: np.ndarray  # depth, band, place along the edge
    covered: np.ndarray  # band, place: share that holds papyrus
    margin: int  # places before the strip proper begins


def finer(segment):
    """The same segment one level finer, with every layer."""
    fine = copy.copy(segment)
    fine.level, fine.layer_step, fine._chunks = segment.level - 1, 1, OrderedDict()
    fine.meta = json.loads(_read(fine.volume, f"{fine.level}/.zarray", fine.cache))
    fine.shape = tuple(fine.meta["shape"])
    return fine


def window(view, u, v, height, width):
    """A window that may reach past the edges of the canvas. What lies outside is 0."""
    top, left, bottom, right = max(u, 0), max(v, 0), min(u + height, view.length), min(v + width, view.width)
    out = np.zeros((view.seg.shape[0], height, width), np.uint8)
    if bottom > top and right > left:
        out[:, top - u : bottom - u, left - v : right - v] = view.window(top, left, bottom - top, right - left)
    view.seg._chunks.clear()
    return out


def cut(layers, margin, layer_um, at_um=None):
    """Follow the sheet's own depth, then average the layers around it into bands. at_um: stay at this distance from the mesh instead."""
    count = layers.shape[0]
    middle = MIDDLE_LAYER.get(count, count // 2)
    if count > 100:  # thin layers: average them in fours
        layers = layers[: count // 4 * 4].reshape(count // 4, 4, *layers.shape[1:]).mean(1, dtype=np.float32)
        layer_um *= 4
        count, middle = len(layers), MIDDLE_LAYER.get(count, count // 8)
    _, height, width = layers.shape
    rows, columns = height // 8, width // 8
    coarse = layers[:, : rows * 8, : columns * 8].reshape(count, rows, 8, columns, 8).mean((2, 4), dtype=np.float32)
    coarse = np.stack([gaussian_filter(layer, 4) for layer in coarse])
    near_middle = np.exp(-0.5 * ((np.arange(count) - middle) / 3.5) ** 2)[:, None, None].astype(np.float32)
    depth = gaussian_filter(np.argmax((coarse - coarse.min(0)) * near_middle, 0).astype(np.float32), 3)
    row, column = np.minimum(np.arange(height) // 8, rows - 1), np.minimum(np.arange(width) // 8, columns - 1)
    depth = np.rint(depth)[row][:, column]
    if at_um is not None:
        depth = np.full((height, width), middle + at_um / layer_um)

    held = layers[middle] > 0
    edges = np.linspace(0, height, BANDS + 1).round().astype(int)
    per_band = lambda a: np.add.reduceat(a, edges[:-1], 0)
    weight = per_band(held.astype(np.float32))
    fibres = np.zeros((DEPTHS, BANDS, width), np.float32)
    for d in range(DEPTHS):
        z = np.clip(depth + (d - DEPTHS // 2) * PIXEL_UM / layer_um, 0, count - 1)
        below = np.minimum(z.astype(int), count - 2)
        part = (z - below).astype(np.float32)
        lower, upper = (np.take_along_axis(layers, i[None], 0)[0] for i in (below, below + 1))
        fibres[d] = per_band((lower * (1 - part) + upper * part) * held)
    covered = (weight / np.diff(edges)[:, None]).astype(np.float16)
    return Strip((fibres / np.maximum(weight, 1)).astype(np.float32), covered, margin)


@dataclass(frozen=True)
class Gap:
    """A gap in a traced sheet, in pixels of the source segment, as fiberjoin gives it."""

    side: str
    edge: int
    centre: int
    gap_mm: float
    strip_mm: tuple  # width along the gap and height away from it that fiberjoin compared

    @property
    def upright(self):
        """Whether the fibres that cross the gap run along the roll."""
        return self.side in ("below", "above")


def published(segment, side, first, left, height, width, beyond_gap):
    """The layers of a published surface volume in one place, a level finer than the segment, and how thick a layer is."""
    return placed(finer(segment), segment, side, first, left, height, width), segment.voxel_um


def placed(fine, segment, side, first, left, height, width):
    """A window of a segment with pixels half the size, counted from the segment's own far end."""
    view = View(fine, side)
    spare = view.length - 2 * View(segment, side).length if view.flip else 0
    return window(view, first + spare, left, height, width)


def both_sides(source, candidates, gap, layers=published, at_um=None):
    """The strip before the gap, and for each candidate the strip where the source would carry on.

    Also the width of the strip and the size of a pixel in mm. Places are the ones fiberjoin compares.
    `layers` gives the papyrus at a place. at_um: read the candidates at this fixed distance from their meshes, not where the papyrus is brightest.
    """
    pixel = source.px_mm
    width, height, across = (round(mm / pixel) for mm in (*gap.strip_mm, gap.gap_mm))
    fine_pixel = pixel / 2
    deep = round(DEEP_MM / fine_pixel)
    before = round(CONTEXT * PIXEL_UM / 1000 / fine_pixel) + 2
    beside = round((1.3 + CONTEXT * PIXEL_UM / 1000 + 0.1) / fine_pixel)

    view = View(source, gap.side)
    u, v = view.from_pixel(*((gap.centre, gap.edge) if view.swap else (gap.edge, gap.centre)))
    beyond = carried_on(view, u, v, height, u + across + height / 2)

    def strip(segment, first, left, margin, beyond_gap):
        found, layer_um = layers(segment, gap.side, first, left, deep, 2 * width + 2 * margin, beyond_gap)
        return cut(found if beyond_gap else found[:, ::-1], margin, layer_um, at_um if beyond_gap else None)

    near = strip(source, 2 * (u + 1) - deep, 2 * (v - width // 2) - before, before, False)
    far = []
    for candidate in candidates:
        there = View(candidate, gap.side)
        a, b = there.from_pixel(*candidate.nearest(beyond)[1])
        a = int(np.clip(round(a - height / 2), 0, max(there.length - height, 0)))
        b = int(np.clip(round(b - width / 2), 0, max(there.width - width, 0)))
        far.append(strip(candidate, 2 * a, 2 * b - beside, beside, True))
    return near, far, 2 * width, fine_pixel


def carried_on(view, u, v, height, to):
    """Where the source mesh would be further on if it ran straight."""
    rows = np.arange(u + 1 - height, u + 1, view.seg.per_node)
    nodes = [(row, node) for row in rows if (node := view.node(row, v)) is not None]
    if len(nodes) < 4:
        raise ValueError("the source mesh has a hole at the edge")
    at = np.array([row for row, _ in nodes])
    slope, middle = np.polyfit(at - at.mean(), np.array([node for _, node in nodes]), 1)
    return slope * (to - at.mean()) + middle


def moved(a, by):
    by = np.clip(by, 0, a.shape[-1] - 1.001)
    left = by.astype(int)
    part = (by - left).astype(np.float32)
    return a[..., left] * (1 - part) + a[..., left + 1] * part


def alike(a, b):
    """Correlation of two rows around every place."""
    mean = lambda x: uniform_filter1d(x, 81, axis=-1)
    ma, mb = mean(a), mean(b)
    return (mean(a * b) - ma * mb) / np.sqrt(np.maximum((mean(a * a) - ma**2) * (mean(b * b) - mb**2), 1e-6))


def smoothest(likeness, cost=0.02):
    """The row to be in at every column, moving by at most one from each to the next."""
    rows, columns = likeness.shape
    total, came = likeness[:, 0].copy(), np.zeros(likeness.shape, int)
    for j in range(1, columns):
        ways = np.stack([np.r_[-9, total[:-1]] - cost, total, np.r_[total[1:], -9] - cost])
        step = ways.argmax(0)
        came[:, j] = np.arange(rows) + step - 1
        total = ways.max(0) + likeness[:, j]
    path = [int(total.argmax())]
    for j in range(columns - 1, 0, -1):
        path.append(came[path[-1], j])
    return np.array(path[::-1])


def along_fibres(strip, pixel_mm):
    """The strip on the networks' grid with each band moved so that a fibre keeps its place, and how much it leans.

    The lean is in pixels a band, going away from the gap.
    """
    scale = pixel_mm * 1000 / PIXEL_UM
    width = strip.fibres.shape[-1]
    count = int((width - 1) * scale) + 1
    at = np.arange(count) / scale
    regrid = lambda rows: np.stack([np.interp(at, np.arange(width), row) for row in rows])

    fibres, held = strip.fibres[1:13], (strip.covered > 0.5).astype(np.float32)
    covered = regrid(strip.covered.astype(np.float32)) > 0.5
    if scale < 0.95:
        fibres = gaussian_filter1d(fibres, 0.35, axis=2)
    fibres = fibres * held
    around = gaussian_filter1d(held, 14 / scale, axis=1)
    detail = (fibres - gaussian_filter1d(fibres, 14 / scale, axis=2) / np.maximum(around, 0.1)) * held
    even = lambda q: np.clip(q / (q[held > 0].std() + 1e-6), -4, 4)
    bands = np.stack([regrid(even(q)) for q in detail]).astype(np.float32)

    traits = []
    for fine, coarse in ((1, 5), (2, 12)):
        for top, bottom in ((0, 3), (3, 5), (5, 7), (7, 9), (9, 12)):
            layer = bands[top:bottom].mean(0)
            layer = gaussian_filter1d(layer, fine, axis=1) - gaussian_filter1d(layer, coarse, axis=1)
            traits.append(np.clip(layer / (layer[covered].std() + 1e-6), -3, 3) * covered)
    traits = np.array(traits, np.float32)

    start = np.arange(count, dtype=float)
    place, out = start.copy(), [bands[:, 0]]
    for band in range(BANDS - 1):
        likeness = np.stack([
            alike(traits[:, band], moved(traits[:, band + 1], start + s))[:, ::16].mean(0) - 1e-3 * abs(s)
            for s in range(-8, 9)
        ])
        path = smoothest(likeness) - 8.0
        lean = gaussian_filter1d(np.interp(start, np.arange(len(path)) * 16, path), 40)
        place = place + np.interp(place, start, lean)
        out.append(moved(bands[:, band + 1], place))
    return np.stack(out, 1), gaussian_filter1d((place - start) / 7, 60)
