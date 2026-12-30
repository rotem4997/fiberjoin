"""Put the pieces of a cut trace back together.

A sheet-switch checker such as OneSheet cuts a trace where it may jump to another sheet. Some cuts are false alarms.
Every pair of pieces that face each other is tested here from both sides, and joined only when both sides agree. Pairs
where only the two sides taken together are convincing are reported apart, as likely.
"""
from __future__ import annotations

import io
import json
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates, uniform_filter
from scipy.spatial import cKDTree

from .core import MIN_CONFIDENCE, SAME_UM, Params, combine
from .extend import ROWS, CT, extend
from .match import match
from .segment import Segment, _read, median_step

# width x strip height in mm, with the block and sideways search that fit them. All are tried on every pair.
SIZES = {
    "6x2": dict(width=6.0, strip=2.0, block=2.0, max_shift=0.4),
    "4x1.5": dict(width=4.0, strip=1.5, block=1.5, max_shift=0.3),
    "3x1.5": dict(width=3.0, strip=1.5, block=1.1, max_shift=0.3),
    "3x1": dict(width=3.0, strip=1.0, block=1.1, max_shift=0.3),
    "2x1": dict(width=2.0, strip=1.0, block=0.75, max_shift=0.2),
    "2x0.6": dict(width=2.0, strip=0.6, block=0.75, max_shift=0.2),
}
MAX_GAP_MM = 1.55
# A link must survive small moves of the strips, in pixels: along the cut, and back from it. The papyrus is the same.
SHIFTS = ((-2, 0), (-1, 0), (1, 0), (2, 0), (0, 1), (0, 2))
COVER = 0.7  # share of both strips that must lie on their own piece
LAYERS, TILE = 28, 128


def read_mesh(path, cache=None):
    planes = [_read(str(path), f"{axis}.tif", cache) for axis in "xyz"]
    if None in planes:
        raise FileNotFoundError(f"{path}: x.tif, y.tif and z.tif are required")
    return np.stack([tifffile.imread(io.BytesIO(p)) for p in planes], -1).astype(float)


def node_spacing(xyz, path, cache=None):
    """Voxels between neighbouring nodes: what meta.json says, unless the mesh itself is clearly different."""
    ok = (xyz > 0).all(-1)
    real = median_step(np.linalg.norm(np.diff(xyz, axis=1), axis=-1)[ok[:, 1:] & ok[:, :-1]], path)
    meta = _read(str(path), "meta.json", cache)
    scale = json.loads(meta).get("scale") if meta else None
    return 1 / scale[1] if scale and abs(scale[1] * real - 1) < 0.2 else real


def find_pieces(folder):
    found = sorted({f.parent for f in Path(folder).rglob("x.tif")})
    if not found:
        raise FileNotFoundError(f"no tifxyz pieces under {folder}")
    names = [f.name.removesuffix(".tifxyz") for f in found]
    if len(set(names)) < len(names):
        raise ValueError("two pieces have the same folder name")
    return dict(zip(names, found))


def label_nodes(trace, pieces):
    """Number of the piece (from 1) that each trace node went to, 0 for none. Pieces must keep the trace's nodes."""
    valid = (trace > 0).all(-1)
    where, tree = np.argwhere(valid), cKDTree(trace[valid])
    labels = np.zeros(trace.shape[:2], int)
    for k, (name, path) in enumerate(pieces.items(), 1):
        p = read_mesh(path)
        d, i = tree.query(p[(p > 0).all(-1)])
        if not len(d) or np.median(d) > 1:
            raise ValueError(f"{name} is not a piece of this trace")
        labels[tuple(where[i[d <= 1]].T)] = k
    return labels


def facing(labels, node_mm, height_mm, width_mm, cover=COVER):
    """Best place for a strip on each ordered pair of pieces: (a, b, side) -> (edge node, centre node, gap in nodes)."""
    h, w = max(int(round(height_mm / node_mm)), 1), max(int(round(width_mm / node_mm)), 1)
    out = {}
    for side in ("below", "above", "right", "left"):
        grid = labels if side in ("below", "above") else labels.T
        if side in ("above", "left"):
            grid = grid[::-1]
        reach, box = int(MAX_GAP_MM / node_mm), {}
        for i in np.unique(grid[grid > 0]):
            rows, cols = np.nonzero(grid == i)
            if len(rows) >= h * w * 0.6:
                box[i] = rows.min(), rows.max(), cols.min(), cols.max()
        for a, (top, bottom, left, right) in box.items():
            # everything that can face `a` lies in this window
            r0, c0 = max(top - 3 * h, 0), max(left - w, 0)
            part = grid[r0 : bottom + reach + 4 * h, c0 : right + w + 1]
            near = uniform_filter((part == a).astype("f4"), (h, w), mode="constant")
            for b in np.unique(part[part > 0]):
                if b == a or b not in box:
                    continue
                far = uniform_filter((part == b).astype("f4"), (h, w), mode="constant")
                for g in range(1, reach + 1):
                    s = h + g
                    if 2 * h + s >= len(part):
                        break
                    both = np.minimum(near[h : -s - h], far[h + s : -h])
                    if both.max() >= cover:
                        i, j = np.unravel_index(both.argmax(), both.shape)
                        edge = r0 + i + h + h // 2 - 1
                        out[int(a), int(b), side] = (int(len(grid) - 1 - edge if side in ("above", "left") else edge), int(c0 + j), g)
                        break
    return out


class Renderer:
    """CT layers around a mesh, sampled one step of the scan apart, on the pixel grid the other segments use."""

    def __init__(self, xyz, per_node, ct, scale):
        self.ok, self.ct, self.scale = (xyz > 0).all(-1), ct, scale
        self.shape = tuple(int(round(n * per_node)) for n in self.ok.shape)
        self.per = np.array(self.shape) / self.ok.shape
        holes = np.where(self.ok[..., None], xyz, np.float32(np.nan))
        with np.errstate(invalid="ignore", divide="ignore"):
            normal = np.cross(np.gradient(holes, axis=0), np.gradient(holes, axis=1))
            normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        # nodes at a rim have no centred normal, and holes no position: borrow both from the nearest node that has one
        self.normal = self._fill(normal, np.isnan(normal).any(-1))
        self.xyz = self._fill(xyz, ~self.ok)

    @staticmethod
    def _fill(a, missing):
        return a[tuple(distance_transform_edt(missing, return_distances=False, return_indices=True))]

    def tile(self, i, j):
        g = np.mgrid[i * TILE : (i + 1) * TILE, j * TILE : (j + 1) * TILE]
        q = (g + 0.5) / self.per[:, None, None]
        row, col = (np.minimum(q[k].astype(int), self.ok.shape[k] - 1) for k in (0, 1))
        inside = self.ok[row, col] & (g[0] < self.shape[0]) & (g[1] < self.shape[1])
        if not inside.any():
            return None
        p, n = (np.stack([map_coordinates(a[..., d], q, order=1, mode="nearest") for d in range(3)], -1)[inside]
                for a in (self.xyz, self.normal))
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        t = np.arange(LAYERS) - (LAYERS - 1) / 2
        # the scan is read one level coarser than it is given, at the pixel size of the strips
        at = ((p[None] * self.scale + t[:, None, None] * n[None]) + 0.5) / 2 - 0.5
        out = np.zeros((LAYERS, TILE, TILE), np.uint8)
        out[:, inside] = np.clip(np.round(self.ct.sample(at)), 1, 255).astype(np.uint8)
        return out


class RenderedSegment(Segment):
    """A segment without a surface volume. Each tile is built from the scan when it is first needed, and kept on disk."""

    _open = OrderedDict()  # the renderers in use; they are large, so only a few stay

    def __init__(self, name, mesh, voxel_um, level, ct_url, scale, cache, folder):
        base, lev = ct_url.rstrip("/").rsplit("/", 1)
        if not lev.isdigit():
            raise ValueError("ct must end with its level, such as volume.zarr/0")
        self.scan, self.scale, self.folder = f"{base}/{int(lev) + 1}", scale, Path(folder) / name / str(level)
        xyz = read_mesh(mesh, cache)
        per_node = node_spacing(xyz, mesh, cache) / 2**level
        shape = [LAYERS, *(int(round(n * per_node)) for n in xyz.shape[:2])]
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / ".zarray").write_text(json.dumps(_zarray(shape)))
        super().__init__(name, mesh, str(self.folder.parent), voxel_um, level, cache)

    def _chunk(self, i, j):
        f = self.folder / f"0.{i}.{j}"
        if not f.exists():
            with _LOCK:
                if self.folder in self._open:
                    self._open.move_to_end(self.folder)
                else:
                    if "scan" not in self._open or self._open["scan"].url != self.scan:
                        self._open["scan"] = CT(self.scan, 1.0, self.cache)
                    self._open[self.folder] = Renderer(self.xyz, self.per_node, self._open["scan"], self.scale)
                self._open.move_to_end("scan")
                while len(self._open) > 5:
                    self._open.popitem(last=False)
                r = self._open[self.folder]
            a = r.tile(i, j)
            tmp = f"{f}.{os.getpid()}.{threading.get_ident()}"
            (np.zeros((LAYERS, TILE, TILE), np.uint8) if a is None else a).tofile(tmp)
            os.replace(tmp, f)
        return super()._chunk(i, j)


_STATE, _LOCK = {}, threading.Lock()


def _take(state):
    _STATE.update(state)


def _workers(n):
    """A pool whose workers hold what _STATE holds now, also where they start as new processes: macOS, Windows, Linux from Python 3.14."""
    return ProcessPoolExecutor(n, initializer=_take, initargs=(dict(_STATE),))


def _zarray(shape):
    return dict(zarr_format=2, shape=shape, chunks=[LAYERS, TILE, TILE], dtype="|u1", compressor=None, fill_value=0,
                order="C", filters=None, dimension_separator=".")


def _render(job):
    i, j, path = job
    if not Path(path).exists():
        a = _STATE["renderer"].tile(i, j)
        if a is not None:
            tmp = f"{path}.{os.getpid()}"
            a.tofile(tmp)
            os.replace(tmp, path)


def surface_volume(xyz, per_node, level, ct_url, scale, cache, out, workers):
    """Write the surface volume of a trace that has none. Finished tiles are kept, so it can be resumed."""
    base, lev = ct_url.rstrip("/").rsplit("/", 1)
    if not lev.isdigit():
        raise ValueError("ct must end with its level, such as volume.zarr/0")
    r = Renderer(xyz, per_node, CT(f"{base}/{int(lev) + 1}", 1.0, cache), scale)
    d = Path(out) / str(level)
    d.mkdir(parents=True, exist_ok=True)
    meta = _zarray([LAYERS, *r.shape])
    f = d / ".zarray"
    if f.exists() and json.loads(f.read_text())["shape"] != meta["shape"]:
        raise ValueError(f"{out} holds the surface volume of another trace")
    f.write_text(json.dumps(meta))
    _STATE["renderer"] = r
    jobs = [(i, j, str(d / f"0.{i}.{j}")) for i in range(-(-r.shape[0] // TILE)) for j in range(-(-r.shape[1] // TILE))]
    with _workers(workers) as pool:
        list(pool.map(_render, jobs, chunksize=8))
    del _STATE["renderer"]  # it is large, and the tests do not need it
    return str(out)


def _test(job):
    a, b, side, size, edge, centre, gap_mm, ref, (along, back) = job
    segs, trace, ct = _STATE["segments"], _STATE["trace"], _STATE["ct"]
    edge, centre = edge + (back if side in ("above", "left") else -back), centre + along
    gap_mm += back * trace.px_mm
    row = dict(source=a, target=b, side=side, size=size, edge=edge, centre=centre, gap_mm=round(gap_mm, 2))
    try:
        r = match(trace, edge, centre, side, gap_mm, [*segs, trace], replace(Params(), **SIZES[size]), ct=ct, ref=ref, measure_from=_beyond(trace, side, edge, centre, gap_mm, SIZES[size]["width"]),
                  least_rows=_STATE.get("least_rows", ROWS))
    except ValueError as e:
        return {**row, "error": str(e)}
    if r["extension"] != "followed" or trace.name not in r["order"]:
        return {**row, "error": "the far side could not be measured"}
    own = next(c for c in r["candidates"] if c["name"] == trace.name)
    return {**row, "verdict": r["verdict"], "confidence": r["confidence"], "winner": r["order"][0],
            "same": r["order"][0] == trace.name or trace.name in r["same_place"],
            "strength": own["strength"], "from_extension_um": own["from_extension_um"], "same_place": r["same_place"],
            "touches": own["touches"],
            "candidates": {c["name"]: [c["strength"], c["from_extension_um"]] for c in r["candidates"]},
            "from_trace_um": {c["name"]: c["measured_um"] for c in r["candidates"]}}


def _beyond(trace, side, edge, centre, gap_mm, width_mm):
    """Nodes of the trace just beyond the gap."""
    away = edge + (1 if side in ("below", "right") else -1) * (int(round(gap_mm / trace.px_mm)) + 3)
    half = width_mm / trace.px_mm / 2
    along = np.arange(int(centre - half), int(centre + half), 5)
    found = (trace.node(*((away, v) if side in ("below", "above") else (v, away))) for v in along)
    return np.array([q for q in found if q is not None])


# Where two sheets touch at the cut, following the scan over the narrow cut alone lands on the trace whichever sheet it
# takes, and so does the wrong neighbour. So the scan is followed again, on a fine grid, from some way before the cut to as
# far beyond it, where the sheets have parted again. A wide strip slips to a touching sheet less easily than a narrow one,
# so only the widest strips that could be tested from both pieces are used.
BEFORE_MM, FINE_VOXELS, STAYS_UM, LOST_UM = (0.3, 0.5, 0.8), 5, 45.0, 300.0
ALONE_UM = 35.0  # nearer than this, it is enough for `likely` where the other tests left the pair open; and small patches
# have to stay this near to stay linked at all: they hold fewer strips, so more hangs on this one question
LEAST_ROWS = 8  # following rests on fewer rows of a small piece, rather than not asking: from before the cut always, and in
# the tests at the cut for small patches
NOT_ASKED = "too little mesh"  # following needs some mesh behind its start; without it there is no answer, neither yes nor no


def _from_before(job):
    """How far from the trace, in um, the scan leads when it is followed from before the cut to as far beyond it. job: as
    for _test(), then the distance in mm. None: it could not be followed."""
    *test, before = job
    _, _, side, size, edge, centre, gap_mm = test[:7]
    trace, ct = _STATE["trace"], _STATE["ct"]
    back = int(round(before / trace.px_mm)) * (1 if side in ("above", "left") else -1)
    usual, ct.node_voxels = ct.node_voxels, min(ct.node_voxels, FINE_VOXELS)
    try:
        led, _ = extend(trace, edge + back, centre, side, gap_mm + 2 * before, SIZES[size]["width"], ct, LEAST_ROWS)
    except ValueError as e:
        return NOT_ASKED if "behind the edge" in str(e) else None
    finally:
        ct.node_voxels = usual
    return float(np.median(trace.distance(led))) * trace.voxel_um


def widest(tests):
    """The widest strips that could be tested from both pieces, or None."""
    return next((size for size in SIZES if len({t["source"] for t in tests if t["size"] == size and "verdict" in t}) == 2), None)


def off_from_before(led):
    """led: (piece, mm before the cut, um from the trace or None). One distance in um: for each start the piece that leads
    further off, then the mean over the starts on a log scale, so that one bad start does not decide alone."""
    if len({piece for piece, _, _ in led}) < 2:
        return LOST_UM
    led = [(piece, before, None if um == NOT_ASKED else um) for piece, before, um in led]
    off = []
    for start in sorted({before for _, before, _ in led}):
        by_piece = {}
        for piece, before, um in led:
            if before == start:
                by_piece.setdefault(piece, []).append(LOST_UM if um is None else min(um, LOST_UM))
        off.append(max(np.median(v) for v in by_piece.values()))
    return float(np.exp(np.mean(np.log(np.array(off) + 10))) - 10)


def off_where_asked(led):
    """The same from the starts that had enough mesh behind them, or None if there was no such start."""
    off = []
    for start in sorted({before for _, before, um in led if um != NOT_ASKED}):
        by_piece = {}
        for piece, before, um in led:
            if before == start and um != NOT_ASKED:
                by_piece.setdefault(piece, []).append(LOST_UM if um is None else min(um, LOST_UM))
        off.append(max(np.median(v) for v in by_piece.values()))
    return float(np.exp(np.mean(np.log(np.array(off) + 10))) - 10) if off else None


def after_following(decision, um, list_holds, asked=LOST_UM, patches=False):
    """The answer once the scan has been followed from before the cut and led um from the trace: a link has to stay near it.
    asked: the same from the starts with enough mesh behind them; None if there was none, and then nothing speaks for the
    link. A pair left open is likely if every start stays nearer still, unless the listed wraps contradict each other there."""
    if decision in ("join", "likely"):
        near = asked is not None and min(um, asked) < (ALONE_UM if patches else STAYS_UM)
        return decision if near else "unsure"
    return "likely" if decision in ("unsure", "unstable") and um < ALONE_UM and list_holds else decision


def together(one, two, own="trace"):
    """Do two opposite tests of one cut, averaged before the decision, point to the trace itself?"""
    names = sorted(set(one["candidates"]) & set(two["candidates"]))
    a, b = (np.array([t["candidates"][n] for n in names]) for t in (one, two))
    apart = np.sqrt((a[:, 1] + 37) * (b[:, 1] + 37)) - 37
    p = combine((a[:, 0] + b[:, 0]) / 2, apart)[:-1]
    # another wrap counts as the trace only if it lies with the trace on both sides. At a change of sheet, each of the two
    # wraps does so on one side only.
    near = [{own, t.get("winner", own), *t["same_place"]} if t["same"] else {own} for t in (one, two)]
    same = near[0] & near[1]
    return names[int(p.argmax())] in same and float(sum(p[k] for k, n in enumerate(names) if n in same)) >= MIN_CONFIDENCE


# Where the scan can be followed across the cut, weak fibres need not decide. In um, from where it leads.
LANDS, LANDS_AT_WORST, CLEAR = 35.0, 50.0, 60.0


def led_both_ways(tests):
    """Does the scan lead from each piece straight to the other, with every other wrap well apart from there, and do the
    fibres not speak against it? Near a wrap that lies closer than CLEAR this says no, since the scan may then slip."""
    by_side = {}
    for t in tests:
        if "candidates" in t:
            by_side.setdefault(t["source"], []).append(t)
    if len(by_side) < 2:
        return False
    logit = []
    for side in by_side.values():
        own, other, odds = [], [], []
        for t in side:
            same = {"trace", *t["same_place"]} if t["same"] else {"trace"}
            names = list(t["candidates"])
            strength, apart = np.array([t["candidates"][n] for n in names], float).T
            here = np.array([n in same for n in names])
            p = combine(strength, apart)
            own.append(apart[here].min())
            if (~here).any():
                other.append(apart[~here].min())
            yes = p[:-1][here].sum()
            odds.append(np.log((yes + 1e-12) / (1 - yes + 1e-12)))
        if not other or np.median(own) >= LANDS or max(own) >= LANDS_AT_WORST or np.median(other) < CLEAR:
            return False
        logit.append(np.mean(odds))
    return float(np.mean(logit)) > 0


def wraps_overlap(tests):
    """Do the listed wraps disagree about which of them the trace lies on? On one sheet the trace has at most one listed
    wrap right on it (TOUCH_UM), the same on both sides. Otherwise it changes from one to another at the cut, or two
    listed wraps lie on each other there and one of them is wrong. Either way the list cannot be trusted at this place."""
    with_trace = {}
    for t in tests:
        if t.get("same"):
            with_trace.setdefault(t["source"], set()).update(t.get("touches", ()))
    sides = list(with_trace.values())
    return any(len(s) > 1 for s in sides) or any(s != sides[0] for s in sides)


def off_the_trace(tests):
    """Does the scan, from either piece, lead to a place more than LANDS_AT_WORST from the other piece? Two turns of the
    papyrus are about 100 um apart, so that is half way to the next sheet. There the fibres can agree on the wrong sheet:
    a neighbour 90 um away has matched with fibres 3 standard deviations above chance, from both sides."""
    apart = {}
    for t in tests:
        if "candidates" in t:
            same = {"trace", *t["same_place"]} if t["same"] else {"trace"}
            apart.setdefault(t["source"], []).append(min(t["candidates"][n][1] for n in same if n in t["candidates"]))
    return any(np.median(a) >= LANDS_AT_WORST for a in apart.values())


def patches_part(tests):
    """For a list of patches that may overlap: does one of them lie on the trace on one side of the cut and near it, but
    off it, on the other? Then the trace changes sheet there, or that patch does."""
    seen = {}
    for t in tests:
        for name, d in t.get("from_trace_um", {}).items():
            if d is not None and name != "trace":
                seen.setdefault(name, {}).setdefault(t["source"], []).append(d)
    ends = [sorted(np.median(d) for d in by_side.values()) for by_side in seen.values() if len(by_side) == 2]
    return any(a <= SAME_UM < b <= 400 for a, b in ends)


def decide(tests, patches=False):
    """join: at one strip size both pieces lead to each other, and no confident test points elsewhere; or the scan leads
    from each to the other, see led_both_ways(). patches: the list holds overlapping patches, not one trace per wrap.
    likely: not so, but two opposite tests do when their evidence is averaged. These are less certain.
    rejoin() repeats the tests of both with the strips moved a little, and calls those that do not hold unstable."""
    sure = [t for t in tests if t.get("verdict") == "match"]
    yes = any(len({t["source"] for t in sure if t["same"] and t["size"] == size}) == 2 for size in SIZES)
    no = any(not t["same"] for t in sure)
    ran = [t for t in tests if "verdict" in t]
    if not ran:
        return "not testable"
    if no:
        return "conflict" if yes else "other sheet"
    if off_the_trace(ran) or (patches_part(ran) if patches else wraps_overlap(ran)):
        return "unsure"
    if yes or led_both_ways(ran):
        return "join"
    back = {"below": "above", "right": "left"}
    pairs = ((t, u) for t in ran for u in ran if back.get(t["side"]) == u["side"] and t["size"] == u["size"] and t["source"] == u["target"])
    return "likely" if any(together(t, u) for t, u in pairs) else "unsure"


def holds(first, repeats):
    """In how many repeats with moved strips does a link come out at least as strong as it did at first?"""
    enough = ("join",) if first == "join" else ("join", "likely")
    return sum(d in enough for d in repeats)


def join_points(trace, labels, a, b, node_mm, n=8):
    """Same-winding pairs across the cut between two pieces. Their ends lie inside the pieces, not on the rim, where
    the spiral fitter often fails to attach them."""
    reach = int(2.4 / node_mm)
    for depth in (2, 1, 0):
        inner = [binary_erosion(labels == k, np.ones((3, 3)), iterations=depth) if depth else labels == k for k in (a, b)]
        found = []
        for turn in (False, True):
            one, two = (m.T if turn else m for m in inner)
            xyz = trace.swapaxes(0, 1) if turn else trace
            for j in np.flatnonzero(one.any(0) & two.any(0)):
                p, q = np.flatnonzero(one[:, j]), np.flatnonzero(two[:, j])
                d = np.abs(p[:, None] - q[None])
                u, v = np.unravel_index(d.argmin(), d.shape)
                if d[u, v] <= reach:
                    found.append((xyz[p[u], j].tolist(), xyz[q[v], j].tolist()))
        if len(found) >= 3:
            break
    return [found[k] for k in np.unique(np.linspace(0, len(found) - 1, n).round().astype(int))] if found else []


def hole_between(valid, labels, a, b, reach):
    """Is there no mesh between two pieces, where they lie nearest to each other? The trace then has a hole there, not a cut."""
    found = []
    for turn in (False, True):
        ok, lab = (valid.T, labels.T) if turn else (valid, labels)
        for j in np.flatnonzero((lab == a).any(0) & (lab == b).any(0)):
            p, q = np.flatnonzero(lab[:, j] == a), np.flatnonzero(lab[:, j] == b)
            d = np.abs(p[:, None] - q[None])
            u, v = np.unravel_index(d.argmin(), d.shape)
            if 1 < d[u, v] <= reach + 1:
                lo, hi = sorted((p[u], q[v]))
                found.append(1 - ok[lo + 1 : hi, j].mean())
    return bool(found) and float(np.median(found)) > 0.5


def groups(names, joins):
    parent = {n: n for n in names}

    def top(n):
        while parent[n] != n:
            n = parent[n]
        return n

    for a, b in joins:
        parent[top(a)] = top(b)
    out = {}
    for n in names:
        out.setdefault(top(n), []).append(n)
    return sorted((g for g in out.values() if len(g) > 1), key=len, reverse=True)


def strip_places(labels, node_mm, height_mm, width_mm, cover=COVER):
    """facing() for a share, or for several in turn: a lower one is used only where the strip fits nowhere at a higher one."""
    out = {}
    # one share stays the plain number it is: as a numpy double it would refuse a strip that is covered by exactly that share
    for share in [cover] if np.isscalar(cover) else np.atleast_1d(cover):
        out = facing(labels, node_mm, height_mm, width_mm, share) | out
    return out


def rejoin(trace_path, folder, segments, voxel_um, level, ct_url, ct_scale, cache, work, workers=3, volume=None, follow_um=None, patches=False, cover=COVER):
    """Test all facing pieces. segments: the neighbouring wraps, which compete with the trace itself."""
    xyz = read_mesh(trace_path)
    pieces = find_pieces(folder)
    labels = label_nodes(xyz, pieces)
    spacing = node_spacing(xyz, trace_path)
    per_node = spacing / 2**level
    volume = volume or surface_volume(xyz, per_node, level, ct_url, ct_scale, cache, work, workers)
    trace = Segment("trace", str(trace_path), volume, voxel_um, level, cache)
    if any(s.name == trace.name for s in segments):
        raise ValueError("no segment in the list may be called 'trace'")
    node_mm = spacing * voxel_um / 1000
    names, jobs, refs = list(pieces), [], {}
    for size, p in SIZES.items():
        for (a, b, side), (edge, centre, gap) in strip_places(labels, node_mm, p["strip"], p["width"], cover).items():
            at = xyz[(edge, centre) if side in ("below", "above") else (centre, edge)]
            if (at <= 0).any():
                at = xyz[labels == a][0]
            # both directions of a test count the turns of a long mesh from the same point
            ref = refs.setdefault((min(a, b), max(a, b), size, side in ("below", "above")), at)
            jobs.append((names[a - 1], names[b - 1], side, size, int((edge + 0.5) * trace.per_node),
                         int((centre + 0.5) * trace.per_node), gap * node_mm, ref))
    _STATE.update(segments=segments, trace=trace, ct=CT(ct_url, ct_scale, cache))
    if follow_um:
        _STATE["ct"].node_voxels = follow_um * ct_scale / voxel_um
    _STATE["least_rows"] = LEAST_ROWS if patches else ROWS
    pairs, moved = {}, {}
    with _workers(workers) as pool:
        for t in pool.map(_test, [(*j, (0, 0)) for j in jobs]):
            pairs.setdefault(tuple(sorted((t["source"], t["target"]))), []).append(t)
        first = {k: decide(ts, patches) for k, ts in pairs.items()}
        again = [(k, m, j) for m in SHIFTS for j in jobs if first[k := tuple(sorted(j[:2]))] in ("join", "likely")]
        for (k, m, _), t in zip(again, pool.map(_test, [(*j, m) for _, m, j in again])):
            moved.setdefault(k, {}).setdefault(m, []).append(t)
        held, led = {}, {}
        for k, by_move in moved.items():
            repeats = {f"{along},{back}": decide(r, patches) for (along, back), r in by_move.items()}
            held[k] = holds(first[k], repeats.values()), repeats
        # asked of the links, and of the pairs left open: neither linked nor refused by a confident test
        use = {k: widest(ts) for k, ts in pairs.items() if first[k] in ("join", "likely", "unsure")}
        ran = {(t["source"], t["target"], t["side"], t["size"]) for k, size in use.items() for t in pairs[k]
               if "verdict" in t and t["size"] == size}
        last = [(*j, before) for j in jobs if j[:4] in ran for before in BEFORE_MM]
        for j, um in zip(last, pool.map(_from_before, last)):
            led.setdefault(tuple(sorted(j[:2])), []).append((j[0], j[-1], um))
    whole = np.where((labels[1:, 1:] == labels[:-1, :-1]) & (labels[1:, :-1] == labels[:-1, 1:]) & (labels[1:, 1:] == labels[1:, :-1]),
                     labels[1:, 1:], 0)  # cells whose four corners are in one piece
    area = np.bincount(whole.ravel(), minlength=len(names) + 1)[1:] * node_mm**2 / 100
    rows, links = [], {"join": [], "likely": []}
    for (a, b), ts in sorted(pairs.items()):
        row = dict(pieces=[a, b], decision=first[a, b])
        if row["decision"] in links:
            n, repeats = held[a, b]
            row.update(held_when_moved=f"{n}/{len(repeats)}", when_moved=repeats)
            if n < len(repeats):
                row.update(decision="unstable", before_moving=row["decision"])
        ran = [t for t in ts if "verdict" in t]
        um = off_from_before(led.get((a, b), []))  # LOST_UM if it could not be followed from both pieces
        asked = off_where_asked(led.get((a, b), []))
        now = after_following(row["decision"], um, not (patches_part(ran) if patches else wraps_overlap(ran)), asked, patches)
        if (a, b) in led:
            n = sum(x[2] != NOT_ASKED for x in led[a, b])
            row.update(off_the_trace_from_before_um=None if asked is None else round(asked, 1), starts_followed=f"{n}/{len(led[a, b])}")
        if now != row["decision"]:
            row.update(decision=now, before_following_further=row["decision"])
            if asked is None:
                row["why"] = "not enough mesh to follow the scan from before the cut"
        if row["decision"] in links:
            good = [t for t in ran if t["verdict"] == "match" and t["same"]]
            row.update(tests_that_match=f"{len(good)}/{len(ran)}", median_strength=float(np.median([t["strength"] for t in ran])))
            pts = join_points(xyz, labels, names.index(a) + 1, names.index(b) + 1, node_mm)
            links[row["decision"]].append((a, b, pts))
        rows.append({**row, "tests": ts})
    valid, reach = (xyz > 0).all(-1), int(MAX_GAP_MM / node_mm)
    holes = [[a, b] for a, b in sorted(pairs) if hole_between(valid, labels, names.index(a) + 1, names.index(b) + 1, reach)]
    return dict(hole_at_cut=holes, pairs=rows, groups=groups(names, [(a, b) for a, b, _ in links["join"]]),
                area_cm2={n: round(float(s), 2) for n, s in zip(names, area)}), links


def point_file(links, scale=1.0):
    """Same-winding pairs in VC3D's point collection JSON."""
    now, cols, pid = int(time.time() * 1000), {}, 0
    for a, b, pairs in links:
        for n, pair in enumerate(pairs):
            pts = {}
            for q in pair:
                pts[str(pid)] = {"p": [x * scale for x in q], "wind_a": None, "creation_time": now}
                pid += 1
            cols[str(len(cols))] = {"name": f"{a}_{b}_{n}", "color": [0.2, 0.8, 0.4],
                                    "metadata": {"winding_is_absolute": False, "tool": "fiberjoin"}, "points": pts}
    return {"vc_pointcollections_json_version": "1", "collections": cols}
