"""Measure the tears again on strips drawn straight from the scan, so that the two sides of a tear share no rendering.

The right answer is usually the broken sheet's own trace, so the published strips on both sides of a tear come from one mesh
and one rendering, and a network might recognise that. Here every strip is drawn on its own copy of the surface: smoothed,
rippled in depth, warped sideways, and on a pixel grid of its own.
"""

import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import cache, lru_cache

import numpy as np
from fiberjoin.extend import CT
from fiberjoin.segment import View
from scipy.ndimage import gaussian_filter, map_coordinates

from .strips import MIDDLE_LAYER

RIPPLE_UM, RIPPLE_WIDTH_UM = 18, 1000
WARP_UM, WARP_WIDTH_UM = 40, 2000
SHIFT_UM = 150
NODE_UM = 190  # meshes are smoothed over about this much
TILE = 400
CHUNKS_KEPT = 400
MARGIN = 8  # voxels


@cache
def scan(url, scale, cache=None):
    return Scan(url, scale, cache)


class Scan(CT):
    """fiberjoin's reader, made quicker for the many points of a strip that lie close together."""

    def __init__(self, url, scale, cache=None):
        super().__init__(url, scale, cache)
        self.kept = OrderedDict()

    def block(self, key):
        if key not in self.kept:
            self.kept[key] = self._load(np.ravel_multi_index(key, self.grid))
        return self.kept[key]

    def blocks_near(self, xyz):
        """The blocks that hold these points or lie within a few voxels of one."""
        around = np.concatenate([xyz[:, ::-1] + MARGIN * (2 * np.array(corner) - 1) for corner in np.ndindex(2, 2, 2)])
        blocks = np.clip(around // self.chunk, 0, self.grid - 1).astype(int)
        return np.array(np.unravel_index(np.unique(np.ravel_multi_index(blocks.T, self.grid)), self.grid)).T

    def brightness(self, xyz):
        """At points in voxels of this level, in a grid of layer, row and column about a voxel apart.

        Holes in the mesh, and places outside the scan, are 0.
        """
        out = np.zeros(xyz.shape[:-1], np.uint8)
        inside = ((xyz >= 0) & (xyz < self.shape[::-1])).all(-1)
        if not inside.any():
            return out
        some = np.zeros_like(inside)
        some[:, :: MARGIN // 2, :: MARGIN // 2] = True
        needed = self.blocks_near(np.concatenate([xyz[inside & some], extremes(xyz[inside])]))
        first, last = needed.min(0), needed.max(0)
        box = np.zeros((last - first + 1) * self.chunk, np.uint8)
        keys = [tuple(key) for key in needed.tolist()]
        with ThreadPoolExecutor(16) as pool:
            for key, block in zip(keys, pool.map(self.block, keys)):
                corner = (np.array(key) - first) * self.chunk
                box[tuple(slice(c, c + size) for c, size in zip(corner, self.chunk))] = block
        for key in keys:
            self.kept.move_to_end(key)
        while len(self.kept) > CHUNKS_KEPT:
            self.kept.popitem(last=False)
        points = xyz[inside][:, ::-1] - (first * self.chunk).astype(np.float32)
        out[inside] = map_coordinates(box, points.T, np.float32, order=1) + 0.5
        return out


def extremes(points):
    return points[np.r_[points.argmin(0), points.argmax(0)]]


@lru_cache(maxsize=2)  # these are large
def smoothed(segment):
    """The mesh without its fine detail, and its normals."""
    held = segment.valid.astype(np.float32)
    width = 1.5 * max(1.0, NODE_UM / (segment.spacing * segment.voxel_um))
    share = np.maximum(gaussian_filter(held, width), 1e-6)
    nodes = np.stack([gaussian_filter(segment.xyz[..., i] * held, width) / share for i in range(3)], -1)
    normal = np.cross(np.gradient(nodes, axis=0), np.gradient(nodes, axis=1))
    return nodes, (normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)).astype(np.float32)


def waves(random, shape, width):
    """Smooth random hills about `width` pixels across, with a standard deviation of 1."""
    step = max(1, int(width / 3))
    hills = gaussian_filter(random.normal(size=[n // step + 8 for n in shape]), width / step)
    at = np.meshgrid(*(np.arange(n) / step + 3 for n in shape), indexing="ij")
    return map_coordinates(hills / hills.std(), at, order=1).astype(np.float32)


def drawn(scan, count, averaged, tear, disturbed, segment, side, first, left, height, width, beyond_gap):
    """The layers around the sheet in one place, like `strips.published`, but from the scan and on a rippled surface if `disturbed` is 1, a plain one if 0."""
    view = View(segment, side)
    if view.flip:
        raise NotImplementedError("none of the tears lies above or to the left")
    random = np.random.default_rng([tear, int(beyond_gap), zlib.crc32(segment.name.encode())])
    layer_um = segment.voxel_um * averaged
    top, start, *shape = (left, first, width, height) if view.swap else (first, left, height, width)
    pixel_um = segment.px_mm * 500
    row, column = np.meshgrid(*(np.arange(a, a + n, dtype=np.float32) for a, n in zip((top, start), shape)), indexing="ij")
    warp = lambda: waves(random, shape, WARP_WIDTH_UM / pixel_um) * WARP_UM / pixel_um * disturbed
    row = row + warp() + random.uniform(-0.5, 0.5) * disturbed
    column = column + warp() + random.uniform(-SHIFT_UM, SHIFT_UM) / pixel_um * disturbed
    ripple = waves(random, shape, RIPPLE_WIDTH_UM / pixel_um) * RIPPLE_UM / layer_um * disturbed

    at = np.stack([row, column]) / (2 * segment.per_node)
    on_mesh = lambda values: np.stack([map_coordinates(values[..., i], at, order=1, cval=np.nan) for i in range(3)], -1)
    nodes, normals = smoothed(segment)
    sheet, normal = on_mesh(nodes) * scan.scale, on_mesh(normals)
    sheet[map_coordinates(segment.valid.astype(np.float32), at, order=1) <= 0.99] = np.nan

    depth = np.arange(count)[:, None, None] - MIDDLE_LAYER.get(count, count // 2) + ripple
    depth = (depth * layer_um * scan.scale / segment.voxel_um).astype(np.float32)
    out = np.zeros((count, *shape), np.uint8)
    for a in range(0, shape[0], TILE):
        for b in range(0, shape[1], TILE):
            tile = slice(a, a + TILE), slice(b, b + TILE)
            out[:, *tile] = scan.brightness(sheet[tile] + depth[:, *tile, None] * normal[tile])
    return out.swapaxes(1, 2) if view.swap else out, layer_um

