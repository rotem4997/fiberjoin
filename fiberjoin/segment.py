"""Read a traced surface (tifxyz) and its surface volume (zarr v2), from disk or over https."""
from __future__ import annotations

import copy
import io
import json
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import tifffile
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
ONE_WRAP = 1.2  # a mesh that goes round further than this is taken apart into turns
NEAREST_TURNS = 10
SIDES = ("below", "above", "right", "left")


_SESSIONS = {}


def _session():
    """One set of open connections per process: a new connection for every small chunk is what costs the time."""
    pid = os.getpid()
    if pid not in _SESSIONS:
        s = requests.Session()
        s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32))
        _SESSIONS.clear()
        _SESSIONS[pid] = s
    return _SESSIONS[pid]


def split_level(ct):
    """A scan's address without its level, and the level."""
    path = ct.rstrip("/") if "://" in ct else Path(ct).as_posix()  # Windows writes its own paths with a backslash
    base, slash, level = path.rpartition("/")
    if not level.isdigit():
        raise ValueError("ct must end with its level, such as volume.zarr/0")
    return base if slash else ".", int(level)


def put(tmp, f):
    """Move a finished file into place. Windows refuses while another worker reads the one that is there already, which is as good."""
    try:
        os.replace(tmp, f)
    except PermissionError:
        if not Path(f).exists():
            raise
        os.remove(tmp)


def _read(base, name, cache=None):
    base = base.rstrip("/")
    if base.startswith("s3://vesuvius-challenge-open-data/"):
        base = BUCKET + base.split("/", 3)[3]
    if not base.startswith(("http://", "https://")):
        f = Path(base) / name
        return f.read_bytes() if f.exists() else None
    f = Path(cache) / base.split("://", 1)[1] / name if cache else None
    if f and f.exists():
        return f.read_bytes()
    for attempt in range(6):  # a long run should outlive a short failure of the server
        if attempt:
            time.sleep(2**attempt / 2)
        try:
            r = _session().get(f"{base}/{name}", timeout=40)
        except requests.RequestException:
            if attempt == 5:
                raise
            continue
        if r.status_code != 429 and r.status_code < 500:
            break
    if r.status_code in (403, 404):  # an empty chunk, or a missing file
        return None
    r.raise_for_status()
    if f:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.name}.{os.getpid()}")
        tmp.write_bytes(r.content)
        put(tmp, f)
    return r.content


class TooThin(ValueError):
    """A mesh with too little surface to measure its grid."""


def median_step(steps, name):
    if not len(steps):
        raise TooThin(f"{name}: too little surface to measure its grid")
    return float(np.median(steps))


class Segment:
    """A mesh with the CT layers around it. Pixels are those of the chosen zarr level."""

    def __init__(self, name, mesh, volume, voxel_um, level=1, cache=None, layer_step=1):
        # layer_step: average this many layers into one, for volumes with thinner layers than the pixel level needs
        self.layer_step, self.voxel_um = layer_step, voxel_um
        self.name, self.volume, self.level, self.cache = name, volume.rstrip("/"), level, cache
        self.px_mm = voxel_um * 2**level / 1000
        planes = []
        for axis in "xyz":
            raw = _read(mesh, f"{axis}.tif", cache)
            if raw is None:
                raise FileNotFoundError(f"{mesh}/{axis}.tif")
            planes.append(tifffile.imread(io.BytesIO(raw)))
        self.xyz = np.stack(planes, -1).astype(np.float32)
        self.valid = (self.xyz > 0).all(-1)
        raw = _read(self.volume, f"{level}/.zarray", cache)
        if raw is None:
            raise FileNotFoundError(f"{volume}/{level}/.zarray (zarr v2 is required)")
        self.meta = json.loads(raw)
        if self.meta["dtype"] != "|u1" or self.meta["order"] != "C" or self.meta.get("filters"):
            raise ValueError(f"{name}: only plain uint8 zarr is supported")
        depth, *canvas = self.meta["shape"]
        self.shape = (depth // layer_step, *canvas)
        self.per_node = self.shape[1] / self.xyz.shape[0]
        if abs(self.shape[2] / self.xyz.shape[1] - self.per_node) > 0.02 * self.per_node:
            raise ValueError(f"{name}: mesh {self.xyz.shape[:2]} and volume {self.shape[1:]} do not fit together")
        step = np.linalg.norm(np.diff(self.xyz[::7], axis=1), axis=-1)
        self.spacing = median_step(step[self.valid[::7, 1:] & self.valid[::7, :-1]], name)  # voxels between nodes
        # dense meshes are thinned for the search, to about one node per 0.19 mm
        self._thin = max(1, int(190 / (self.spacing * voxel_um)))
        self._nodes = np.argwhere(self.valid[:: self._thin, :: self._thin]) * self._thin
        self._tree = cKDTree(self.xyz[tuple(self._nodes.T)])
        self._chunks = OrderedDict()
        self._wind = self._winding()  # turns around the scroll at each search node, or None for a single wrap

    def __getstate__(self):  # what a worker that starts as a new process gets: the pixels it reads itself
        return {**self.__dict__, "_chunks": OrderedDict()}

    def _middle(self, z):
        """The middle of the scroll at height z, as this mesh shows it."""
        curve, z0, dz = self._axis
        return np.stack([np.polyval(c, (z - z0) / dz) for c in curve.T], -1)

    def _winding(self):
        """How many turns each search node lies from the mesh's first column. None if the mesh is a single wrap."""
        xyz, ok = self.xyz[:: self._thin, :: self._thin].astype(float), self.valid[:: self._thin, :: self._thin]
        full = np.flatnonzero(ok.sum(1) >= max(0.6 * ok.sum(1).max(), 3))
        if len(full) < 4:
            return None
        # the middle of the scroll, from the rows that go round it, as a smooth curve along the scroll
        middle = np.array([xyz[r][ok[r]].mean(0) for r in full])
        z0, dz = middle[:, 2].mean(), np.ptp(middle[:, 2]) + 1
        curve = np.polyfit((middle[:, 2] - z0) / dz, middle[:, :2], min(3, len(full) // 8) if dz > 2 else 0)
        self._axis = curve, z0, dz
        rel = xyz[..., :2] - self._middle(xyz[..., 2])
        wind, last = np.full(ok.shape, np.nan), None
        for r in np.flatnonzero(ok.sum(1) >= 2):
            c = np.flatnonzero(ok[r])
            row = np.interp(np.arange(ok.shape[1]), c, np.unwrap(np.arctan2(rel[r, c, 1], rel[r, c, 0])) / (2 * np.pi))
            if last is not None:
                row -= round(float(np.median(row - last)))
            wind[r] = last = row
        ends = [np.ptp(wind[r][ok[r]]) for r in full]
        wind = wind[distance_transform_edt(np.isnan(wind[:, 0]), return_distances=False, return_indices=True)[0]]
        return wind[ok] if np.median(ends) > ONE_WRAP else None

    def turns(self, point, ref, max_dist, own=None, most=NEAREST_TURNS):
        """The turns of a mesh that goes round the scroll more than once, as separate candidates near a point.

        ref: a point near the gap that fixes where one turn ends and the next begins, half a turn away from it.
        own: a node of this mesh. Its turn keeps the plain name; the others are named by their place in the mesh.
        """
        if self._wind is None:
            return [self]
        dx, dy = np.asarray(ref)[:2] - self._middle(ref[2])
        turn = np.floor(self._wind - np.arctan2(dy, dx) / (2 * np.pi) + 0.5).astype(int)
        mine = None
        if own is not None:
            mine = turn[np.abs(self._nodes - np.asarray(own)).sum(1).argmin()]
        near = np.abs(self.xyz[tuple(self._nodes.T)][:, 2] - point[2]) < 40000 / self.voxel_um
        out = []
        for k in np.unique(turn[self._tree.query_ball_point(point, max_dist)]):
            t = copy.copy(self)
            keep = near & (turn == k)
            t._nodes, t._wind = self._nodes[keep], None
            t._tree = cKDTree(self.xyz[tuple(t._nodes.T)])
            t.name = self.name if k == mine else f"{self.name}@{k}"
            out.append((t._tree.query(point)[0], t))
        return [t for _, t in sorted(out, key=lambda q: q[0])[:most]]

    def nearest(self, point):
        """Closest node to a 3D point: distance in voxels, (row, col) in pixels."""
        d, i = self._tree.query(point)
        return float(d), self._nodes[i] * self.per_node

    def distance(self, points):
        """Distance in voxels from 3D points to the surface, measured along its normal where it has one there."""
        d, k = self._tree.query(points)
        i, j = self._nodes[k].T
        last_i, last_j = np.array(self.valid.shape) - 1
        # beside a hole or a rim only the neighbours that exist may set the normal: a missing node has no position
        up, down, right, left = (np.where(self.valid[q, r], step, 0) for q, r, step in (
            (np.minimum(i + 1, last_i), j, 1), (np.maximum(i - 1, 0), j, 1), (i, np.minimum(j + 1, last_j), 1), (i, np.maximum(j - 1, 0), 1)))
        a = self.xyz[np.minimum(i + up, last_i), j] - self.xyz[np.maximum(i - down, 0), j]
        b = self.xyz[i, np.minimum(j + right, last_j)] - self.xyz[i, np.maximum(j - left, 0)]
        normal = np.cross(a, b)
        size = np.linalg.norm(normal, axis=-1)
        along = np.abs(((points - self.xyz[i, j]) * normal).sum(-1)) / np.maximum(size, 1e-6)
        return np.where((d < 1.5 * self.spacing * self._thin) & (size > 1e-6), along, d)

    def node(self, row, col):
        """Mesh coordinates at a pixel, or None where the mesh has a hole."""
        i, j = int(row / self.per_node), int(col / self.per_node)
        if 0 <= i < self.valid.shape[0] and 0 <= j < self.valid.shape[1] and self.valid[i, j]:
            return self.xyz[i, j].astype(float)
        return None

    def _chunk(self, i, j):
        if (i, j) in self._chunks:
            self._chunks.move_to_end((i, j))
            return self._chunks[i, j]
        shape, parts = self.meta["chunks"], []
        sep = self.meta.get("dimension_separator", ".")
        for k in range(-(-self.meta["shape"][0] // shape[0])):
            raw = _read(self.volume, f"{self.level}/" + sep.join(map(str, (k, i, j))), self.cache)
            if raw is not None and self.meta["compressor"]:
                import numcodecs

                raw = numcodecs.get_codec(self.meta["compressor"]).decode(raw)
            fill = self.meta["fill_value"] or 0
            parts.append(np.full(shape, fill, np.uint8) if raw is None else np.frombuffer(raw, np.uint8).reshape(shape))
        a = np.concatenate(parts)[: self.meta["shape"][0]]
        if self.layer_step > 1:
            n = self.shape[0]
            a = a[: n * self.layer_step].reshape(n, self.layer_step, *a.shape[1:]).mean(1, dtype=np.float32).astype(np.uint8)
        return a

    def window(self, row, col, h, w):
        """CT layers of a pixel window, or None if it leaves the canvas."""
        if row < 0 or col < 0 or row + h > self.shape[1] or col + w > self.shape[2]:
            return None
        cy, cx = self.meta["chunks"][1:]
        want = [(i, j) for i in range(row // cy, (row + h - 1) // cy + 1) for j in range(col // cx, (col + w - 1) // cx + 1)]
        with ThreadPoolExecutor(12) as pool:
            got = dict(zip(want, pool.map(lambda ij: self._chunk(*ij), want)))
        out = np.zeros((self.shape[0], h, w), np.uint8)
        for (i, j), c in got.items():
            r0, r1 = max(row, i * cy), min(row + h, (i + 1) * cy)
            c0, c1 = max(col, j * cx), min(col + w, (j + 1) * cx)
            out[:, r0 - row : r1 - row, c0 - col : c1 - col] = c[:, r0 - i * cy : r1 - i * cy, c0 - j * cx : c1 - j * cx]
        self._chunks.update(got)
        while len(self._chunks) > 150:
            self._chunks.popitem(last=False)
        return out


class View:
    """A segment turned so that the far side of the gap is always "below".

    u runs away from the source across the gap, v along the edge. Both are pixels.
    """

    def __init__(self, seg, side):
        if side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}")
        self.seg, self.swap, self.flip = seg, side in ("right", "left"), side in ("above", "left")
        self.length = seg.shape[2] if self.swap else seg.shape[1]
        self.width = seg.shape[1] if self.swap else seg.shape[2]

    def to_pixel(self, u, v):
        u = self.length - 1 - u if self.flip else u
        return (v, u) if self.swap else (u, v)

    def from_pixel(self, row, col):
        u, v = (col, row) if self.swap else (row, col)
        return (self.length - 1 - u if self.flip else u), v

    def node(self, u, v):
        return self.seg.node(*self.to_pixel(u, v))

    def window(self, u, v, h, w):
        u0 = self.length - u - h if self.flip else u
        a = self.seg.window(v, u0, w, h) if self.swap else self.seg.window(u0, v, h, w)
        if a is None:
            return None
        a = a.swapaxes(1, 2) if self.swap else a
        return a[:, ::-1] if self.flip else a
