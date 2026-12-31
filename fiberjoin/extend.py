"""Follow the scan from the source edge into the gap, to see where the sheet arrives on the far side."""
from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ._ppt.advance import adaptive
from ._ppt.transport import reconstruct
from .segment import SIDES, _read

ROWS = 20  # trusted mesh rows behind the edge
NODE_VOXELS = 20  # mesh spacing the solver works with, in CT voxels

AT_ONCE = 50_000  # points sampled at once


class CT:
    """Trilinear samples of one level of a scan (zarr v2, uint8), read chunk by chunk."""

    node_voxels = NODE_VOXELS  # a list can ask for a finer grid, which holds on to thin or crowded sheets better

    def __init__(self, url, scale=1.0, cache=None):
        self.url, self.scale, self.cache = url.rstrip("/"), scale, cache and os.path.expanduser(cache)
        raw = _read(self.url, ".zarray", self.cache)
        if raw is None:
            raise FileNotFoundError(f"{url}/.zarray (zarr v2 is required)")
        self.meta = json.loads(raw)
        if self.meta["dtype"] != "|u1" or self.meta["order"] != "C" or self.meta.get("filters"):
            raise ValueError("only plain uint8 zarr is supported")
        self.shape, self.chunk = np.array(self.meta["shape"]), np.array(self.meta["chunks"])
        self.grid = -(-self.shape // self.chunk)
        self._chunks, self._lock = {}, threading.Lock()

    def __getstate__(self):  # a lock cannot go to another process, and the chunks are read again there
        return {k: v for k, v in self.__dict__.items() if k not in ("_chunks", "_lock")}

    def __setstate__(self, state):
        self.__dict__.update(state, _chunks={}, _lock=threading.Lock())

    def _load(self, key):
        name = self.meta.get("dimension_separator", ".").join(map(str, np.unravel_index(key, self.grid)))
        raw = _read(self.url, name, self.cache)
        if raw is not None and self.meta["compressor"]:
            import numcodecs

            raw = numcodecs.get_codec(self.meta["compressor"]).decode(raw)
        fill = self.meta["fill_value"] or 0
        return np.full(self.chunk, fill, np.uint8) if raw is None else np.frombuffer(raw, np.uint8).reshape(self.chunk)

    def sample(self, xyz):
        """xyz in voxels of this level."""
        p = xyz[..., ::-1].reshape(-1, 3)
        # a part at a time: each point needs about 300 bytes on the way, and up to 12 threads are at it at once
        parts = [self._sample(p[k : k + AT_ONCE]) for k in range(0, max(len(p), 1), AT_ONCE)]
        return np.concatenate(parts).reshape(xyz.shape[:-1])

    def _sample(self, p):
        low = np.floor(p).astype(int)
        part = (p - low).astype(np.float32)
        # for both corners along each axis: the weight, the chunk's part of the key and the place inside the chunk
        ends = []
        for k in range(3):
            step, size = int(np.prod(self.grid[k + 1 :])), int(np.prod(self.chunk[k + 1 :]))
            for o in (0, 1):
                i = np.clip(low[:, k] + o, 0, self.shape[k] - 1)
                c = i // self.chunk[k]
                ends.append((part[:, k] if o else 1 - part[:, k], c * step, (i - c * self.chunk[k]) * size))
        corners = [(ends[a], ends[2 + b], ends[4 + c]) for a, b, c in np.ndindex(2, 2, 2)]
        keys = [x[1] + y[1] + z[1] for x, y, z in corners]
        need = np.flatnonzero(np.bincount(np.concatenate(keys))).tolist()
        with self._lock:
            missing = [k for k in need if k not in self._chunks]
            if missing:
                with ThreadPoolExecutor(16) as pool:
                    self._chunks.update(zip(missing, pool.map(self._load, missing)))
            chunks = [self._chunks[k] for k in need]
            for k in list(self._chunks)[: max(len(self._chunks) - max(200, len(need)), 0)]:
                del self._chunks[k]
        slot = np.zeros(need[-1] + 1, int)
        slot[need] = np.arange(len(need)) * int(np.prod(self.chunk))
        values = np.concatenate([c.ravel() for c in chunks])
        out = np.zeros(len(p), np.float32)
        for (x, y, z), key in zip(corners, keys):
            out += values[slot[key] + x[2] + y[2] + z[2]] * (x[0] * y[0] * z[0])
        return out


def _nodes_at(xyz, valid, rows, cols):
    """Mesh points at fractional rows and columns, and which of them have all their corners."""
    r, c = np.meshgrid(rows, cols, indexing="ij")
    i, j = np.floor(r + 1e-6).astype(int), np.floor(c + 1e-6).astype(int)
    u, v = np.clip(r - i, 0, 1), np.clip(c - j, 0, 1)
    out, ok = np.zeros((*r.shape, 3)), np.ones(r.shape, bool)
    for a, b in np.ndindex(2, 2):
        w = (u if a else 1 - u) * (v if b else 1 - v)
        w[w < 1e-3] = 0
        p, q = np.minimum(i + a, len(xyz) - 1), np.minimum(j + b, xyz.shape[1] - 1)
        ok &= valid[p, q] | (w == 0)
        out += w[..., None] * xyz[p, q]
    out[~ok] = 0
    return out, ok


def extend(source, edge, centre, side, gap_mm, width_mm, ct, least=ROWS):
    """Continue the source mesh over the gap. Returns two sets of far-side points in mesh coordinates:
    where the scan leads, and where a smooth plate leads with no help from the scan.
    It rests on ROWS rows of the mesh behind the edge, or on as many as there are, but no fewer than `least`.
    """
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}")
    xyz, valid = source.xyz, source.valid
    if side in ("right", "left"):
        xyz, valid = xyz.swapaxes(0, 1), valid.T
    per, px = source.per_node, source.px_mm
    step = getattr(ct, "node_voxels", NODE_VOXELS) / (source.spacing * ct.scale)  # in mesh nodes; below 0.75 the mesh is interpolated
    step = step if step < 0.75 else max(1, int(round(step)))
    first, sign = int(edge / per), -1 if side in ("above", "left") else 1
    n = int(np.ceil(gap_mm / px / per / step))
    cols = np.arange(int((centre - width_mm / px / 2) / per), int((centre + width_mm / px / 2) / per), step)
    for back in range(ROWS, least - 1, -1):
        rows = first + sign * step * np.arange(-back + 1, 1)
        fits = rows.min() >= 0 and rows.max() <= len(xyz) - 1 and cols.min() >= 0 and cols.max() <= xyz.shape[1] - 1
        if fits:
            behind, there = _nodes_at(xyz, valid, rows, cols)
            if there.mean() >= 0.8:
                break
    else:
        raise ValueError(f"the source mesh is {'mostly empty' if fits else 'too small'} behind the edge")
    pts = np.zeros((back + n, len(cols), 3))
    known = np.zeros(pts.shape[:2], bool)
    pts[:back], known[:back] = behind * ct.scale, there
    solve = np.zeros_like(known)
    solve[back:] = True
    plate = reconstruct(pts, known, solve, None, "plate")
    followed = adaptive(pts, known, solve, ct, plate=plate)
    return followed[-1] / ct.scale, plate[-1] / ct.scale
