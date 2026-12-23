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


class CT:
    """Trilinear samples of one level of a scan (zarr v2, uint8), read chunk by chunk."""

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
        low = np.floor(p).astype(int)
        part = (p - low).astype(np.float32)
        corners = []
        for o in np.ndindex(2, 2, 2):
            i = np.clip(low + o, 0, self.shape - 1)
            corners.append((o, i, np.ravel_multi_index((i // self.chunk).T, self.grid)))
        need = np.unique(np.concatenate([np.unique(k) for _, _, k in corners])).tolist()
        with self._lock:
            missing = [k for k in need if k not in self._chunks]
            with ThreadPoolExecutor(16) as pool:
                self._chunks.update(zip(missing, pool.map(self._load, missing)))
            chunks = {k: self._chunks[k] for k in need}
            for k in list(self._chunks)[: max(len(self._chunks) - 200, 0)]:
                del self._chunks[k]
        out = np.zeros(len(p), np.float32)
        for o, i, key in corners:
            value = np.empty(len(p), np.float32)
            inside = i % self.chunk
            order = np.argsort(key, kind="stable")
            for idx in np.split(order, np.flatnonzero(np.diff(key[order])) + 1):
                value[idx] = chunks[int(key[idx[0]])][tuple(inside[idx].T)]
            out += value * np.prod(np.where(o, part, 1 - part), axis=1)
        return out.reshape(xyz.shape[:-1])


def extend(source, edge, centre, side, gap_mm, width_mm, ct):
    """Continue the source mesh over the gap. Returns two sets of far-side points in mesh coordinates:
    where the scan leads, and where a smooth plate leads with no help from the scan.
    """
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}")
    xyz, valid = source.xyz, source.valid
    if side in ("right", "left"):
        xyz, valid = xyz.swapaxes(0, 1), valid.T
    per, px = source.per_node, source.px_mm
    step = max(1, int(round(NODE_VOXELS / (source.spacing * ct.scale))))
    first, sign = int(edge / per), -1 if side in ("above", "left") else 1
    n = int(np.ceil(gap_mm / px / per / step))
    rows = first + sign * step * np.arange(-ROWS + 1, 1)
    cols = np.arange(int((centre - width_mm / px / 2) / per), int((centre + width_mm / px / 2) / per), step)
    if rows.min() < 0 or rows.max() >= len(xyz) or cols.min() < 0 or cols.max() >= xyz.shape[1]:
        raise ValueError("the source mesh is too small behind the edge")
    pts = np.zeros((ROWS + n, len(cols), 3))
    known = np.zeros(pts.shape[:2], bool)
    known[:ROWS] = valid[np.ix_(rows, cols)]
    pts[:ROWS] = np.where(known[:ROWS, :, None], xyz[np.ix_(rows, cols)] * ct.scale, 0)
    if known[:ROWS].mean() < 0.8:
        raise ValueError("the source mesh is mostly empty behind the edge")
    solve = np.zeros_like(known)
    solve[ROWS:] = True
    plate = reconstruct(pts, known, solve, None, "plate")
    followed = adaptive(pts, known, solve, ct)
    return followed[-1] / ct.scale, plate[-1] / ct.scale
