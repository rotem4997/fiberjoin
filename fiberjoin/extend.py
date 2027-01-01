"""Follow the scan from the source edge into the gap, to see where the sheet arrives on the far side."""
from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label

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


HOLLOW = 0.3
LAND_MM = 0.6  # how much further than the gap the sheet may be followed to reach mesh again


def hollow_share(sheet, known, bare, ct):
    """Share of the followed sheet over the hole on which the scan shows no papyrus: it is nearer there to the darkest places
    around the mesh than to the mesh itself. Then nothing was followed, the sheet was only carried on."""
    if not bare.any():
        return None  # the pieces meet: there is no gap to cross
    if bare.sum() < 10 or known.sum() < 10:
        return 1.0  # it can't be measured, and what can't be measured doesn't count as papyrus
    n = np.cross(np.gradient(sheet, axis=0), np.gradient(sheet, axis=1))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)

    def around(where, reach):
        out = ct.sample(sheet[where][:, None] + n[where][:, None] * np.arange(-reach, reach + 1)[None, :, None])
        return np.stack([out[:, k : k + 3].mean(1) for k in range(out.shape[1] - 2)], 1)

    near = around(known, 14)
    papyrus, dark = np.median(near[:, near.shape[1] // 2]), np.median(near.min(1))
    return float((around(bare, 2).max(1) < dark + HOLLOW * (papyrus - dark)).mean())


def grow_rims(xyz, labels, spacing, ct, reach, fine=4, behind=20):
    """Carry each piece on into the hole beside it, up to `reach` nodes and no further than half way to the next piece. Each is
    followed from its own mesh alone, on a grid `fine` times closer. Returns the mesh with the nodes that were added."""
    out, bare = xyz.copy(), ~(xyz > 0).all(-1)
    away = {k: distance_transform_edt(labels != k) for k in np.unique(labels[labels > 0])}
    for k, d in away.items():
        others = np.min([e for m, e in away.items() if m != k], 0) if len(away) > 1 else np.full(d.shape, np.inf)
        new = bare & (d <= reach) & (d < others) & (others <= HOLE_REACH_MM / (spacing * ct.voxel_mm))
        if not new.any():
            continue
        r, c = np.nonzero(new)
        pad = behind // fine + reach + 1
        r0, r1, c0, c1 = max(r.min() - pad, 0), min(r.max() + pad, len(xyz) - 1), max(c.min() - pad, 0), min(c.max() + pad, xyz.shape[1] - 1)
        rows, cols = np.arange(r0, r1 + 1e-6, 1 / fine), np.arange(c0, c1 + 1e-6, 1 / fine)
        pts, known = _nodes_at(xyz, labels == k, rows, cols)
        far = distance_transform_edt(~known)
        solve = ~known & (far <= (reach + 1) * fine) & (distance_transform_edt(~_near(new, r0, c0, known.shape, fine)) <= fine)
        ring, n = label(solve)
        touch = np.unique(ring[binary_dilation(known) & solve])
        solve &= np.isin(ring, touch[touch > 0])
        known &= far_from(solve) <= behind
        if not solve.any() or known.sum() < 30:
            continue
        try:
            sheet = adaptive(pts * ct.scale, known, solve, ct) / ct.scale
        except (ValueError, np.linalg.LinAlgError):
            continue
        take = solve[::fine, ::fine] & new[r0 : r1 + 1, c0 : c1 + 1]
        at = np.nonzero(take)
        out[at[0] + r0, at[1] + c0] = sheet[at[0] * fine, at[1] * fine]
    return out


HOLE_REACH_MM = 3.8


def far_from(mask):
    return distance_transform_edt(~mask)


def _near(new, r0, c0, shape, fine):
    """The nodes of `new` on the finer grid."""
    out = np.zeros(shape, bool)
    r, c = np.nonzero(new)
    r, c = (r - r0) * fine, (c - c0) * fine
    ok = (r >= 0) & (c >= 0) & (r < shape[0]) & (c < shape[1])
    out[r[ok], c[ok]] = True
    return out


def _ragged(xyz, valid, first, step, cols, least, reach):
    """The mesh behind a ragged edge: every column starts from its own last node, up to `reach` rows further back. Returns
    the points, where they are, and the number of rows; or nothing where too few columns have `least` rows of mesh."""
    if cols.min() < 0 or cols.max() > xyz.shape[1] - 1:
        return None, None, 0
    rows = first + step * np.arange(-(ROWS + reach) + 1, 1)
    rows = rows[(rows >= 0) & (rows <= len(xyz) - 1)]
    if len(rows) < least:
        return None, None, 0
    behind, there = _nodes_at(xyz, valid, rows, cols)
    last = np.where(there.any(0), there[::-1].argmax(0), len(rows))  # empty rows before each column's rim
    if ((there.sum(0) >= least) & (last <= reach)).mean() < 0.8:
        return None, None, 0
    return behind, there, len(rows)


def extend(source, edge, centre, side, gap_mm, width_mm, ct, least=ROWS, land=False, hollow=None, way=None):
    """Continue the source mesh over the gap. Returns two sets of far-side points in mesh coordinates:
    where the scan leads, and where a smooth plate leads with no help from the scan.
    It rests on ROWS rows of the mesh behind the edge, or on as many as there are, but no fewer than `least`.
    land: the far side lies on the same mesh, which may start again later in some columns, as at a ragged hole. There the
    sheet is followed on to the first mesh: a point left hanging in the hole has no mesh to be measured from.
    hollow: a list, and the nodes that belong to a piece; the list gets hollow_share() of the way between the pieces.
    way: a list that holds a distance in mm; it is replaced by the followed line at that distance from the edge.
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
        behind = None
        if land:
            behind, there, back = _ragged(xyz, valid, first, sign * step, cols, least, int(LAND_MM / px / per / step))
        if behind is None:
            raise ValueError(f"the source mesh is {'mostly empty' if fits else 'too small'} behind the edge")
    ragged = back > ROWS or (land and there[-1].mean() < 0.5)
    stop = np.full(len(cols), n - 1)
    if land:
        ahead = first + sign * step * np.arange(n, n + int(LAND_MM / px / per / step) + 1)
        ahead = ahead[(ahead >= 0) & (ahead <= len(xyz) - 1)]
        if len(ahead):
            on = _nodes_at(xyz, valid, ahead, cols)[1]
            if on[0].mean() < 0.9:
                stop += np.where(on.any(0), on.argmax(0), 0)
                n = int(stop.max()) + 1
    pts = np.zeros((back + n, len(cols), 3))
    known = np.zeros(pts.shape[:2], bool)
    pts[:back], known[:back] = behind * ct.scale, there
    solve = np.zeros_like(known)
    solve[back:] = True
    solve[:back] = ~there if ragged else False
    plate = reconstruct(pts, known, solve, None, "plate")
    followed = adaptive(pts, known, solve, ct, plate=plate)
    if hollow is not None:
        rows = first + sign * step * np.arange(-back + 1, n + 1)
        inside = (rows >= 0) & (rows <= len(xyz) - 1)
        bare = np.ones_like(known)
        out, solid = hollow
        bare[inside] = ~_nodes_at(xyz, solid.T if side in ("right", "left") else solid, rows[inside], cols)[1]
        share = hollow_share(followed, known, bare & (np.arange(len(bare))[:, None] <= back + stop), ct)
        if share is not None:
            out.append(share)
    if way:
        way[0] = followed[back + max(0, int(round(way[0] / gap_mm * n)) - 1)] / ct.scale
    at = back + stop, np.arange(len(cols))
    return followed[at] / ct.scale, plate[at] / ct.scale
