"""Does a piece stay on its sheet up to the cut? A trace can glide over to the next sheet over its last mm. The two pieces then fit
at the cut, so nothing that looks at the cut sees it. In the scan the layers then climb against the piece: here their slope is measured
in the scan laid flat along the piece, and added up."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.sparse import coo_matrix, identity
from scipy.sparse.linalg import spsolve

STEP_MM = 0.075  # the piece is laid flat on a grid this fine
DEPTHS_UM = np.arange(-250.0, 251.0, 18.7)  # papyrus above and below it that is looked at
NEAR_MM, BACK_MM = 0.5, (1.5, 2.5)  # what is compared: the last stretch before the cut, and a stretch this far back
SIDES_MM = (1.0, 2.5)  # between two pieces: these stretches of both, counted from the cut
ACROSS_MM = 5.4  # the gap is filled where the ways to the two pieces add up to less
LOOK_MM = 7.0  # no more of the piece is needed than this
WAVE, WINDOW, LEAST = 1.0, 3.0, 8


def _mean(a, ok):
    w = gaussian_filter(ok.astype(float), WAVE, mode="constant")
    return gaussian_filter(np.where(ok, a, 0), WAVE, mode="constant") / np.maximum(w, 1e-6)


def _normals(x, ok):
    w = np.maximum(gaussian_filter(ok.astype(float), 1.5, mode="constant"), 1e-6)
    s = np.stack([gaussian_filter(np.where(ok, x[..., c], 0), 1.5, mode="constant") / w for c in range(3)], -1)
    s[~ok] = np.nan
    n = np.cross(np.gradient(s, axis=0), np.gradient(s, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return n / np.linalg.norm(n, axis=-1, keepdims=True)


def slopes(flat, ok, window=WINDOW):
    """How far the layers rise, in um per step of the grid, along the rows and along the columns. nan where it can't be told."""
    v = np.stack([_mean(flat[..., k], ok) for k in range(flat.shape[-1])], -1)
    v = gaussian_filter1d(v, 1.0, axis=-1)
    v = v - gaussian_filter1d(v, 5, axis=-1)
    weight, deep = np.exp(-0.5 * (DEPTHS_UM / 130) ** 2), np.gradient(v, DEPTHS_UM, axis=-1)
    out = []
    for axis in (0, 1):
        step, good = np.zeros_like(v), np.zeros(ok.shape, bool)
        before, after, middle = ([slice(None)] * 2 for _ in range(3))
        before[axis], after[axis], middle[axis] = slice(0, -2), slice(2, None), slice(1, -1)
        before, after, middle = tuple(before), tuple(after), tuple(middle)
        step[middle] = (v[after] - v[before]) / 2
        good[middle] = ok[after] & ok[before]
        good &= ok
        up = gaussian_filter(np.where(good, -(step * deep * weight).sum(-1), 0), window, mode="constant")
        size = gaussian_filter(np.where(good, (deep**2 * weight).sum(-1), 0), window, mode="constant")
        out.append(np.where(good, up / np.maximum(size, 1e-9), np.nan))
    return out


def added_up(rise, ok):
    """The height, in um, whose steps along rows and columns come nearest to these slopes."""
    at = np.full(ok.shape, -1)
    at[ok] = np.arange(ok.sum())
    rows, cols, ones, want, n = [], [], [], [], 0
    for axis, s in enumerate(rise):
        one, two = (at[:-1], at[1:]) if axis == 0 else (at[:, :-1], at[:, 1:])
        step = (s[:-1] + s[1:]) / 2 if axis == 0 else (s[:, :-1] + s[:, 1:]) / 2
        use = (one >= 0) & (two >= 0) & np.isfinite(step)
        k = use.sum()
        rows += [np.arange(n, n + k)] * 2
        cols += [two[use], one[use]]
        ones += [np.ones(k), -np.ones(k)]
        want.append(step[use])
        n += k
    m = coo_matrix((np.concatenate(ones), (np.concatenate(rows), np.concatenate(cols))), shape=(n, ok.sum())).tocsr()
    out = np.full(ok.shape, np.nan)
    out[ok] = spsolve((m.T @ m + 1e-6 * identity(ok.sum())).tocsc(), m.T @ np.concatenate(want))
    return out


def lean(xyz, piece, other, node_mm, voxel_um, ct, scale=1.0):
    """How far, in um, the layers of the scan climb against a piece just before it meets the other one. None if it can't be told.
    xyz: mesh of the trace. piece, other: their nodes. ct: the scan at half the size, scale: from the mesh to the full size."""
    far = distance_transform_edt(~other) * node_mm
    ok = piece & (xyz > 0).all(-1) & (far < LOOK_MM + far[piece].min())
    if ok.sum() < LEAST:
        return None
    i, j = np.nonzero(ok)
    box = slice(i.min(), i.max() + 1), slice(j.min(), j.max() + 1)
    ok, x, far = ok[box], xyz[box].astype(float), far[box]
    if min(ok.shape) < 3:
        return None
    grid = np.stack(np.meshgrid(*(np.arange(0, n - 1.001, STEP_MM / node_mm) for n in ok.shape), indexing="ij"))
    a, b = np.floor(grid).astype(int)
    good = ok[a, b] & ok[a + 1, b] & ok[a, b + 1] & ok[a + 1, b + 1]
    x = np.stack([map_coordinates(x[..., c], grid, order=1) for c in range(3)], -1)
    far = map_coordinates(far, grid, order=1)
    n = _normals(x, good) if min(good.shape) > 2 else np.full(x.shape, np.nan)
    good &= np.isfinite(n).all(-1)
    if good.sum() < LEAST:
        return None
    flat = np.zeros((*good.shape, len(DEPTHS_UM)), np.float32)
    points = (x[good][:, None] + n[good][:, None] * (DEPTHS_UM / voxel_um)[None, :, None]) * scale
    flat[good] = ct.sample((points + 0.5) / 2 - 0.5)
    up, far = added_up(slopes(flat, good), good), far - far[good].min()
    ends = [up[good & np.isfinite(up) & (far >= lo) & (far < hi)] for lo, hi in ((0, NEAR_MM), BACK_MM)]
    return None if min(map(len, ends)) < LEAST else abs(float(np.median(ends[0]) - np.median(ends[1])))


def _box(one, two, reach):
    """The part of the grid where the two pieces can be near each other."""
    r = int(np.ceil(reach)) + 2
    ends = []
    for p in (one, two):
        i, j = np.nonzero(p)
        ends.append((i.min() - r, i.max() + r + 1, j.min() - r, j.max() + r + 1))
    (a, b, c, d), (e, f, g, h) = ends
    return slice(max(a, e, 0), max(min(b, f), 0)), slice(max(c, g, 0), max(min(d, h), 0))


def size_at_the_cut(one, two, node_mm):
    """Of two pieces, the smaller one's depth behind the rim that faces the other, in mm, and its area in mm2."""
    found = []
    for piece, far in ((one, distance_transform_edt(~two)), (two, distance_transform_edt(~one))):
        found.append((float(np.percentile(far[piece], 98) - far[piece].min()) * node_mm, piece.sum() * node_mm**2))
    return tuple(min(x) for x in zip(*found))


def carried_on(xyz, one, two, node_mm, voxel_um):
    """How far apart, in um, the two pieces pass in the middle of the gap when the shape of each is carried on. None if they touch."""
    box = _box(one, two, LOOK_MM / node_mm)
    xyz, one, two = xyz[box].astype(float), one[box] & (xyz[box] > 0).all(-1), two[box] & (xyz[box] > 0).all(-1)
    if min(one.sum(), two.sum()) < 20 or min(one.shape) < 3:
        return None
    a, b = distance_transform_edt(~one) * node_mm, distance_transform_edt(~two) * node_mm
    gap = min(a[two].min(), b[one].min())
    middle = np.argwhere(~one & ~two & (a + b <= gap + 0.35) & (np.abs(a - b) <= max(0.2, node_mm))).astype(float)
    if not len(middle):
        return None
    ends = []
    for piece, far in ((one, b), (two, a)):
        q = np.argwhere(piece & (far <= gap + 1.6))
        q = q[np.linspace(0, len(q) - 1, min(len(q), 900)).astype(int)]
        try:
            ends.append(RBFInterpolator(q.astype(float), xyz[q[:, 0], q[:, 1]], kernel="thin_plate_spline", smoothing=3, degree=1)(middle))
        except (ValueError, np.linalg.LinAlgError):  # too few nodes, or all in one line
            return None
    m = np.where((one if one.sum() > two.sum() else two)[..., None], xyz, np.nan)
    n = np.cross(np.gradient(m, axis=0), np.gradient(m, axis=1))
    n = n[np.isfinite(n).all(-1)]
    if not len(n):
        return None
    n = n.mean(0)
    return float(np.median(np.abs((ends[0] - ends[1]) @ (n / np.linalg.norm(n))))) * voxel_um


def climbs_between(xyz, one, two, node_mm, voxel_um, ct, scale=1.0):
    """How far, in um, the layers of the scan climb from one piece to the other, over a smooth surface laid between them. The mesh in the
    gap isn't used: it may be what is wrong. None if it can't be told."""
    box = _box(one, two, LOOK_MM / node_mm)
    xyz, one, two = xyz[box], one[box] & (xyz[box] > 0).all(-1), two[box] & (xyz[box] > 0).all(-1)
    if min(one.sum(), two.sum()) < LEAST or min(one.shape) < 3:
        return None
    known, a, b = one | two, distance_transform_edt(~one), distance_transform_edt(~two)
    x = np.where(known[..., None], xyz, 0).astype(float)
    hole = np.argwhere(~known & (a + b < ACROSS_MM / node_mm))
    if len(hole):
        near = np.argwhere(known & (distance_transform_edt(known) < 14))
        near = near[np.random.default_rng(0).permutation(len(near))[:900]]
        try:
            x[tuple(hole.T)] = RBFInterpolator(near, x[tuple(near.T)], smoothing=1.0, neighbors=min(80, len(near)))(hole)
        except (ValueError, np.linalg.LinAlgError):
            return None
    a, b = a * node_mm, b * node_mm
    ok = (x > 0).all(-1) & (np.maximum(a, b) < LOOK_MM)
    grid = np.stack(np.meshgrid(*(np.arange(0, n - 1.001, STEP_MM / node_mm) for n in ok.shape), indexing="ij"))
    i, j = np.floor(grid).astype(int)
    good = ok[i, j] & ok[i + 1, j] & ok[i, j + 1] & ok[i + 1, j + 1]
    x = np.stack([map_coordinates(x[..., c], grid, order=1) for c in range(3)], -1)
    n = _normals(x, good) if min(good.shape) > 2 else np.full(x.shape, np.nan)
    good &= np.isfinite(n).all(-1)
    if good.sum() < LEAST:
        return None
    flat = np.zeros((*good.shape, len(DEPTHS_UM)), np.float32)
    flat[good] = ct.sample(((x[good][:, None] + n[good][:, None] * (DEPTHS_UM / voxel_um)[None, :, None]) * scale + 0.5) / 2 - 0.5)
    up = added_up(slopes(flat, good, WINDOW / 2), good)
    ends = []
    for piece, far in ((one, b), (two, a)):
        on, far = map_coordinates(piece.astype(float), grid, order=0) > 0.5, map_coordinates(far, grid, order=1)
        if not (good & on).any():
            return None
        far = far - far[good & on].min()
        ends.append(up[good & on & np.isfinite(up) & (far >= SIDES_MM[0]) & (far < SIDES_MM[1])])
    return None if min(map(len, ends)) <= LEAST else abs(float(np.median(ends[0]) - np.median(ends[1])))
