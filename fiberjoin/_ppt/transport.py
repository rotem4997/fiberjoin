"""Integrate local CT profile shifts on a grid with fixed trusted vertices."""

import numpy as np
from scipy import ndimage as ndi, sparse
from .solve import solve as spsolve
from .plate import thin_plate_fill


def normals(p, v):
    tang = []
    for k in (0, 1):
        shifts = []
        for sign in (-1, 1):
            ok = np.roll(v, sign, k)
            ok[
                (0 if sign == 1 else -1,)
                if k == 0
                else (slice(None), 0 if sign == 1 else -1)
            ] = False
            shifts.append(np.where(ok[..., None], np.roll(p, sign, k), p))
        tang.append(shifts[0] - shifts[1])
    n = np.cross(*tang)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    out = n / np.maximum(length, 1e-9)
    # A jagged boundary can lack a tangent in one axis. Extend unit normals
    # through valid four-connected neighbors only, for up to three cells.
    bad = v & (length[..., 0] < 1e-9)
    for _ in range(3):
        if not bad.any():
            break
        z = ndi.convolve(
            np.where((v & ~bad)[..., None], out, 0.0),
            ndi.generate_binary_structure(2, 1)[..., None].astype(float),
            mode="constant",
        )
        norm = np.linalg.norm(z, axis=-1)
        fill = bad & (norm > 0.25)
        out[fill] = z[fill] / norm[fill, None]
        bad[fill] = False
    return out


def standard(a):
    z = a - a.mean(-1, keepdims=True)
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-6)


def register(a, b, r=4):
    # Compare the same central interval in both directions.
    def scores(x, y):
        t = standard(x[:, r:-r])
        return np.stack(
            [
                (t * standard(y[:, r + i : y.shape[1] - r + i])).sum(1)
                for i in range(-r, r + 1)
            ],
            1,
        )

    c = (scores(a, b) + scores(b, a)[:, ::-1]) / 2
    row = np.arange(len(a))
    j = c.argmax(1)
    m = c[row, j]
    left = c[row, np.maximum(j - 1, 0)]
    h = c[row, np.minimum(j + 1, 2 * r)]
    delta = (h - left) * 0.5 / np.maximum(2 * m - h - left, 1e-6)
    # With no contrast all lags tie. Avoid argmax's spurious -r drift.
    shift = np.where(np.ptp(c, axis=1) < 1e-6, 0.0, np.clip(j - r + delta, -r, r))
    return shift, np.maximum(m, 0.05) ** 2


def integrate(profiles, region, solve, robust=True, variant=None):
    index = np.full(region.shape, -1)
    index[region] = np.arange(region.sum())
    a, b = [], []
    for dim in (0, 1):
        first, second = np.moveaxis(index, dim, 0)[:-1], np.moveaxis(index, dim, 0)[1:]
        valid = (first >= 0) & (second >= 0)
        a.extend(first[valid])
        b.extend(second[valid])
    a, b = np.array(a), np.array(b)
    delta, w = register(profiles[a], profiles[b])
    n = len(a)
    L = sparse.csr_matrix(
        (np.r_[-np.ones(n), np.ones(n)], (np.tile(np.arange(n), 2), np.r_[a, b])),
        shape=(n, len(profiles)),
    )[:, solve[region]]
    if variant in ("smooth", "cycles"):
        # Laplacian of displacement at free nodes penalises curvature, not tilt.
        lap = L.T @ L
        penalty = 0.12 * (lap.T @ lap)
        if variant == "cycles":
            # Each elementary face votes against its least consistent shifts.
            # Compare the directed sum round a quad to the expected zero.
            field = np.zeros((2, *region.shape))
            ii, jj = np.nonzero(region)
            direction = (ii[a] == ii[b]).astype(int)
            field[direction, ii[a], jj[a]] = delta
            full = region[1:, 1:] & region[1:, :-1] & region[:-1, 1:] & region[:-1, :-1]
            loop = np.abs(
                np.diff(field[1], axis=0)[:, :-1] - np.diff(field[0], axis=1)[:-1, :]
            )
            votes = np.zeros_like(field)
            for dim in (0, 1):
                for step in (0, 1):
                    sl = [slice(0, -1), slice(0, -1)]
                    sl[1 - dim] = slice(step, None if step else -1)
                    votes[(dim, *sl)] += np.where(full, loop, 0)
            w = w / np.sqrt(1 + (votes[direction, ii[a], jj[a]] / 3) ** 2)
    else:
        penalty = 0
    weight = w
    for _ in range(4 if robust else 1):
        A = L.T @ sparse.diags(weight)
        d = spsolve((A @ L + penalty).tocsc(), A @ delta)
        weight = w / np.sqrt(1 + ((L @ d - delta) / 0.65) ** 2)
    return d


def reconstruct(p, known, solve, vol=None, method="smooth", plate=None):
    if (known & solve).any() or not solve.any() or not known.any():
        raise ValueError("need nonempty disjoint masks")
    if not np.isfinite(p[known]).all() or (p[known] < 0).any():
        raise ValueError("invalid anchor")
    labels, n = ndi.label(solve)
    ring = ndi.binary_dilation(known) & solve
    if len(np.unique(labels[ring])) != n:
        raise ValueError("unanchored component")
    q = thin_plate_fill(np.where(known[..., None], p, 0.0), known, solve) if plate is None else plate.copy()
    if method == "plate":
        return q
    v = known | solve
    normal = normals(q, v)
    region = ndi.binary_dilation(solve) & v
    if (np.linalg.norm(normal[region], axis=-1) < 0.9).any():
        raise ValueError("degenerate normal")
    t = np.arange(-15, 16)
    profiles = vol.sample(q[region, None] + normal[region, None] * t[None, :, None])
    profiles = ndi.gaussian_filter1d(profiles, 0.8, axis=1)
    if method == "bright":
        d = profiles[solve[region], 9:22].argmax(1) - 6
    elif method in ("transport", "robust", "refocus", "smooth", "cycles"):
        d = integrate(profiles, region, solve, method == "robust", method)
    else:
        raise ValueError(method)
    if method == "refocus":
        # Recenter only the CT evidence, preserving the original normal frame.
        shift = np.zeros(region.shape)
        shift[solve] = d
        idx = shift[region, None] + np.arange(-9, 10)[None, :] + 15
        active = np.arange(len(idx))[:, None]
        fine = ndi.map_coordinates(
            profiles, np.broadcast_arrays(active, idx), order=1, mode="nearest"
        )
        d = d + integrate(fine, region, solve, False)
    q[solve] += normal[solve] * d[:, None]
    return q


def detect(p, v):
    """Cut implausibly long edges, return small enclosed components only."""
    ix = np.full(v.shape, -1)
    ix[v] = np.arange(v.sum())
    src = []
    dst = []
    for k in [0, 1]:
        i = np.moveaxis(ix, k, 0)
        ok = (i[1:] >= 0) & (i[:-1] >= 0)
        edges = np.linalg.norm(np.diff(np.moveaxis(p, k, 0), axis=0), axis=-1)
        if not ok.any():
            return np.zeros_like(v)
        keep = ok & (edges < 1.65 * np.median(edges[ok]))
        src.extend(i[:-1][keep])
        dst.extend(i[1:][keep])
    g = sparse.csr_matrix((np.ones(len(src)), (src, dst)), shape=(v.sum(), v.sum()))
    _, ids = sparse.csgraph.connected_components(g, directed=False)
    sizes = np.bincount(ids)
    allow = (sizes >= 9) & (sizes <= min(v.sum() * 0.25, 4096))
    border = v & ~ndi.binary_erosion(v)
    allow[ids[border[v]]] = False
    target = np.zeros_like(v)
    target[v] = allow[ids]
    return target


def repair(p, v, volume=None, method="smooth"):
    s = detect(p, v)
    if not s.any():
        return p.copy(), s
    pred = reconstruct(p, v & ~s, s, volume, method)
    out = p.copy()
    out[s] = pred[s]
    return out, s
