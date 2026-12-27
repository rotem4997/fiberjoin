"""Reorient a growing band, retaining fixed outside anchors."""

import numpy as np
from scipy import ndimage as ndi, sparse as sp
from .solve import factorized, solve as spsolve
from .transport import normals, integrate, reconstruct


def fair(p, valid, free, confidence, lam=6.0):
    """Hessian-regularized fit with soft observations, free boundary, and exact anchors."""
    idx = np.full(valid.shape, -1)
    idx[valid] = np.arange(valid.sum())

    def stencil(parts, weights):
        ok = np.minimum.reduce(parts) >= 0
        sub = np.stack([a[ok] for a in parts], axis=1)
        return sp.csr_matrix(
            (
                np.tile(weights, len(sub)),
                sub.ravel(),
                np.arange(len(sub) + 1) * len(parts),
            ),
            shape=(len(sub), valid.sum()),
        )

    H = sp.vstack(
        [stencil([t[:-2], t[1:-1], t[2:]], [1.0, -2.0, 1.0]) for t in (idx, idx.T)]
        + [
            stencil(
                [idx[:-1, :-1], idx[1:, :-1], idx[:-1, 1:], idx[1:, 1:]],
                [1.0, -1.0, -1.0, 1.0],
            )
        ]
    ).tocsr()
    a = free[valid]
    D = H[:, a]
    q = p.copy()
    weight = confidence[free]
    A = lam * (D.T @ D) + sp.diags(weight + 1e-10)
    rhs = weight[:, None] * p[free] - lam * (D.T @ (H[:, ~a] @ p[valid & ~free]))
    q[free] = spsolve(A, rhs)
    return q


def align(q, k, s, vol, amount=1.0, sig=1.0, radius=15):
    v = k | s
    reg = ndi.binary_dilation(s) & v
    n = normals(q, v)
    if sig:
        n = ndi.gaussian_filter(n * v[..., None], (sig, sig, 0))
        n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-8)
    if (np.linalg.norm(n[reg], axis=-1) < 0.9).any():
        raise ValueError("bad normal")
    ray = q[reg, None] + n[reg, None] * np.arange(-radius, radius + 1)[None, :, None]
    profiles = ndi.gaussian_filter1d(vol.sample(ray), 0.8, axis=1)
    d = integrate(profiles, reg, s, False, "smooth")
    out = q.copy()
    out[s] += amount * n[s] * d[:, None]
    return out


def march(p, k, s, vol, step=10, relax=5.0, refine=0, overlap=4):
    q = np.where(k[..., None], p, 0.0).astype(float)
    v = k.copy()
    distance = ndi.distance_transform_edt(~k)
    for bound in range(step, int(np.ceil(distance[s].max())) + step, step):
        band = s & (distance <= bound) & ~v
        if not band.any():
            continue
        old = v & ~k & (distance > bound - step - max(10, overlap))
        free = band | old
        local = free | (v & ndi.binary_dilation(free, iterations=3))
        init = fair(q, local, free, old.astype(float), relax)
        init[v] = q[v]
        moving = band | (old & (distance > bound - step - overlap))
        v |= band
        pred = align(init, v & ~moving, moving, vol)
        q = fair(pred, local, free, v.astype(float), relax * 0.35)
    for _ in range(refine):
        q = align(q, k, s, vol, 0.7, 1.6)
        q = fair(q, k | s, s, s.astype(float), 0.8)
    return q


def rerun(p, k, s, vol, passes=2):
    q = reconstruct(p, k, s, vol)
    for _ in range(passes):
        q = align(q, k, s, vol, 0.8, 1.8)
        q = fair(q, k | s, s, s.astype(float), 1.0)
    return q


def metric_project(p, k, s, loops=3, weight=0.05):
    """Local/global soft projection onto orthogonal tangents of measured length."""
    v = k | s
    ids = np.full(v.shape, -1)
    ids[v] = np.arange(v.sum())
    edges = []
    steps = []
    for ax in (0, 1):
        t = np.moveaxis(ids, ax, 0)
        ok = (t[:-1] >= 0) & (t[1:] >= 0)
        a, b = t[:-1][ok], t[1:][ok]
        edges.append((a, b))
        locked = k[v][a] & k[v][b]
        if not locked.any():
            raise ValueError("insufficient anchor geometry")
        steps.append(
            np.median(np.linalg.norm(p[v][b[locked]] - p[v][a[locked]], axis=1))
        )
    a, b = [np.concatenate(z) for z in zip(*edges)]
    m = len(a)
    D = sp.csr_matrix(
        (
            np.tile([-1.0, 1.0], m),
            np.stack([a, b], 1).ravel(),
            np.arange(0, m * 2 + 1, 2),
        ),
        shape=(m, v.sum()),
    )
    F = D[:, s[v]]
    anchors = D[:, k[v]] @ p[k]
    system = (F.T @ F + weight * sp.eye(s.sum())).tocsc()
    solve = factorized(system)
    q = p.copy()
    for _ in range(loops):
        pts = q[v]
        J = np.zeros((len(pts), 3, 2))
        for ax, (a, b) in enumerate(edges):
            delta = (pts[b] - pts[a]) / steps[ax]
            J[a, :, ax] += delta
            J[b, :, ax] += delta
        u, _, vt = np.linalg.svd(J, full_matrices=False)
        R = u @ vt
        rhs = np.concatenate(
            [
                steps[ax] * 0.5 * (R[a, :, ax] + R[b, :, ax])
                for ax, (a, b) in enumerate(edges)
            ]
        )
        q[s] = solve(F.T @ (rhs - anchors) + weight * p[s])
    return q


def adaptive(p, k, s, vol, passes=4, weight=0.05, plate=None):
    q = reconstruct(p, k, s, vol, plate=plate)
    for _ in range(passes):
        q = fair(align(q, k, s, vol, 0.8, 1.8), k | s, s, s.astype(float), 1.0)
        q = metric_project(q, k, s, weight=weight)
    return q


def staged(p, k, s, vol, passes=5):
    q = reconstruct(p, k, s, vol)
    for i in range(passes):
        q = fair(align(q, k, s, vol, 0.8, 1.8), k | s, s, s.astype(float), 1.0)
        q = metric_project(q, k, s, weight=0.005 if i == passes - 1 else 0.05)
    return q
