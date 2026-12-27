"""thin_plate_fill() of upstream_plate.py with the same equations, put together with arrays and solved in one step."""

import numpy as np
from scipy import sparse

from .solve import solve as solve_spd


def thin_plate_fill(p, known, solve, pad=12):
    rr, cc = np.nonzero(solve)
    box = np.s_[max(rr.min() - pad, 0) : rr.max() + pad + 1, max(cc.min() - pad, 0) : cc.max() + pad + 1]
    held, free = (known | solve)[box], solve[box]
    i, j = np.indices(held.shape)
    fixed = held & ~free
    coef = np.linalg.lstsq(np.c_[np.ones(fixed.sum()), i[fixed], j[fixed]], p[box][fixed].astype(float), rcond=None)[0]
    base = coef[0] + i[..., None] * coef[1] + j[..., None] * coef[2]
    rest = np.where(fixed[..., None], p[box] - base, 0.0).reshape(-1, 3)
    cell = np.arange(held.size).reshape(held.shape)
    ata = rhs = 0
    for parts, weights in (
        ((cell[:-2], cell[1:-1], cell[2:]), (1.0, -2.0, 1.0)),
        ((cell[:, :-2], cell[:, 1:-1], cell[:, 2:]), (1.0, -2.0, 1.0)),
        ((cell[:-1, :-1], cell[1:, :-1], cell[:-1, 1:], cell[1:, 1:]), (1.0, -1.0, -1.0, 1.0)),
    ):
        parts = np.stack([c.ravel() for c in parts], 1)
        parts = parts[held.ravel()[parts].all(1) & free.ravel()[parts].any(1)]
        n = len(parts)
        h = sparse.csr_matrix((np.tile(weights, n), parts.ravel(), np.arange(n + 1) * len(weights)), shape=(n, held.size))
        f = h[:, free.ravel()]
        ata, rhs = ata + f.T @ f, rhs - f.T @ (h @ rest)
    out = p.astype(float).copy()
    view = out[box]
    view[free] = solve_spd(ata + sparse.identity(ata.shape[0]) * 1e-9, rhs) + base[free]
    return out
