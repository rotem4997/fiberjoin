"""Solve the symmetric positive definite systems of this package. The mesh strips are long and narrow, so after reordering
the matrix is a thin band, and a band solver is many times faster than a general sparse one. The answer is the same."""

import numpy as np
from scipy.linalg import LinAlgError, cholesky_banded, cho_solve_banded
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import splu


def factorized(a):
    a = a.tocsr()
    order = reverse_cuthill_mckee(a, symmetric_mode=True)
    c = a[order][:, order].tocoo()
    low = c.row >= c.col
    i, j, x = c.row[low], c.col[low], c.data[low]
    width = int((i - j).max(initial=0)) + 1
    if width * a.shape[0] < 1e8:
        band = np.zeros((width, a.shape[0]))
        np.add.at(band, (i - j, j), x)
        try:
            factor = cholesky_banded(band, lower=True, overwrite_ab=True, check_finite=False)
        except LinAlgError:
            pass
        else:

            def solve(b):
                out = np.empty(b.shape)
                out[order] = cho_solve_banded((factor, True), b[order], check_finite=False)
                return out

            return solve
    return splu(a.tocsc()).solve


def solve(a, b):
    return factorized(a)(np.asarray(b))
