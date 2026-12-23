"""Fibre profiles and their comparison. Pure numpy, no training, no GPU.

Strips are (layer, row, col) arrays. The gap edge is the last row of the near strip and the first row
of the far strip, so the fibres that cross the gap run along the rows' axis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d


@dataclass(frozen=True)
class Params:
    """Lengths in millimetres. The defaults were chosen on PHerc0139."""

    strip: float = 3.0  # strip height, along the fibres
    width: float = 24.0  # strip width, across the fibres
    block: float = 2.8  # width compared as one rigid piece
    max_shift: float = 1.3  # sideways search
    fine: float = 0.019  # band-pass limits (Gaussian sigma)
    coarse: float = 0.22
    max_slope: float = 0.2  # fibre tilt searched, as sideways / along
    max_trend: float = 1.5  # shift change allowed per block, in pixels
    vertical_weights: tuple = (0.6, 0.6, 1.4, 0.4)  # depth bands, when the fibres run along mesh rows
    horizontal_weights: tuple = (0.9, 1.3, 0.8, 0.5)
    min_strength: float = 4.0  # winner above chance level, in SDs of chance scores
    min_margin: float = 1.5  # winner above the runner-up, in the same unit


def bands(stack, n=4):
    """Average the layers into n depth bands. Zero means "no data"."""
    edges = np.linspace(0, stack.shape[0], n + 1).round().astype(int)
    return np.stack([stack[a:b].astype(np.float32).mean(0) for a, b in zip(edges[:-1], edges[1:])])


def describe(strip, near, gap_px, px_mm, weights, p=Params()):
    """One fibre profile (band, col) per strip, straightened towards the middle of the gap."""
    b = bands(strip)
    h, w = b.shape[1:]
    if not (b > 0).any():
        raise ValueError("strip holds no data")
    b = np.where(b > 0, b, b[b > 0].mean())
    b = gaussian_filter1d(b, p.fine / px_mm, axis=-1) - gaussian_filter1d(b, p.coarse / px_mm, axis=-1)
    slopes = np.linspace(-p.max_slope, p.max_slope, 21)
    out = np.zeros((len(slopes), b.shape[0], w), np.float32)
    for r in range(0, h - 1, 2):
        dist = (h - 1 - r if near else r) + gap_px / 2
        pair = b[:, r] + b[:, r + 1]
        for k, s in enumerate(slopes):
            out[k] += np.roll(pair, int(round(s * (dist if near else -dist))), -1)
    out /= h
    # each column takes the slope that makes the fibres line up best around it
    energy = (out**2 * np.asarray(weights)[None, :, None]).sum(1)
    energy = gaussian_filter1d(gaussian_filter1d(energy, p.block / px_mm / 2, axis=-1), 1, axis=0)
    best = energy.argmax(0)
    return np.take_along_axis(out, np.broadcast_to(best, (1, b.shape[0], w)), 0)[0]


def _unit(x):
    x = x - x.mean(-1, keepdims=True)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def compare(near, far, px_mm, weights, p=Params()):
    """Return (score, block centres, shift of each block), shifts and centres in pixels."""
    weights = np.asarray(weights, float)
    bw, lag = int(round(p.block / px_mm)), int(round(p.max_shift / px_mm))
    starts = range(lag, near.shape[-1] - bw - lag + 1, bw)
    if len(starts) < 2:
        raise ValueError("strip too narrow for the block size and shift range")
    curves = []
    for x in starts:
        u = _unit(near[:, x : x + bw])
        v = _unit(np.lib.stride_tricks.sliding_window_view(far[:, x - lag : x + bw + lag], bw, -1))
        curves.append((np.einsum("blw,bw->bl", v, u) * weights[:, None]).sum(0) / weights.sum())
    c = gaussian_filter1d(np.array(curves), 1.5, axis=-1)
    n, size = c.shape
    t = np.arange(n) - (n - 1) / 2
    best = (-np.inf, None)
    for trend in np.linspace(-p.max_trend, p.max_trend, 7):
        off = np.round(t * trend).astype(int)
        m = int(abs(off).max())
        lags = np.arange(m, size - m)
        if not len(lags):
            continue
        total = c[np.arange(n)[:, None], lags[None] + off[:, None]].mean(0)
        k = int(total.argmax())
        if total[k] > best[0]:
            best = (float(total[k]), lags[k] + off - lag)
    return best[0], np.array(starts) + bw // 2, best[1]


def chance_scores(near, far, px_mm, weights, p=Params(), n=6):
    """Scores of the same two strips put together wrongly: slid far sideways, and mirrored."""
    w = far.shape[-1]
    step = w // (n + 1)
    out = []
    for flip in (False, True):
        f = far[:, ::-1] if flip else far
        out += [compare(near, np.roll(f, step * (k + 1), -1), px_mm, weights, p)[0] for k in range(n)]
    return out


def rank(scores, chance, p=Params()):
    """Order candidates and say whether the winner can be trusted.

    The winner must beat both chance and the runner-up. Beating the runner-up alone is not enough: when the
    true sheet is not among the candidates, some wrong one still comes first.
    """
    order = sorted(scores, key=scores.get, reverse=True)
    out = {"order": order, "strength": None, "margin": None, "verdict": "unsure"}
    if not order:
        return out
    mean, sd = float(np.mean(chance)), float(np.std(chance)) + 1e-9
    out["strength"] = (scores[order[0]] - mean) / sd
    second = scores[order[1]] if len(order) > 1 else mean
    out["margin"] = (scores[order[0]] - second) / sd
    if out["strength"] >= p.min_strength and out["margin"] >= p.min_margin:
        out["verdict"] = "match"
    return out


# How much the fibre score counts, how much the distance counts, and the bar an answer must pass against "none of
# these". Fitted by fit_weights() on hidden gaps in PHerc. 139 and 172; see README.
WEIGHTS = (0.973, 1.866, -7.716)
SAME_UM = 47.0  # two surfaces closer than this cannot be told apart
MIN_CONFIDENCE = 0.8


def _logits(strength, distance_um, weights):
    a, b, none = weights
    z = a * np.asarray(strength, float) - b * np.log(np.asarray(distance_um, float) + 37.0)
    z = np.append(z, none)
    return z - z.max()


def combine(strength, distance_um, weights=WEIGHTS):
    """Probability of each candidate, and last of "none of these".

    strength: fibre score above chance, in standard deviations. distance_um: how far each candidate lies from the
    place where the scan leads the source sheet.
    """
    e = np.exp(_logits(strength, distance_um, weights))
    return e / e.sum()


def fit_weights(cases):
    """cases: (strength, distance_um, right) per gap; right marks the correct candidates. Each gap is used twice,
    once as it is and once without its correct candidates, where the answer is "none of these"."""
    from scipy.optimize import minimize

    def loss(w):
        total = 0.01 * (w[0] ** 2 + w[1] ** 2)
        for strength, distance, right in cases:
            total -= np.log(combine(strength, distance, w)[:-1][right].sum() + 1e-12)
            total -= np.log(combine(strength[~right], distance[~right], w)[-1] + 1e-12)
        return total

    return tuple(minimize(loss, WEIGHTS, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-3, fatol=1e-3)).x)
