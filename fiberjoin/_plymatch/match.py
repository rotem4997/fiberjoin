"""Which of several sheets carries on the fibres of a broken one."""

import json
from pathlib import Path

import numpy as np
import torch
from fiberjoin.core import combine

from .network import CONTEXT, HALVED, trained
from .strips import PIXEL_UM, SEARCH, Gap, along_fibres, both_sides, moved, published

SLIDES = 6  # ways of putting two strips together wrongly, straight and mirrored, that show what chance gives
WEIGHTS = tuple(json.loads((Path(__file__).parent / "weights.json").read_text()))


def strengths(source, candidates, gap, networks=None, layers=published, at_um=None):
    """How much better each candidate's fibres match than chance would, in standard deviations of chance."""
    networks = networks or trained()
    near, far, width, pixel = both_sides(source, candidates, gap, layers, at_um)
    scale = pixel * 1000 / PIXEL_UM
    length = int(width * scale) // 64 * 64
    bands_apart = round(gap.gap_mm * 2) + 1

    strip, lean = along_fibres(near, pixel)
    first = max(0, round(near.margin * scale) - CONTEXT)
    before = round(near.margin * scale) - first
    strip = strip[None, :, :, first : first + length + 2 * CONTEXT]
    strip = np.pad(strip, ((0, 0), (0, 0), (0, 0), (0, length + 2 * CONTEXT - strip.shape[-1])))
    scores, by_chance = [], []
    with torch.inference_mode():
        patterns = [
            net.pattern(torch.from_numpy(strip.astype(np.float32)), gap.upright)[0, :, before // HALVED : (before + length) // HALVED]
            for net in networks
        ]
        for other in far:
            score, chance = compared(networks, patterns, other, lean, length, bands_apart, scale, pixel, gap.upright)
            scores.append(score)
            by_chance.append(chance)
    scores, by_chance = np.array(scores), np.array(by_chance)
    return ((scores - by_chance.mean((0, 2))) / (by_chance.std((0, 2)) + 1e-9)).mean(1)


def compared(networks, patterns, far, lean, length, bands_apart, scale, pixel, upright):
    strip = across_from(far, lean, length, bands_apart, scale, pixel)
    half, edge = length // HALVED, CONTEXT // HALVED
    slides = [half * k // (SLIDES + 1) for k in range(1, SLIDES + 1)]
    scores, chance = [], []
    for net, near in zip(networks, patterns):
        straight, mirrored = (
            net.pattern(torch.from_numpy(s[None].copy()), upright)[0, :, edge:-edge] for s in (strip, strip[..., ::-1])
        )
        scores.append(net.agreement(near, straight))
        chance.append([net.agreement(near, torch.roll(p, -s, -1)) for p in (straight, mirrored) for s in slides])
    return scores, chance


def across_from(far, lean, length, bands_apart, scale, pixel, search=SEARCH):
    """The far strip on the networks' grid, moved to where straight fibres from the near one would arrive."""
    strip, far_lean = along_fibres(far, pixel)
    # each lean points away from the gap, so fibres that run straight across have opposite ones
    drift = 0.5 * (np.median(far_lean) - np.median(lean)) * bands_apart
    at = np.arange(length + 2 * (search + CONTEXT)) + far.margin * scale + drift - search - CONTEXT
    return (moved(strip, at) * ((at >= 0) & (at < strip.shape[-1] - 1))).astype(np.float32)


def probabilities(strength, distance_um):
    """Chance that each candidate is the one, and last that none is, by fiberjoin's rule with weights fitted to our strengths.

    `distance_um` is how far each candidate lies from where the scan leads the sheet.
    """
    return combine(strength, distance_um, WEIGHTS)
