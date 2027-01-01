"""A small network that turns a strip of fibres into a pattern to compare. It runs on an ordinary processor."""

from functools import cache
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CONTEXT = 192  # pixels the network wants to see to either side of a strip
HALVED = 2  # patterns have half the resolution of the strip
STRIDE = 2  # and are compared at every second place
CHUNK = 32  # places averaged before the best alignment is looked for
LOCAL = 64  # reach of the running mean and spread
STEEPEST = 3  # largest change of shift from one chunk to the next


def running_mean(x, reach):
    total, n = F.pad(x.cumsum(-1), (1, 0)), x.shape[-1]
    start = (torch.arange(n) - reach).clamp(min=0)
    stop = (torch.arange(n) + reach + 1).clamp(max=n)
    return (total[..., stop] - total[..., start]) / (stop - start)


class Matcher(nn.Module):
    def __init__(self, depths=12, bands=8, width=40, features=64, pattern=48):
        super().__init__()
        # one first layer for gaps the vertical fibres cross, one for gaps the horizontal fibres cross
        self.c0 = nn.ModuleList(nn.Conv2d(depths, width, (1, 9), stride=(1, HALVED), padding=(0, 4)) for _ in range(2))
        self.c1 = nn.Conv2d(width, width, (3, 5), padding=(1, 2))
        self.band = nn.Conv2d(width, features, (bands, 1))
        self.r = nn.ModuleList(
            nn.Sequential(
                nn.GELU(), nn.Conv1d(features, features, 7, padding=3 * k, dilation=k, groups=4),
                nn.GELU(), nn.Conv1d(features, features, 1),
            )
            for k in (1, 2, 4)
        )
        self.out = nn.Conv1d(features, pattern, 1)
        self.tau = nn.Parameter(torch.tensor(1.5))
        self.pen = nn.Parameter(torch.tensor(1.0))

    def pattern(self, strip, upright):
        """[strips, depths, bands, length] -> [strips, features, length / 2], with even strength all along."""
        h = self.c0[1 if upright else 0](strip)
        h = h + self.c1(F.gelu(h))
        h = self.band(F.gelu(h))[:, :, 0]
        for layer in self.r:
            h = h + layer(h)
        e = self.out(h)
        e = e - running_mean(e, LOCAL)
        return e / torch.sqrt(running_mean((e * e).sum(1, keepdim=True), LOCAL) + 1e-3)

    def agreement(self, near, far):
        """How well two patterns agree, summed over every alignment that changes smoothly along the strip."""
        chunks = near.shape[-1] // CHUNK
        return float(self.agreements(near[None], far[None])[0, 0]) / chunks

    def agreements(self, near, far):
        """The same for every pair of some near and some far patterns, and not yet divided by the length."""
        length = near.shape[-1]
        shifts = range(far.shape[-1] - length + 1)
        alike = torch.stack([torch.einsum("ndx,mdx->nmx", near[..., ::STRIDE], far[..., s : s + length : STRIDE]) for s in shifts], 2)
        alike = F.avg_pool1d(alike.flatten(0, 1), CHUNK // STRIDE).unflatten(0, alike.shape[:2])
        alike, cost = alike * self.tau.exp() * CHUNK / 8, F.softplus(self.pen)
        total = alike[..., 0]
        for t in range(1, alike.shape[-1]):
            wide = F.pad(total, (STEEPEST, STEEPEST), value=-1e4)
            ways = [
                wide[..., STEEPEST + k : STEEPEST + k + len(shifts)] - cost * abs(k) for k in range(-STEEPEST, STEEPEST + 1)
            ]
            total = torch.logsumexp(torch.stack(ways), 0) + alike[..., t]
        return torch.logsumexp(total, -1)


@cache
def trained():
    """Two networks, each trained on one scroll: PHerc. 139 and PHerc. 172."""
    return [load(path) for path in sorted(Path(__file__).parent.glob("trained-on-*.pt"))]


def load(path):
    net = Matcher()
    net.load_state_dict(torch.load(path, weights_only=True))
    return net.eval()
