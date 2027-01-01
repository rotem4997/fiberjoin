"""A second opinion on the fibres: Carl Lange's plymatch ranks the candidates that `match` compared. It never decides."""
from __future__ import annotations

import json
import re
from functools import partial

import numpy as np

from .match import SIZES
from .segment import View

CREDIT = dict(name="plymatch 8c2031e", by="Carl Lange", licence="MIT", link="https://github.com/CarlQLange/vesuvius-plymatch")
NETWORKS = ("139", "172")  # the scroll each was trained on
WHY = "a ranking only: in our checks on used places, with strips from volumes, plymatch was sure and wrong, or sure with the right sheet hidden, in 9 of 181"


STRIPS = dict(volume="read from the published surface volumes (the author's own count this way: 106 of 137 right first)",
              scan="drawn from the scan (the author's own count this way, on a surface disturbed on purpose: 94 of 137 right first)")


SURE, OWN = 0.8, 0.1  # plymatch at least this sure, and our own chance for the same sheet at least this
DEPTHS_UM, AT_MESH = (-79, -40, 0, 40, 79), 0.6  # its fibres must fit at the mesh at least this well, against the best of these distances from it: in a tight stack the
# strip of a neighbour, 0.26 mm thick, holds fibres of the right sheet too. All chosen on used places. On 268 of them the hint is right at 102,
# wrong at 1, and at 3 it names a sheet though the right one is hidden; without the depths 112, 1 and 7 (`match` alone 76, 0 and 2). It missed our marks for a link, so it links nothing


class NoReader(ValueError):
    """plymatch cannot be asked here."""


def ready():
    """Say at once what is missing, before the long part."""
    try:
        import torch  # noqa: F401
    except ImportError:
        raise NoReader("--reader plymatch needs PyTorch, which fiberjoin does not install by itself: "
                       "pip install torch --index-url https://download.pytorch.org/whl/cpu") from None


def networks_for(listed, wanted=None):
    """Which networks to ask. One that learned from a scroll is not asked about that scroll, unless told to."""
    if wanted:
        return NETWORKS if wanted == "both" else (wanted,)
    text = json.dumps(listed)
    return tuple(n for n in NETWORKS if not re.search(rf"PHerc[._ ]*0*{n}(?!\d)", text, re.I)) or NETWORKS


def rank(source, edge, centre, side, gap_mm, candidates, found, ct, networks=NETWORKS, strips=None, disturbed=0, max_dist_mm=3.0):
    """The candidates of `found`, an answer of match() that followed the scan, ranked by plymatch's fibres and the same scan distances.

    ct: the scan. strips: read them from the published surface volumes ("volume") or draw them from the scan ("scan"); by default the first where all
    sheets have one. disturbed=1 draws them on a rippled surface, which is how plymatch's author checked it.
    """
    if found.get("extension") != "followed":
        raise NoReader("plymatch was not asked: its ranking also needs the scan to be followed over the gap")
    from ._plymatch.match import probabilities, strengths
    from ._plymatch.network import trained
    from ._plymatch.strips import Gap, carried_on

    gap = Gap(side, edge, centre, gap_mm, tuple(found.get("strip_mm", SIZES[-1])))
    names, sheets = [c["name"] for c in found["candidates"]], turns(source, gap, candidates, carried_on, max_dist_mm)
    have = all(finer_level(s) for s in {id(s): s for s in (source, *(sheets[n] for n in names))}.values())
    if strips == "volume" and not have:
        raise NoReader("plymatch was not asked: not every sheet has a surface volume one level finer than the list uses. Use --reader-strips scan")
    strips = strips or ("volume" if have else "scan")
    layers = dict(layers=from_scan(ct, source.voxel_um, disturbed)) if strips == "scan" else {}
    nets = [trained()[NETWORKS.index(n)] for n in networks]
    st = strengths(source, [sheets[n] for n in names], gap, nets, **layers)
    *chance, none = probabilities(st, [c["from_extension_um"] for c in found["candidates"]])
    order = np.argsort(-np.array(chance), kind="stable")
    both = agreed(names, chance, found["candidates"])
    if both and not at_its_mesh([float(strengths(source, [sheets[both]], gap, nets, at_um=um, **layers)[0]) for um in DEPTHS_UM]):
        both = None
    return dict(CREDIT, networks=[f"trained on PHerc. {n}" for n in networks], strips=STRIPS[strips], decides=False, both_readers_name=both, why=WHY, none_of_these=round(float(none), 3),
                ranking=[dict(name=names[k], strength=round(float(st[k]), 2), probability=round(float(chance[k]), 4)) for k in order])


def agreed(names, chance, compared):
    """The sheet that plymatch is sure of, if our own reading puts it first as well. compared: the candidates as match() gives them."""
    ours = [c["probability"] for c in compared]
    k = int(np.argmax(chance))
    return names[k] if chance[k] >= SURE and int(np.argmax(ours)) == k and ours[k] >= OWN else None


def at_its_mesh(strength):
    """Whether the fibres fit at the sheet's own mesh, and not mainly in front of it or behind it, where another sheet may lie. strength: at DEPTHS_UM."""
    return strength[DEPTHS_UM.index(0)] >= AT_MESH * max(strength)


def from_scan(ct, voxel_um, disturbed=0):
    """What plymatch asks for a place on a sheet, drawn from the scan. As many layers as published volumes have, about 0.26 mm, no thinner than 9 um or so."""
    from ._plymatch.redraw import drawn, scan

    averaged = max(1, round(9.4 / voxel_um))
    draw = partial(drawn, scan(ct.url, ct.scale, ct.cache), round(262 / (voxel_um * averaged)), averaged, 0, disturbed)

    def layers(segment, side, first, left, height, width, beyond_gap):
        if side in ("below", "right"):
            return draw(segment, side, first, left, height, width, beyond_gap)
        # drawn only draws downwards and to the right: ask for the same place from the other end, and turn it round
        across = 2 * View(segment, side).length
        out, layer_um = draw(segment, {"above": "below", "left": "right"}[side], across - first - height, left, height, width, beyond_gap)
        return out[:, ::-1], layer_um

    return layers


def turns(source, gap, candidates, carried_on, max_dist_mm):
    """The sheets by the names match() gave them: a mesh that goes round more than once competes with each of its turns."""
    px, view = source.px_mm, View(source, gap.side)
    height, across = (int(round(v / px)) for v in (gap.strip_mm[1], gap.gap_mm))
    u, v = view.from_pixel(*((gap.centre, gap.edge) if view.swap else (gap.edge, gap.centre)))
    target, here = carried_on(view, u, v, height, u + across + height / 2), np.array(view.to_pixel(u, v)) / source.per_node
    reach = max_dist_mm / (px / 2**source.level)
    return {t.name: t for c in candidates for t in c.turns(target, target, reach, here if c.name == source.name else None)}


def finer_level(segment):
    from .segment import _read

    return segment.level > 0 and _read(segment.volume, f"{segment.level - 1}/.zarray", segment.cache) is not None


def in_words(r):
    first, none = r["ranking"][0], r["none_of_these"]
    says = f"puts {first['name']} first, with chance {first['probability']:.2f}, and {none:.2f} that none is right"
    if none > 0.5:
        says = f"thinks that probably none of them is right ({none:.2f}); of these {first['name']} comes first"
    return (f"plymatch (Carl Lange, MIT, {r['link']}; network {' and '.join(r['networks'])}; strips {r['strips']}) {says}. "
            f"This is {r['why']}. It links nothing."
            + (f" Both readers name {r['both_readers_name']}, plymatch surely: a hint, not a match: on 268 used places it was right 102 times and wrong once, and at 3 it named a sheet when the right one was missing from the list. Not tested on fresh ones." if r["both_readers_name"] else ""))
