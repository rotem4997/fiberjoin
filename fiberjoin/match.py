"""Find which candidate surface continues a source surface across a gap."""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import replace
from pathlib import PurePosixPath

import numpy as np

from .core import (MIN_CONFIDENCE, SAME_UM, TOUCH_UM, WEAK_FIBRES, WEIGHTS, WEIGHTS_TWO, Params, above_chance, chance_scales, chance_scores, combine,
                   compare, compare_scales, describe, describe_scales, rank, self_strength)
from .extend import ROWS, extend
from .segment import View, _read

MIN_COVER = 0.8
SLIDE_MM = 0.4


def _cover(a):
    return float((a[a.shape[0] // 2] > 0).mean())


def match(source, edge, centre, side, gap_mm, candidates, p=Params(), max_dist_mm=3.0, exclude=None, ct=None, ref=None, measure_from=None,
          least_rows=ROWS, land=False):
    """edge: last source pixel before the gap, along the side's axis. centre: position along the edge.

    Where the far side lies is guessed by extending the source mesh in a straight line, so only the source
    and the candidates' own meshes are used. exclude(name) can drop candidates. measure_from: points; the distance of every candidate from them is reported.

    With ct, the scan the meshes were traced on, the source sheet is also followed through the gap, and the fibre
    match is weighed against how far each candidate lies from where that ends. least_rows, land: see extend().

    A mesh that goes round the scroll more than once competes with each of its turns. The turn that the source lies on
    keeps the mesh's name. ref: see Segment.turns; two opposite tests of one gap should share it.
    """
    px = source.px_mm
    h, w, gap = (int(round(v / px)) for v in (p.strip, p.width, gap_mm))
    weights = p.horizontal_weights if side in ("right", "left") else p.vertical_weights
    src = View(source, side)
    u_edge, v_mid = src.from_pixel(*((centre, edge) if src.swap else (edge, centre)))
    u0, v0 = u_edge + 1 - h, v_mid - w // 2
    strip = src.window(u0, v0, h, w)
    if strip is None or _cover(strip) < MIN_COVER:
        raise ValueError("the source strip leaves the segment or is mostly empty")
    us = np.arange(u0, u0 + h, source.per_node)
    nodes = [(u, src.node(u, v_mid)) for u in us]
    nodes = [(u, n) for u, n in nodes if n is not None]
    if len(nodes) < 4:
        raise ValueError("the source mesh has a hole at the edge")
    t = np.array([u for u, _ in nodes])
    fit = np.polyfit(t - t.mean(), np.array([n for _, n in nodes]), 1)
    target = fit[0] * (u_edge + gap + h / 2 - t.mean()) + fit[1]
    voxel_mm = px / 2**source.level
    near = describe(strip, True, gap, px, weights, p)
    near_two = describe_scales(strip, True, gap, px, p) if p.second else None
    scores, detail, skipped, chance, scores_two, chance_two = {}, {}, {}, [], {}, []
    here = np.array(src.to_pixel(u_edge, v_mid)) / source.per_node
    candidates = [t for c in candidates for t in c.turns(target, target if ref is None else ref, max_dist_mm / voxel_mm,
                                                         here if c.name == source.name else None)]
    for c in candidates:
        if exclude and exclude(c.name):
            continue
        if abs(c.px_mm - px) > 0.02 * px:
            raise ValueError(f"{c.name}: pixel size differs from the source")
        d, pixel = c.nearest(target)
        if d * voxel_mm > max_dist_mm:
            skipped[c.name] = f"{d * voxel_mm:.1f} mm away"
            continue
        far = View(c, side)
        u, v = far.from_pixel(*pixel)
        # a separate patch may start right at the gap: keep the strip inside its canvas
        u = int(np.clip(round(u - h / 2), 0, max(far.length - h, 0)))
        v = int(np.clip(round(v - w / 2), 0, max(far.width - w, 0)))
        a = far.window(u, v, h, w)
        if land and c.name == source.name and (a is None or _cover(a) < MIN_COVER):
            # beside a hole the far strip must lie on the mesh there is: slide it the shortest way
            for du in range(2, int(SLIDE_MM / px) + 1, 2):
                for move in (du, -du):
                    b = far.window(u + move, v, h, w)
                    if b is not None and _cover(b) >= MIN_COVER:
                        a, u = b, u + move
                        break
                if a is not None and _cover(a) >= MIN_COVER:
                    break
        if a is None or _cover(a) < MIN_COVER:
            skipped[c.name] = "too little surface at the expected place"
            continue
        far_profile = describe(a, False, gap, px, weights, p)
        s, mids, shift = compare(near, far_profile, px, weights, p)
        chance += chance_scores(near, far_profile, px, weights, p)
        scores[c.name] = s
        if p.second:
            far_two = describe_scales(a, False, gap, px, p)
            scores_two[c.name] = compare_scales(near_two, far_two, px, p)
            chance_two += chance_scales(near_two, far_two, px, p)
        links = []
        for m, k in zip(mids, shift):
            one, two = src.node(u_edge, v0 + m), far.node(u, v + m + k)
            if one is not None and two is not None:
                links.append([one.tolist(), two.tolist()])
        detail[c.name] = {"score": round(s, 4), "distance_mm": round(d * voxel_mm, 3), "links": links}
    out = rank(scores, chance, p)
    out.update(source=source.name, edge=int(edge), centre=int(centre), side=side, gap_mm=gap_mm, skipped=skipped,
               candidates=[{"name": n, **{k: v for k, v in detail[n].items() if k != "links"}} for n in out["order"]],
               links=detail[out["order"][0]]["links"] if out["order"] else [])
    out["extension"] = None
    out["chance"] = [round(float(np.mean(chance)), 4), round(float(np.std(chance)), 4)] if chance else None
    if ct is not None and out["order"]:
        strength = above_chance(list(scores.values()), chance)
        if p.second:
            strength = (strength + above_chance(list(scores_two.values()), chance_two)) / 2
        _weigh(out, detail, list(scores), strength, source, edge, centre, side, gap_mm, candidates, ct, p, least_rows, land)
    if measure_from is not None:
        segs = {c.name: c for c in candidates}
        for c in out["candidates"]:
            d = segs[c["name"]].distance(measure_from) if len(measure_from) else [np.nan]
            c["measured_um"] = round(float(np.median(d)) * source.voxel_um, 1) if len(measure_from) else None
    for k in ("strength", "margin"):
        if out[k] is not None:
            out[k] = round(out[k], 2)
    return out


# strip width and height in mm, largest first. More papyrus on both sides gives a clearer answer.
SIZES = ((48.0, 5.0), (48.0, 3.0), (24.0, 3.0))


def match_largest(source, edge, centre, side, gap_mm, candidates, p=Params(), ct=None, **options):
    """match() with the largest strip that can be measured there. The rule was fixed before its test on the held-out gaps.

    A size is passed over when a strip leaves its segment, when the scan cannot be followed, or when fewer than
    four candidates are left. Without ct only the size in p is used, since the larger ones were not tested so.

    "own_strength" says how clearly the source sheet
    recognises itself across a gap of this size; "fibres" is "weak" when that is too little to expect much of a match.
    """
    if ct is None:
        return match(source, edge, centre, side, gap_mm, candidates, p, ct=ct, **options)
    last = None
    for width, strip in SIZES:
        try:
            r = match(source, edge, centre, side, gap_mm, candidates, replace(p, width=width, strip=strip), ct=ct, **options)
        except ValueError as e:
            last = last if isinstance(last, dict) else e
            continue
        r["strip_mm"] = [width, strip]
        if r["extension"] == "followed" and len(r["order"]) >= 4:
            break
        last = r
    else:
        r = last
    if isinstance(r, ValueError):
        raise r
    own = _own_strength(source, edge, centre, side, gap_mm, replace(p, width=r["strip_mm"][0], strip=r["strip_mm"][1]))
    r["own_strength"] = None if own is None else round(own, 2)
    r["fibres"] = "unknown" if own is None else "weak" if own < WEAK_FIBRES else "clear"
    return r


def _own_strength(source, edge, centre, side, gap_mm, p):
    px = source.px_mm
    h, w, gap = (int(round(v / px)) for v in (p.strip, p.width, gap_mm))
    view = View(source, side)
    u_edge, v_mid = view.from_pixel(*((centre, edge) if view.swap else (edge, centre)))
    want = min(2 * h + gap, u_edge + 1)
    strip = view.window(u_edge + 1 - want, v_mid - w // 2, want, w)
    weights = p.horizontal_weights if side in ("right", "left") else p.vertical_weights
    return None if strip is None else self_strength(strip, h, gap, px, weights, p)


def _weigh(out, detail, names, strength, source, edge, centre, side, gap_mm, candidates, ct, p, least_rows=ROWS, land=False):
    """Replace the fibre-only answer in `out` by the one that also follows the scan."""
    out.update(verdict="unsure", confidence=None, none_of_these=None, same_place=[], extension=None)
    try:
        followed, plate = extend(source, edge, centre, side, gap_mm, p.width, ct, least_rows, land)
    except ValueError as e:
        out["extension"] = str(e)
        return
    segs = {c.name: c for c in candidates}
    apart = [float(np.median(segs[n].distance(followed))) * source.voxel_um for n in names]
    prob = combine(strength, apart, WEIGHTS_TWO if p.second else WEIGHTS)
    best = sorted(range(len(names)), key=lambda k: -prob[k])
    order = [names[k] for k in best]

    def beside(name, limit):
        landing = np.array([two for _, two in detail[name]["links"]])
        return [n for n in order if n != name and np.median(segs[n].distance(landing)) * source.voxel_um <= limit] if len(landing) else []

    out["same_place"] = beside(order[0], SAME_UM)
    sure = float(sum(prob[k] for k in best if names[k] in [order[0], *out["same_place"]]))
    out.update(order=order, confidence=round(sure, 3), none_of_these=round(float(prob[-1]), 3), extension="followed",
               verdict="match" if sure >= MIN_CONFIDENCE else "unsure", links=detail[order[0]]["links"],
               candidates=[{"name": names[k], "score": detail[names[k]]["score"], "strength": round(float(strength[k]), 2),
                            "from_extension_um": round(apart[k], 1), "probability": round(float(prob[k]), 4),
                            "touches": beside(names[k], TOUCH_UM)} for k in best])


def name_in_villa(folder, cache=None):
    """What villa's object store calls a tifxyz folder: the name in its meta.json, else the folder's own without its last ending."""
    try:
        given = json.loads(_read(str(folder), "meta.json", cache) or b"{}").get("name")
    except (OSError, ValueError, AttributeError):  # no connection, or not the JSON it should be: the links matter more than their name
        given = None
    return given or PurePosixPath(str(folder).replace("\\", "/").rstrip("/")).stem


def names_in_villa(folders, cache=None):
    """What villa calls each of these folders; None for one whose name another folder has too, because the store keeps one surface per name."""
    called, places = {n: name_in_villa(f, cache) for n, f in folders.items()}, {}
    for n, f in folders.items():
        places.setdefault(called[n], set()).add(str(f).rstrip("/"))
    return {n: name if len(places[name]) == 1 else None for n, name in called.items()}


def between(a, b, points, folders=None, **metadata):
    """One link in VC3D's point collection JSON, without its points. villa's object store reads the name as "tie these points to
    these two surfaces". Without it each point goes to the largest surface within reach: where the uncut trace is in the store too,
    both ends then land on that, and the link says nothing. The uuid is what the store tells links apart by; the same link always gets the same.
    folders: what villa calls each, from names_in_villa. A surface whose name isn't its own can't be found by it, so its links get a plain name."""
    one, two = ((folders or {}).get(n, n) for n in (a, b))
    told = f"fiberjoin {one} {two} {[[round(float(x), 2) for x in q] for q in points]}"
    return {"name": f"between_surfaces__{one}__{two}" if one and two else f"{a}_{b}", "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, told)),
            "color": [0.2, 0.8, 0.4], "metadata": {"winding_is_absolute": False, "tool": "fiberjoin", **metadata}}


def not_tied(pairs, folders):
    """A sentence for the user if some linked pairs can't be tied to their surfaces by name, else nothing."""
    lost = [pair for pair in pairs if any(folders.get(n, n) is None for n in pair)]
    if lost:
        shared = next(n for n in lost[0] if folders.get(n, n) is None)
        return (f"in villa's object store {shared} would have the same name as another surface. Links not tied to their surfaces by name: {len(lost)} of {len(pairs)} "
                "linked pairs. To tie them, give each folder its own name, in meta.json or ending in .tifxyz, and run again")


def point_collections(results, scale=1.0, folders=None):
    """Confident matches as same-winding point pairs, in VC3D's point collection JSON. folders: what villa calls each segment."""
    now, cols, pid = int(time.time() * 1000), {}, 0
    for r in results:
        if r["verdict"] != "match":
            continue
        for pair in r["links"]:
            pts = {}
            for q in pair:
                pts[str(pid)] = {"p": [float(x) * scale for x in q], "wind_a": None, "creation_time": now}
                pid += 1
            a, b = r["source"], r["order"][0]
            cols[str(len(cols))] = {**between(a, b, [q["p"] for q in pts.values()], folders, margin=r["margin"], pair=f"{a}_{b}"), "points": pts}
    return {"vc_pointcollections_json_version": "1", "collections": cols}
