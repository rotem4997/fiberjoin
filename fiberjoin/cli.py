from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import reader
from .core import MIN_CONFIDENCE, SAME_UM, WEIGHTS, WEIGHTS_TWO, Params, combine
from .extend import CT
from .match import match, match_largest, names_in_villa, not_tied, point_collections
from .pieces import HOLE_WIDE_MM, HOLLOW_SHARE, HOLLOW_TESTS, RenderedSegment, find_pieces, point_file, rejoin
from .segment import SIDES, Segment, TooThin, View


def load_ct(path):
    cfg = json.loads(Path(path).read_text())
    if not cfg.get("ct"):
        return None
    ct = CT(cfg["ct"], cfg.get("ct_scale", 1.0), cfg.get("cache") and os.path.expanduser(cfg["cache"]))
    if cfg.get("follow_um"):
        ct.node_voxels = cfg["follow_um"] * ct.scale / cfg["voxel_um"]
    return ct


def load_segments(path, only=None, left_out=None):
    """The listed segments by name. One with too little surface to use is left out, with a message; left_out collects those."""
    cfg = json.loads(Path(path).read_text())
    cache = cfg.get("cache") and os.path.expanduser(cfg["cache"])
    level, folder = cfg.get("level", 1), os.path.expanduser(cfg.get("surfaces", "surfaces"))
    out = {}
    for s in cfg["segments"]:
        if only is not None and s["name"] not in only:
            continue
        try:
            if "volume" in s:
                out[s["name"]] = Segment(s["name"], s["mesh"], s["volume"], cfg["voxel_um"], level, cache, cfg.get("layer_step", 1))
                continue
            if cfg.get("ct"):
                out[s["name"]] = RenderedSegment(s["name"], s["mesh"], cfg["voxel_um"], level, cfg["ct"], cfg.get("ct_scale", 1.0), cache, folder)
                continue
        except FileNotFoundError as e:
            sys.exit(f"fiberjoin: {s['name']}: not found: {e}")
        except TooThin:
            print(f"fiberjoin: {s['name']} is left out: too little surface to compare", file=sys.stderr)
            if left_out is not None:
                left_out.append(s["name"])
        except ValueError as e:
            sys.exit(f"fiberjoin: {s['name']}: {e}")
        else:
            sys.exit(f"fiberjoin: {s['name']} has no surface volume, and the list names no scan (ct) to build it from")
    return out


def can_write(*paths):
    """Find out now, not after an hour, whether the answers can be written. Makes the folders they go to."""
    for p in (Path(p) for p in paths if p):
        if p.is_dir():
            raise ValueError(f"{p} is a folder; give the name of a file")
        p.parent.mkdir(parents=True, exist_ok=True)
        new = not p.exists()
        with open(p, "ab"):
            pass
        if new:
            p.unlink()


_SEGS = {}


_CT = []


def _init(path):
    if not _SEGS:
        _SEGS.update(load_segments(path))
    _CT[:] = [load_ct(path)]


def _air(seg, side, edge, centre, gap, w):
    """Share of the hidden gap that is empty space, judged against the whole neighbourhood."""
    h = max(gap, 1)
    a = seg.window(edge + 1, centre - w // 2, h, w) if side == "below" else seg.window(centre - w // 2, edge + 1, w, h)
    if a is None:
        return None
    mid = a.shape[0] // 2
    return a[mid - 4 : mid + 4].astype(np.float32).mean(0)


def _tear(job):
    place, small = job
    return _judge(place["source"], place["side"], place["edge"], place["centre"], place["gap_mm"], None, small)


def _trial(job):
    seed, gap_mm, tries, air_level, small = job
    rng, p = np.random.default_rng(seed), Params()
    names = sorted(_SEGS)
    side = ("below", "right")[seed % 2]
    best = None
    for _ in range(tries):
        s = _SEGS[names[rng.integers(len(names))]]
        px = s.px_mm
        h, w, gap = (int(round(v / px)) for v in (p.strip, p.width, gap_mm))
        length, width = (s.shape[1], s.shape[2]) if side == "below" else (s.shape[2], s.shape[1])
        if length < 2 * h + gap + 20 or width < w + 20:
            continue
        edge = int(rng.integers(h + 5, length - h - gap - 5))
        centre = int(rng.integers(w // 2 + 5, width - w // 2 - 5))
        img = _air(s, side, edge, centre, gap, w)
        if img is None or (img == 0).mean() > 0.5:
            continue
        air = float((img < air_level).mean())
        if best is None or air > best[0]:
            best = (air, s.name, edge, centre)
    if best is None:
        return None
    air, name, edge, centre = best
    return _judge(name, side, edge, centre, gap_mm, air, small)


def _judge(name, side, edge, centre, gap_mm, air, small):
    """Match across one gap whose far side is known, and compare the answer with it."""
    p, src = Params(), _SEGS[name]
    view = View(src, side)
    pixel = (edge, centre) if side in ("below", "above") else (centre, edge)
    ref = src.node(*pixel)
    if ref is None:
        return None
    try:
        r = (match if small else match_largest)(src, edge, centre, side, gap_mm, list(_SEGS.values()), p, ct=_CT[0], ref=ref)
    except ValueError:
        return None
    if name not in r["order"] or len(r["order"]) < 4:
        # the true wrap could not be measured there. A "match" is then a false alarm, unless it names a trace on that wrap.
        out = dict(source=name, side=side, edge=edge, centre=centre, gap_mm=gap_mm, unlisted=True, sure=r["verdict"] == "match")
        if out["sure"]:
            out["winner"] = r["order"][0]
        return out
    out = dict(source=name, side=side, edge=edge, centre=centre, gap_mm=gap_mm, n=len(r["order"]))
    if air is not None:
        out["air"] = round(air, 3)
    if "strip_mm" in r:
        out["strip_mm"] = r["strip_mm"]
        out["own_strength"] = r["own_strength"]
    # where the hidden sheet really is beyond the gap. Traces that coincide there are equally right.
    u = edge + int(round(gap_mm / src.px_mm))
    half = int(p.width / src.px_mm / 2)
    truth = [q for v in range(centre - half, centre + half, 10) if (q := view.node(u, v)) is not None]
    if not truth:
        return None
    names = [c["name"] for c in r["candidates"]]
    own = np.array(pixel) / src.per_node
    turns = {t.name: t for s in _SEGS.values() for t in s.turns(ref, ref, 30000 / s.voxel_um, own if s is src else None, None)}
    right = np.array([n == name or np.median(turns[n].distance(np.array(truth))) * src.voxel_um <= SAME_UM for n in names])
    mean, sd = r["chance"]
    strength = np.array([c.get("strength", (c["score"] - mean) / (sd + 1e-9)) for c in r["candidates"]])

    def fibre_only(keep):
        z = np.sort(strength[keep])[::-1]
        return bool(len(z) > 1 and z[0] >= p.min_strength and z[0] - z[1] >= p.min_margin)

    every = np.ones(len(names), bool)
    out.update(names=names, right=right.tolist(), strength=strength.round(3).tolist(), fibre_right=bool(right[strength.argmax()]),
               fibre_sure=fibre_only(every), fibre_false_alarm=fibre_only(~right))
    if r.get("extension") == "followed":
        apart = np.array([c["from_extension_um"] for c in r["candidates"]])
        out.update(from_extension_um=apart.tolist(), extension_right=bool(right[apart.argmin()]), both_right=bool(right[0]),
                   both_sure=r["verdict"] == "match",
                   both_false_alarm=bool(combine(strength[~right], apart[~right], WEIGHTS_TWO if p.second else WEIGHTS)[:-1].max(initial=0) >= MIN_CONFIDENCE))
    return out


def _hidden_gaps(args):
    levels = []
    for s in _SEGS.values():
        a = s.window(s.shape[1] // 2 - 256, s.shape[2] // 2 - 256, 512, 512)
        mid = a.shape[0] // 2
        a = a[mid - 4 : mid + 4].astype(np.float32).mean(0)
        levels.append(np.median(a[a > 0]))
    air_level = 0.6 * float(np.median(levels))
    return [(args.seed + k, g, args.tries, air_level, args.small) for g in args.gap for k in range(args.trials)]


def benchmark(args):
    _SEGS.clear()
    _SEGS.update(load_segments(args.segments))  # the workers have them too, or load them in _init
    if args.places:
        places = json.loads(Path(args.places).read_text())
        run, jobs = _tear, [(t, args.small) for t in sorted(places, key=lambda t: (t["source"], t["centre"], t["edge"]))]
        args.gap = sorted({t["gap_mm"] for t in places})
    else:
        run, jobs = _trial, _hidden_gaps(args)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.segments,)) as pool:
        rows = [r for r in pool.map(run, jobs) if r]
    unlisted = [r for r in rows if "unlisted" in r]
    rows = [r for r in rows if "unlisted" not in r]
    table = []
    for g in args.gap:
        q = [r for r in rows if r["gap_mm"] == g]
        if not q:
            continue
        followed = [r for r in q if "both_right" in r]
        t = dict(gap_mm=g, trials=len(q), chance=round(float(np.mean([np.mean(r["right"]) for r in q])), 3))
        for way, part in (("fibre", q), ("extension", followed), ("both", followed)):
            if part:
                t[f"{way}_right"] = f"{sum(r[f'{way}_right'] for r in part)}/{len(part)}"
            if part and way != "extension":
                sure = [r for r in part if r[f"{way}_sure"]]
                t[f"{way}_right_when_match"] = f"{sum(r[f'{way}_right'] for r in sure)}/{len(sure)}"
                t[f"{way}_false_alarms"] = f"{sum(r[f'{way}_false_alarm'] for r in part)}/{len(part)}"
        if not args.places:
            t["median_air"] = round(float(np.median([r["air"] for r in q])), 3)
        t["true_wrap_not_measurable"] = sum(r["gap_mm"] == g for r in unlisted)
        t["match_in_those"] = sum(r["sure"] for r in unlisted if r["gap_mm"] == g)
        table.append(t)
    for t in table:
        print(json.dumps(t))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": table, "trials": rows, "unlisted": unlisted}, indent=1))


def pixel_of(seg, side, row, col):
    """Edge and centre in pixels, from a row and column of the mesh."""
    if not (0 <= row < seg.valid.shape[0] and 0 <= col < seg.valid.shape[1]):
        sys.exit(f"fiberjoin: {seg.name} has {seg.valid.shape[0]} rows and {seg.valid.shape[1]} columns; --node {row} {col} is outside")
    if not seg.valid[row, col]:
        sys.exit(f"fiberjoin: the mesh of {seg.name} has a hole at --node {row} {col}. Give the last row or column that still has papyrus")
    r, c = (int((k + 0.5) * seg.per_node) for k in (row, col))
    return (r, c) if side in ("below", "above") else (c, r)


def in_words(r, source):
    """What the answer means, in one or two sentences."""
    if not r["order"]:
        return "No listed segment could be compared here. See 'skipped' for the reason of each."
    first = r["order"][0]
    if r.get("confidence") is None:
        why = f" ({r['extension']})" if r.get("extension") else ""
        return f"Unsure: the scan could not be followed over the gap{why}, so only the fibres were compared. Nothing is linked."
    if r["verdict"] == "match":
        name = "the source's own far side" if first == source else first
        also = f" {', '.join(r['same_place'])} lies in the same place." if r["same_place"] else ""
        return f"Match: the sheet goes on in {name} (confidence {r['confidence']:.2f}).{also} Look at it in the scan before you rely on it."
    none = r["none_of_these"]
    if none > 0.5:
        return f"Unsure: probably none of the listed segments goes on here ({none:.2f}). The true sheet may be missing from the list. Nothing is linked."
    return f"Unsure: {first} comes first, with confidence {r['confidence']:.2f}, and 'match' needs 0.80. Take it as a hint only. Nothing is linked."


def run_match(args):
    if (args.node is None) == (args.edge is None or args.centre is None):
        sys.exit("fiberjoin: say where the gap is, with --node ROW COL (of the mesh) or with --edge and --centre (in pixels)")
    if args.reader:
        try:
            reader.ready()
        except reader.NoReader as e:
            sys.exit(f"fiberjoin: {e}")
    can_write(args.points)
    segs = load_segments(args.segments)
    if args.source not in segs:
        sys.exit(f"fiberjoin: {args.source} is not in {args.segments}. It lists: {', '.join(segs)}")
    if args.node:
        args.edge, args.centre = pixel_of(segs[args.source], args.side, *args.node)
        print(f"fiberjoin: --node {args.node[0]} {args.node[1]} is --edge {args.edge} --centre {args.centre}", file=sys.stderr)
    rest = list(segs.values())  # the source's other turns compete too, if it has any
    try:
        find = match if args.small else match_largest
        r = find(segs[args.source], args.edge, args.centre, args.side, args.gap[0], rest, Params(second=args.second_reading),
                 ct=load_ct(args.segments), exclude=None if args.include_source else lambda n: n == args.source)
    except ValueError as e:
        seg = segs[args.source]
        hint = f". The narrowest strip is 24 mm wide and 3 mm deep. Pixels run to {seg.shape[1]} rows and {seg.shape[2]} columns, {seg.per_node:.0f} to a mesh step" if "source" in str(e) else ""
        sys.exit(f"fiberjoin: {e}{hint}")
    second = None
    if args.reader:
        try:
            second = reader.rank(segs[args.source], args.edge, args.centre, args.side, args.gap[0], rest, r, load_ct(args.segments),
                                 reader.networks_for(json.loads(Path(args.segments).read_text()), args.reader_network), args.reader_strips)
            r["reader"] = second
        except ValueError as e:
            second = str(e)
            r["reader"] = dict(reader.CREDIT, decides=False, ranking=None, why=second)
    print(json.dumps({k: v for k, v in r.items() if k != "links"}, indent=1))
    print("fiberjoin:", in_words(r, args.source), file=sys.stderr)
    if second:
        print(second if isinstance(second, str) else reader.in_words(second), file=sys.stderr)
    if r.get("fibres") == "weak":
        print("weak fibres: this sheet barely recognises itself across such a gap, so the answer rests mostly on following the scan", file=sys.stderr)
    if args.points:
        folders = {}
        if r["verdict"] == "match":
            cfg = json.loads(Path(args.segments).read_text())
            pair = (args.source, r["order"][0])
            meshes = {s["name"]: s["mesh"] for s in cfg["segments"]}
            meshes.update({n: meshes[n.split("@")[0]] for n in pair if n not in meshes and n.split("@")[0] in meshes})  # "w1@2" is a turn of w1
            folders = names_in_villa({n: m for n, m in meshes.items() if n in pair or "://" not in m}, cfg.get("cache") and os.path.expanduser(cfg["cache"]))
            if lost := not_tied([pair], folders):
                print("fiberjoin: " + lost, file=sys.stderr)
        Path(args.points).write_text(json.dumps(point_collections([r], args.scale, folders)))
        if r["verdict"] != "match":
            print("not confident: the point file is empty", file=sys.stderr)


def run_pieces(args):
    cfg = json.loads(Path(args.segments).read_text())
    if not cfg.get("ct"):
        sys.exit("fiberjoin: the segment list must name the scan (ct)")
    can_write(args.points, args.likely, args.report)
    left_out = []
    segs = list(load_segments(args.segments, left_out=left_out).values())
    cache = cfg.get("cache") and os.path.expanduser(cfg["cache"])
    try:
        report, links = rejoin(args.trace, args.pieces, segs, cfg["voxel_um"], cfg.get("level", 1), cfg["ct"],
                               cfg.get("ct_scale", 1.0), cache, args.work, args.workers, args.volume, cfg.get("follow_um"), cfg.get("patches", False))
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"fiberjoin: {e}")
    if left_out:
        report["left_out"] = left_out  # listed neighbours with too little surface to compare
    for r in report["pairs"]:
        if r["decision"] in links:
            print(r["decision"], *r["pieces"], f"({r['tests_that_match']} tests)")
        elif r["decision"] == "unstable":
            print("unstable", *r["pieces"], f"({r['before_moving']} at first, held in {r['held_when_moved']} repeats)")
        elif r["decision"] == "not testable":
            errors = [t["error"] for t in r["tests"] if "error" in t]
            print("not testable", *r["pieces"], f"({max(set(errors), key=errors.count) if errors else 'no strip fits'})")
    if report.get("hole_at_cut"):
        print(f"fiberjoin: no mesh between the pieces in {len(report['hole_at_cut'])} of {len(report['pairs'])} pairs. A link there also needs two "
              f"fibre tests that agree. Over holes wider than {HOLE_WIDE_MM:g} mm the answer is always unsure", file=sys.stderr)
    bare = [r for r in report["pairs"] if r.get("gap_without_papyrus") is not None and r["gap_without_papyrus"] >= HOLLOW_SHARE]
    if bare:
        print(f"fiberjoin: no papyrus to follow in the gap of {len(bare)} of {len(report['pairs'])} pairs: {', '.join(' '.join(r['pieces']) for r in bare[:5])}"
              f"{' ...' if len(bare) > 5 else ''}. Different sheets are linked more often there: look at each such link in the scan"
              + (f". Where the mesh is missing too, at least {HOLLOW_TESTS} fibre tests must agree" if any(r.get("mesh_missing") for r in bare) else ""), file=sys.stderr)
    if not report["pairs"]:
        print("fiberjoin: no two pieces face each other within 1.55 mm along at least 2 mm", file=sys.stderr)
    count = {}
    for r in report["pairs"]:
        count[r["decision"]] = count.get(r["decision"], 0) + 1
    print(json.dumps({"pairs": count, "groups": report["groups"]}, indent=1))
    folders = names_in_villa({**{n: f.resolve() for n, f in find_pieces(args.pieces).items()}, None: args.trace}) if any(links.values()) else {}
    if lost := not_tied([(a, b) for found in links.values() for a, b, _ in found], folders):
        print("fiberjoin: " + lost, file=sys.stderr)
    Path(args.points).write_text(json.dumps(point_file(links["join"], args.scale, folders), indent=1))
    if args.likely:
        Path(args.likely).write_text(json.dumps(point_file(links["likely"], args.scale, folders), indent=1))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1))


def only_given(args):
    return bool(args.pair or args.pairs)


def run_patches(args):
    from .patches import join_patches

    middle = None
    if args.middle:
        middle = [[float(v) for v in line.replace(",", " ").split()] for line in Path(args.middle).read_text().splitlines() if line.strip()]
        middle.sort()
    cache = args.cache and os.path.expanduser(args.cache)
    only = [tuple(q) for q in args.pair or []]
    if args.pairs:
        only += [tuple(line.replace(",", " ").split()[:2]) for line in Path(args.pairs).read_text().splitlines() if line.strip()]
    try:
        report = join_patches(args.folder, args.ct, args.voxel_um, args.out, args.level, args.ct_scale, cache, middle, args.workers,
                              only, args.most, not args.no_pictures, args.keep, args.list, args.heights)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"fiberjoin: {e}")
    count = {}
    for r in report["pairs"]:
        if r["decision"] or only_given(args):
            count[r["answer"]] = count.get(r["answer"], 0) + 1
    print(json.dumps({"answers": count, "written to": args.out}))


def run_surface(args):
    from . import surface

    try:
        answers = [q for f in args.answers or [] for q in surface.read_answers(f)] + [(a, b, "given", None) for a, b in args.pair or []]
        if not answers and not args.touching:
            sys.exit("fiberjoin: say what belongs together: --answers with a report of `patches` or `pieces`, --pair A B, or --touching")
        if args.trace:
            if args.touching or args.step:
                sys.exit("fiberjoin: --touching and --step are for separate patches, not for the pieces of a --trace")
            rows, joins = surface.surface_of_trace(args.trace, args.folder, answers, args.voxel_um, args.out, args.likely)
        else:
            rows, joins = surface.surface_of_patches(args.folder, answers, args.voxel_um, args.out, args.touching, args.likely, args.step, args.least_cm2, args.workers)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"fiberjoin: {e}")
    for r in rows[:10]:
        print(f"{r['name']}: {r['area_cm2']:.2f} cm2 from {len(r['patches'])} patches, {sum(r['filled_cm2'].values()):.2f} cm2 of it filled")
    refused = sum(j.state == "refused" for j in joins)
    if refused:
        print(f"{refused} of {len(joins)} joins were refused; {Path(args.out) / 'joins.csv'} says why", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fiberjoin", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("match", help="rank the segments that may continue one segment across a gap")
    m.add_argument("segments", help="JSON list of segments (see USE.md)")
    m.add_argument("--source", required=True)
    m.add_argument("--side", choices=SIDES, required=True, help="where the gap lies, seen from the source")
    m.add_argument("--node", type=int, nargs=2, metavar=("ROW", "COL"), help="the place as a row and column of the source mesh, instead of --edge and --centre: the last good node before the gap")
    m.add_argument("--edge", type=int, help="last good row (above/below) or column (left/right), in pixels")
    m.add_argument("--centre", type=int, help="position along the edge, in pixels")
    m.add_argument("--gap", type=float, nargs=1, required=True, metavar="MM")
    m.add_argument("--points", help="write confident links here, as a VC3D point collection")
    m.add_argument("--scale", type=float, default=1.0, help="multiply the point coordinates")
    m.add_argument("--include-source", action="store_true", help="let the source segment itself be a candidate")
    m.add_argument("--small", action="store_true", help="always use a 24 x 3 mm strip, as version 0.2.0 did")
    m.add_argument("--second-reading", action="store_true", help="experimental: also read the fibres at three thicknesses")
    m.add_argument("--reader", choices=("plymatch",), help="also rank the candidates with plymatch by Carl Lange (MIT, https://github.com/CarlQLange/vesuvius-plymatch), "
                   "two small networks that read the fibres. A ranking only: it never says match and links nothing. Needs PyTorch")
    m.add_argument("--reader-network", choices=(*reader.NETWORKS, "both"), help="which of its networks to ask. By default not the one that was trained on the scroll you list")
    m.add_argument("--reader-strips", choices=("volume", "scan"), help="where it reads the fibres: published surface volumes, or strips drawn from the scan. "
                   "By default volumes where every sheet has one a level finer, else the scan")
    m.set_defaults(run=run_match)
    c = sub.add_parser("pieces", help="find which pieces of a cut trace belong together")
    c.add_argument("segments", help="JSON list of the neighbouring wraps, with the scan (see USE.md)")
    c.add_argument("--trace", required=True, help="the trace before it was cut (tifxyz)")
    c.add_argument("--pieces", required=True, help="folder that holds the pieces (tifxyz)")
    c.add_argument("--points", required=True, help="write the joins here, as a VC3D point collection")
    c.add_argument("--likely", help="write the less certain joins here, apart from the others")
    c.add_argument("--report", help="write every test here")
    c.add_argument("--volume", help="surface volume of the trace, if it has one")
    c.add_argument("--work", default="trace-surface.zarr", help="where to build the surface volume otherwise")
    c.add_argument("--scale", type=float, default=1.0, help="multiply the point coordinates")
    c.add_argument("--workers", type=int, default=3)
    c.set_defaults(run=run_pieces)
    s = sub.add_parser("patches", help="experimental: find the patches in a folder that face each other across a gap, and say which are one sheet")
    s.add_argument("folder", help="folder of separate patches (tifxyz), as VC3D writes them; the more neighbours, the better")
    s.add_argument("--ct", required=True, help="the scan the patches lie in, at level 0 (zarr v2, uint8; path or http address)")
    s.add_argument("--voxel-um", type=float, required=True, help="size of one step in the coordinates of the patches, in um")
    s.add_argument("--out", required=True, help="folder for the answers and pictures")
    s.add_argument("--list", action="store_true", help="only list the facing pairs, without reading the scan")
    s.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"), help="test only this pair; can be given more than once")
    s.add_argument("--pairs", help="text file with two names per line: test only these pairs, one answer for each")
    s.add_argument("--heights", type=float, nargs=2, metavar=("FROM", "TO"), help="only gaps between these heights (z of the patches)")
    s.add_argument("--most", type=int, help="test only this many pairs, longest contact first")
    s.add_argument("--middle", help="text file with the middle of the scroll, a line 'z x y' per height; else judged from the patches")
    s.add_argument("--ct-scale", type=float, default=1.0, help="multiply patch coordinates by this to get voxels of the scan")
    s.add_argument("--level", type=int, default=1, help="the strips are read at 2**level steps of the patch coordinates")
    s.add_argument("--cache", help="folder that keeps the parts of the scan that were read")
    s.add_argument("--no-pictures", action="store_true")
    s.add_argument("--keep", action="store_true", help="keep the working files of every pair")
    s.add_argument("--workers", type=int, default=4)
    s.set_defaults(run=run_patches)
    u = sub.add_parser("surface", help="make one surface (tifxyz) of the patches that were found to belong together, and mark what was filled")
    u.add_argument("folder", help="folder of patches (tifxyz), or with --trace the folder that holds the pieces")
    u.add_argument("--voxel-um", type=float, required=True, help="size of one step in the coordinates of the patches, in um")
    u.add_argument("--out", required=True, help="empty folder for the surfaces")
    u.add_argument("--answers", action="append", metavar="FILE", help="pairs.csv or report.json of `patches`, the --report of `pieces`, or a CSV with columns a,b. Can be given more than once")
    u.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"), help="these two belong together, by your own judgement")
    u.add_argument("--touching", action="store_true", help="also join patches whose edges touch, where no answer says otherwise. No fibres are asked")
    u.add_argument("--likely", action="store_true", help="also use the answers `likely`")
    u.add_argument("--trace", help="the trace the pieces were cut from (tifxyz): its own mesh comes back at the cuts that were joined")
    u.add_argument("--step", type=float, help="step of the new grid in voxels; by default that of the largest patch")
    u.add_argument("--least-cm2", type=float, default=0.0, help="don't write smaller surfaces")
    u.add_argument("--workers", type=int, default=4)
    u.set_defaults(run=run_surface)
    b = sub.add_parser("benchmark", help="hide gaps inside known segments and count the right answers")
    b.add_argument("segments")
    b.add_argument("--gap", type=float, nargs="+", default=[2.0, 5.0], metavar="MM")
    b.add_argument("--trials", type=int, default=60)
    b.add_argument("--tries", type=int, default=1, help="places looked at per trial; the one with most air is used")
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--places", help="JSON list of gaps to test instead of hidden gaps")
    b.add_argument("--small", action="store_true", help="always use a 24 x 3 mm strip, as version 0.2.0 did")
    b.add_argument("--out")
    b.set_defaults(run=benchmark)
    args = ap.parse_args(argv)
    try:
        args.run(args)
    except json.JSONDecodeError as e:
        sys.exit(f"fiberjoin: a list is not valid JSON: {e}")
    except (FileNotFoundError, FileExistsError, NotADirectoryError, PermissionError) as e:
        sys.exit(f"fiberjoin: {e}")


if __name__ == "__main__":
    main()
