from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .core import MIN_CONFIDENCE, SAME_UM, Params, combine
from .extend import CT
from .match import match, point_collections
from .segment import SIDES, Segment, View


def load_ct(path):
    cfg = json.loads(Path(path).read_text())
    return CT(cfg["ct"], cfg.get("ct_scale", 1.0)) if cfg.get("ct") else None


def load_segments(path, only=None):
    cfg = json.loads(Path(path).read_text())
    cache = cfg.get("cache") and os.path.expanduser(cfg["cache"])
    return {
        s["name"]: Segment(s["name"], s["mesh"], s["volume"], cfg["voxel_um"], cfg.get("level", 1), cache, cfg.get("layer_step", 1))
        for s in cfg["segments"]
        if only is None or s["name"] in only
    }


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


def _trial(job):
    seed, gap_mm, tries, air_level = job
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
    src = _SEGS[name]
    try:
        r = match(src, edge, centre, side, gap_mm, list(_SEGS.values()), p, ct=_CT[0])
    except ValueError:
        return None
    if name not in r["order"] or len(r["order"]) < 4:
        return None
    out = dict(source=name, side=side, edge=edge, centre=centre, gap_mm=gap_mm, air=round(air, 3), n=len(r["order"]))
    # where the hidden sheet really is beyond the gap. Traces that coincide there are equally right.
    view, u = View(src, side), edge + int(round(gap_mm / src.px_mm))
    half = int(p.width / src.px_mm / 2)
    truth = [q for v in range(centre - half, centre + half, 10) if (q := view.node(u, v)) is not None]
    if not truth:
        return None
    names = [c["name"] for c in r["candidates"]]
    right = np.array([n == name or np.median(_SEGS[n].distance(np.array(truth))) * src.voxel_um <= SAME_UM for n in names])
    mean, sd = r["chance"]
    strength = np.array([(c["score"] - mean) / (sd + 1e-9) for c in r["candidates"]])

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
                   both_false_alarm=bool(combine(strength[~right], apart[~right])[:-1].max(initial=0) >= MIN_CONFIDENCE))
    return out


def benchmark(args):
    _SEGS.clear()
    _SEGS.update(load_segments(args.segments))  # forked workers share it
    segs = _SEGS
    levels = []
    for s in segs.values():
        a = s.window(s.shape[1] // 2 - 256, s.shape[2] // 2 - 256, 512, 512)
        mid = a.shape[0] // 2
        a = a[mid - 4 : mid + 4].astype(np.float32).mean(0)
        levels.append(np.median(a[a > 0]))
    air_level = 0.6 * float(np.median(levels))
    jobs = [(args.seed + k, g, args.tries, air_level) for g in args.gap for k in range(args.trials)]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.segments,)) as pool:
        rows = [r for r in pool.map(_trial, jobs) if r]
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
        t["median_air"] = round(float(np.median([r["air"] for r in q])), 3)
        table.append(t)
    for t in table:
        print(json.dumps(t))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": table, "trials": rows}, indent=1))


def run_match(args):
    segs = load_segments(args.segments)
    if args.source not in segs:
        sys.exit(f"{args.source} is not in {args.segments}")
    rest = [s for n, s in segs.items() if args.include_source or n != args.source]
    try:
        r = match(segs[args.source], args.edge, args.centre, args.side, args.gap[0], rest, ct=load_ct(args.segments))
    except ValueError as e:
        sys.exit(f"fiberjoin: {e}")
    print(json.dumps({k: v for k, v in r.items() if k != "links"}, indent=1))
    if args.points:
        Path(args.points).write_text(json.dumps(point_collections([r], args.scale)))
        if r["verdict"] != "match":
            print("not confident: the point file is empty", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fiberjoin", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("match", help="rank the segments that may continue one segment across a gap")
    m.add_argument("segments", help="JSON list of segments (see README)")
    m.add_argument("--source", required=True)
    m.add_argument("--side", choices=SIDES, required=True, help="where the gap lies, seen from the source")
    m.add_argument("--edge", type=int, required=True, help="last good row (above/below) or column (left/right), in pixels")
    m.add_argument("--centre", type=int, required=True, help="position along the edge, in pixels")
    m.add_argument("--gap", type=float, nargs=1, required=True, metavar="MM")
    m.add_argument("--points", help="write confident links here, as a VC3D point collection")
    m.add_argument("--scale", type=float, default=1.0, help="multiply the point coordinates")
    m.add_argument("--include-source", action="store_true", help="let the source segment itself be a candidate")
    m.set_defaults(run=run_match)
    b = sub.add_parser("benchmark", help="hide gaps inside known segments and count the right answers")
    b.add_argument("segments")
    b.add_argument("--gap", type=float, nargs="+", default=[2.0, 5.0], metavar="MM")
    b.add_argument("--trials", type=int, default=60)
    b.add_argument("--tries", type=int, default=1, help="places looked at per trial; the one with most air is used")
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out")
    b.set_defaults(run=benchmark)
    args = ap.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
