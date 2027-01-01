"""Turn joins into surfaces: the patches that belong together as one tifxyz, with a map of what was traced and what was filled.

fold-join (Wezylnia, https://github.com/Wezylnia/fold-join) also makes one sheet of many pieces, from winding numbers and
shape. Here a gap is closed only for a reason that is written down next to it: the fibres and the scan agree over it, the
edges touch, or somebody said so. Two patches that were called different sheets never end up in one surface.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import binary_closing, binary_dilation, distance_transform_edt, label, uniform_filter
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .patches import FLAT_UM, LEAN, load_patch
from .pieces import MAX_GAP_MM, find_pieces, label_nodes, node_spacing, read_mesh

TRACED = 1
REASONS = {"touch": 2, "fibres": 3, "likely": 4, "given": 5}  # values of how.tif; 0 is no surface, 1 is traced
ORDER = ("given", "fibres", "touch", "likely")  # joins are used in this order, the longest contact first
STOPS = ("other sheet", "conflict")
TOUCH_MM = 0.2  # rims nearer than this touch. It must hold for half of the rim along which the two face each other, not for one spot
TOUCH_FILL_MM = 0.4  # and no wider opening than this is filled for no better reason than touching
STEP_UM = 30.0  # touching rims must also go on at the same depth: half of them nearer than this to the plane of the other
LEAST_CONTACT_MM = 1.0  # a shorter contact doesn't say how two patches lie to each other
ARM_MM = 1.5  # how much the direction of the papyrus at a rim weighs beside its place
OFF_MM = 0.25  # after a smooth correction the two sides of a join must meet this well in the flat picture
BENT_MM = 2.0  # and it may not move them by more than this
BEND_MM = 1.5  # length over which that correction may change
LAID_UM = 60.0  # where two patches cover the same place in the picture they must be this near in the scan
TWICE_MM = 2.0  # one place in the scan may not come twice in the picture, further apart than this
WRONG_SHARE = 0.05  # share of such places that is let pass
UNEVEN = 0.4  # a filled step may differ this much from a traced one
MOST = 160  # rim nodes used per join
ALONG_MM = 1.5  # an opening is filled this far along the rim from where the two were seen to meet


def slopes(p):
    """How a step in the grid moves in the scan, at every node: (n, 3, 2), from the nodes within four steps. nan where unclear."""
    if not hasattr(p, "_slopes"):
        ok = p.ok.astype(float)
        mean = lambda a: uniform_filter(np.where(p.ok, a, 0.0), 9, mode="constant")
        n = uniform_filter(ok, 9, mode="constant") + 1e-12
        u, v = (g * s for g, s in zip(np.indices(ok.shape).astype(float), p.step))
        x = p.xyz.astype(float) - p.points.mean(0)
        mu, mv, mx = mean(u) / n, mean(v) / n, np.stack([mean(x[..., i]) for i in range(3)], -1) / n[..., None]
        uu, vv, uv = mean(u * u) / n - mu**2, mean(v * v) / n - mv**2, mean(u * v) / n - mu * mv
        xu, xv = (np.stack([mean(x[..., i] * q) for i in range(3)], -1) / n[..., None] - mx * mq[..., None] for q, mq in ((u, mu), (v, mv)))
        det = uu * vv - uv**2
        bad = (det < 0.05 * min(p.step) ** 2 * np.maximum(uu, vv)) | (n < 5.5 / 81)
        det = np.where(bad, np.nan, det)[..., None]
        p._slopes = np.stack([(vv[..., None] * xu - uv[..., None] * xv) / det, (uu[..., None] * xv - uv[..., None] * xu) / det], -1)[p.ok]
    return p._slopes


@dataclass
class Contact:
    """Where two patches meet: nodes of each, and how far b's node lies from a's node in the flat picture of each."""
    ka: np.ndarray
    kb: np.ndarray
    gap_mm: float
    length_mm: float
    high_um: float = 0.0  # how far b's nodes lie off the plane of a


def meeting(a, b, voxel_um, reach_mm=MAX_GAP_MM):
    """All places where the rim of one patch leads on to the other or lies on it. None if there are too few."""
    mm = 1000 / voxel_um
    reach = reach_mm * mm + max(a.step + b.step)
    if (a.low - reach > b.high).any() or (b.low - reach > a.high).any():
        return None
    ka, kb, dist = [], [], []
    for one, two, flip in ((a, b, False), (b, a, True)):
        d, j = two.tree.query(one.points[one.rim], distance_upper_bound=reach)
        near = np.flatnonzero(np.isfinite(d))
        if not len(near):
            continue
        k, m, d = one.rim[near], j[near], d[near]
        w = two.points[m] - one.points[k]
        good = np.ones(len(k), bool)
        for p, node in ((one, k), (two, m)):  # beside each other in the plane of both, not above each other
            high = np.abs((w * p.normals[node]).sum(1))
            flat = np.sqrt(np.maximum(d**2 - high**2, 0))
            good &= high <= LEAN * flat + FLAT_UM / voxel_um
        out = one.tree.query(two.points[m])[0] > 0.7 * d  # the way leads out of the patch, not over it
        good &= out & np.isfinite(slopes(one)[k]).all((1, 2)) & np.isfinite(slopes(two)[m]).all((1, 2))
        k, m, d = k[good], m[good], d[good]
        ka.append(m if flip else k), kb.append(k if flip else m), dist.append(d)
    if not ka or sum(map(len, ka)) < 6:
        return None
    ka, kb, dist = map(np.concatenate, (ka, kb, dist))
    # a long rim can pass another one at a second place, further off: keep what is near for its surroundings
    p = a.points[ka]
    close = cKDTree(p).query_ball_point(p, 1.0 * mm)
    low = np.array([dist[q].min() for q in close])
    keep = dist <= low + 0.5 * mm
    ka, kb, dist, p = ka[keep], kb[keep], dist[keep], p[keep]
    cells = np.unique((p / (0.25 * mm)).astype(int), axis=0)
    length = 0.25 * len(cells) / 1.4  # rough: a slanting line passes about 1.4 cells per cell of its length
    pick = np.unique(np.linspace(0, len(ka) - 1, MOST).astype(int)) if len(ka) > MOST else np.arange(len(ka))
    order = np.lexsort(p.T)[pick]
    high = np.nanmedian(np.abs(((b.points[kb] - p) * a.normals[ka]).sum(1))) * voxel_um
    return Contact(ka[order], kb[order], float(np.median(dist)) / mm, float(length), float(high))


def targets(a, b, c):
    """Where b's nodes belong in the picture of a, and a's in that of b: positions, and turns (2, 2) at each."""
    f, g = slopes(a)[c.ka], slopes(b)[c.kb]
    w = b.points[c.kb] - a.points[c.ka]
    fi, gi = np.linalg.pinv(f), np.linalg.pinv(g)
    turn = fi @ g  # a step in b as a step in a
    ahead = np.einsum("nij,nj->ni", fi, w)  # the bend of the sheet over the gap is shared between the two planes
    behind = np.einsum("nij,njk,nk->ni", turn, gi, w)
    return a.uv[c.ka] + (ahead + behind) / 2, turn


def fit(source, target, weight=None):
    """Turn (it may mirror) and shift that bring source to target best."""
    weight = np.ones(len(source)) if weight is None else weight
    ms, mt = (np.average(q, 0, weight) for q in (source, target))
    u, _, v = np.linalg.svd(((target - mt) * weight[:, None]).T @ (source - ms))
    return u @ v, mt - u @ v @ ms


def lay(source, target, turn, arm):
    """fit() on places and directions together. Returns (turn, shift, distance left at each place)."""
    if (np.sign(np.linalg.det(turn)) == np.sign(np.median(np.linalg.det(turn)))).mean() < 0.8:
        raise ValueError("the two sides do not lie flat to each other")
    e = arm * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    s = np.concatenate([source] + [source + q for q in e])
    t = np.concatenate([target] + [target + turn @ q for q in e])
    weight = np.ones(len(s))
    for _ in range(6):
        r, shift = fit(s, t, weight)
        off = np.linalg.norm(t - s @ r.T - shift, axis=1)
        weight = 1 / np.sqrt(1 + (off / (np.median(off) + 1e-6)) ** 2)
    return r, shift, target - source @ r.T - shift


def smooth(at, moves, where, length):
    """The moves known at some places, spread smoothly, and fading out away from them."""
    if not len(at):
        return np.zeros_like(where)
    tree = cKDTree(at)
    d, k = tree.query(where, k=min(24, len(at)))
    d, k = (q.reshape(len(where), -1) for q in (d, k))
    w = np.exp(-((d / length) ** 2) * 4) + 1e-9
    out = (moves[k] * w[..., None]).sum(1) / w.sum(1)[:, None]
    return out * np.exp(-((d[:, :1] / (3 * length)) ** 2))


@dataclass
class Join:
    a: str
    b: str
    reason: str
    contact: Contact = None
    state: str = ""
    why: str = ""
    filled: int = 0


@dataclass
class Sheet:
    names: list
    pose: dict  # name -> (turn, shift), from the grid of the patch to the picture
    joins: list = field(default_factory=list)


class Builder:
    def __init__(self, patches, voxel_um, joins, stops=(), say=print):
        self.patches, self.um, self.mm, self.say = patches, voxel_um, 1000 / voxel_um, say
        self.stops = {frozenset(q) for q in stops}
        self.joins, self.sheet = joins, {n: Sheet([n], {n: (np.eye(2), np.zeros(2))}) for n in patches}
        self._thin = {}

    def thin(self, n):
        """Every few nodes of a patch, about .3 mm apart: (points in the scan, places in its grid, normals)."""
        if n not in self._thin:
            p = self.patches[n]
            each = [max(1, int(0.3 * self.mm / s)) for s in p.step]
            k = np.flatnonzero((p.nodes % each == 0).all(1))
            k = k if len(k) >= 8 else np.arange(len(p.nodes))
            self._thin[n] = p.points[k], p.uv[k], p.normals[k]
        return self._thin[n]

    def laid(self, sheet):
        q = [(p, u @ sheet.pose[n][0].T + sheet.pose[n][1], n_) for n in sheet.names for p, u, n_ in [self.thin(n)]]
        return tuple(np.concatenate(v) for v in zip(*q))

    def merge(self, join, between):
        """Lay the smaller sheet beside the larger one, by all joins between them. Raises ValueError with the reason if it can't be."""
        one, two = self.sheet[join.a], self.sheet[join.b]
        if len(one.names) < len(two.names):
            one, two = two, one
        hit = [q for q in self.stops if len(q) == 2 and len(q & set(one.names)) == 1 and len(q & set(two.names)) == 1]
        if hit:
            raise ValueError(f"would put {' and '.join(sorted(hit[0]))} in one surface, and these were called different sheets")
        inside = set(one.names)

        def places(js):
            s, t, turns = [], [], []
            for j in js:
                a, b, ka, kb = (j.a, j.b, j.contact.ka, j.contact.kb) if j.a in inside else (j.b, j.a, j.contact.kb, j.contact.ka)
                t0, turn = targets(self.patches[a], self.patches[b], Contact(ka, kb, 0, 0))
                (ra, sa), (rb, sb) = one.pose[a], two.pose[b]
                s.append(self.patches[b].uv[kb] @ rb.T + sb), t.append(t0 @ ra.T + sa), turns.append(ra @ turn @ rb.T)
            return map(np.concatenate, (s, t, turns))

        s, t, turns = places(between)
        r, shift, off = lay(s, t, turns, ARM_MM * self.mm)
        left = np.linalg.norm(off - smooth(s, off, s, BEND_MM * self.mm), axis=1)
        if np.percentile(left, 90) > OFF_MM * self.mm:
            raise ValueError(f"the edges do not fit in one flat picture: {np.percentile(left, 90) / self.mm:.2f} mm off")
        if np.percentile(np.linalg.norm(off, axis=1), 90) > BENT_MM * self.mm:
            raise ValueError(f"the patches would have to be bent by {np.percentile(np.linalg.norm(off, axis=1), 90) / self.mm:.1f} mm to meet")
        self.check(one, two, r, shift)
        for n in two.names:
            rn, sn = two.pose[n]
            one.pose[n] = r @ rn, r @ sn + shift
            self.sheet[n] = one
        one.names += two.names
        one.joins += two.joins + between

    def check(self, one, two, r, shift):
        """Nothing may cover the same place twice, neither in the picture nor in the scan."""
        (p, u, up), (q, v, _) = self.laid(one), self.laid(two)
        v = v @ r.T + shift
        near = 0.25 * self.mm
        d, k = cKDTree(u).query(v, distance_upper_bound=near)
        same = np.isfinite(d)
        if same.sum() >= 8:
            # how far across the sheet. Along it they may be off by what the smooth correction takes back later
            w = q[same] - p[k[same]]
            across = np.abs((w * up[k[same]]).sum(1))
            apart = np.where(np.isfinite(across), across, np.linalg.norm(w, axis=1))
            apart = np.where(np.linalg.norm(w, axis=1) > 6 * near, np.linalg.norm(w, axis=1), apart)
            far = (apart * self.um > LAID_UM).mean()
            if far > WRONG_SHARE and (apart * self.um > LAID_UM).sum() > 8:
                raise ValueError(f"the patches would lie over each other: {far:.0%} of the shared places are {np.median(apart) * self.um:.0f} um apart in the scan")
        d, k = cKDTree(p).query(q, distance_upper_bound=LAID_UM / 2 / self.um + near / 2)
        same = np.isfinite(d)
        if same.sum() >= 8:
            twice = np.linalg.norm(v[same] - u[k[same]], axis=1) > TWICE_MM * self.mm
            if twice.mean() > WRONG_SHARE and twice.sum() > 8:
                raise ValueError(f"the same papyrus would come twice in the picture, {np.median(np.linalg.norm(v[same] - u[k[same]], axis=1)[twice]) / self.mm:.0f} mm apart")

    def run(self):
        for j in self.joins:
            if j.a not in self.patches or j.b not in self.patches:
                j.state, j.why = "refused", f"{j.a if j.a not in self.patches else j.b} is not in the folder or cannot be used"
            elif frozenset((j.a, j.b)) in self.stops:
                j.state, j.why = "refused", "these two were called different sheets"
            else:
                j.contact = meeting(self.patches[j.a], self.patches[j.b], self.um)
                if j.contact is None:
                    j.state, j.why = "refused", f"no rims face each other within {MAX_GAP_MM} mm"
                elif j.contact.length_mm < LEAST_CONTACT_MM:
                    j.state, j.why = "refused", f"they meet over only {j.contact.length_mm:.1f} mm"
        todo = sorted((j for j in self.joins if not j.state), key=lambda j: (ORDER.index(j.reason), -j.contact.length_mm))
        beside = {}
        for j in todo:
            beside.setdefault(j.a, []).append(j), beside.setdefault(j.b, []).append(j)
        for j in todo:
            one, two = self.sheet[j.a], self.sheet[j.b]
            if j.state:
                continue
            if one is two:  # both sides are there already: the way round must close
                off = self.mismatch(one, j)
                j.state, j.why = ("used", "closes a ring") if off <= BENT_MM else ("refused", f"the way round does not close: {off:.1f} mm off")
                if j.state == "used":
                    one.joins.append(j)
                continue
            names = set((one if len(one.names) < len(two.names) else two).names)
            others = [i for n in names for i in beside[n] if not i.state and i is not j and {self.sheet[i.a] is one, self.sheet[i.b] is one} == {True, False}
                      and {self.sheet[i.a] is two, self.sheet[i.b] is two} == {True, False}]
            others = [i for i in others if ORDER.index(i.reason) <= ORDER.index(j.reason)]
            last = None
            for use in ([j, *others], [j]) if others else ([j],):
                try:
                    self.merge(j, use)
                except ValueError as e:
                    last = str(e)
                    continue
                for i in use:
                    i.state = "used"
                break
            else:
                j.state, j.why = "refused", last
        return list({id(s): s for s in self.sheet.values()}.values())

    def mismatch(self, sheet, j):
        a, b = self.patches[j.a], self.patches[j.b]
        t, _ = targets(a, b, j.contact)
        (ra, sa), (rb, sb) = sheet.pose[j.a], sheet.pose[j.b]
        return float(np.median(np.linalg.norm(t @ ra.T + sa - b.uv[j.contact.kb] @ rb.T - sb, axis=1))) / self.mm

    def settle(self, sheet, rounds=30):
        """Spread what is left over all joins of a sheet, then find the smooth corrections per patch: name -> (places, moves)."""
        pose, links = sheet.pose, []
        for j in sheet.joins:
            t, turn = targets(self.patches[j.a], self.patches[j.b], j.contact)
            links.append((j.a, j.b, t, self.patches[j.b].uv[j.contact.kb], turn))
        fixed = max(sheet.names, key=lambda n: len(self.patches[n].nodes))
        arm = ARM_MM * self.mm * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
        by = {}
        for a, b, ta, ub, turn in links:  # the same place in the grid of a and of b, with arms for the direction
            pa = np.concatenate([ta] + [ta + turn @ e for e in arm])
            pb = np.concatenate([ub] + [ub + e for e in arm])
            by.setdefault(a, []).append((pa, b, pb)), by.setdefault(b, []).append((pb, a, pa))
        for _ in range(rounds if len(sheet.names) > 2 else 0):
            for n in sheet.names:
                if n != fixed and n in by:
                    pose[n] = fit(np.concatenate([own for own, _, _ in by[n]]), np.concatenate([pa @ pose[o][0].T + pose[o][1] for _, o, pa in by[n]]))
        moves = {n: ([], []) for n in sheet.names}
        for a, b, ta, ub, _ in links:  # each side gives way by half
            pa, pb = ta @ pose[a][0].T + pose[a][1], ub @ pose[b][0].T + pose[b][1]
            moves[a][0].append(pa), moves[a][1].append((pb - pa) / 2), moves[b][0].append(pb), moves[b][1].append((pa - pb) / 2)
        return {n: (np.concatenate(p), np.concatenate(m)) if p else (np.zeros((0, 2)), np.zeros((0, 2))) for n, (p, m) in moves.items()}

    def draw(self, sheet, step=None):
        """The sheet on one even grid: points, which patch, how, and the joins that were really closed."""
        moves = self.settle(sheet)
        big = sorted(sheet.names, key=lambda n: -len(self.patches[n].nodes) * np.prod(self.patches[n].step))
        step = step or float(np.mean(self.patches[big[0]].step))
        turn = self.upright(sheet, big[0])
        place = {n: (turn @ sheet.pose[n][0], turn @ sheet.pose[n][1]) for n in sheet.names}
        moves = {n: (p @ turn.T, m @ turn.T) for n, (p, m) in moves.items()}
        ends = np.array([[f(self.patches[n].uv @ place[n][0].T + place[n][1], 0) for f in (np.min, np.max)] for n in sheet.names])
        margin = 2 * step + max([np.abs(m).max() for _, m in moves.values() if len(m)] or [0])
        low = ends[:, 0].min(0) - margin
        shape = tuple(np.ceil((ends[:, 1].max(0) + margin - low) / step).astype(int) + 1)
        if np.prod(shape, dtype=float) > 4e8:
            raise ValueError("the surface is too large for one grid")
        xyz, owner = np.full((*shape, 3), np.nan, np.float32), np.zeros(shape, np.uint16)
        number = {n: k + 1 for k, n in enumerate(sheet.names)}
        for n in big:
            p, (r, s) = self.patches[n], place[n]
            lo = np.maximum(np.floor((ends[sheet.names.index(n), 0] - margin - low) / step).astype(int), 0)
            hi = np.minimum(np.ceil((ends[sheet.names.index(n), 1] + margin - low) / step).astype(int) + 1, shape)
            g = np.stack(np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij"), -1) * step + low
            flat = g.reshape(-1, 2)
            if len(moves[n][0]):  # only near the joins is anything moved
                near = cKDTree(moves[n][0]).query(flat, distance_upper_bound=8 * BEND_MM * self.mm)[0]
                k = np.isfinite(near)
                back = flat[k]
                for _ in range(3):
                    back = flat[k] - smooth(moves[n][0], moves[n][1], back, BEND_MM * self.mm)
                flat = flat.copy()
                flat[k] = back
            got = p.sample((flat - s) @ r).reshape(*g.shape[:2], 3)
            box = slice(lo[0], hi[0]), slice(lo[1], hi[1])
            new = np.isfinite(got).all(-1) & (owner[box] == 0)
            xyz[box][new], owner[box][new] = got[new], number[n]
        how = (owner > 0).astype(np.uint8)
        for j in sorted(sheet.joins, key=lambda j: ORDER.index(j.reason)):
            pa = (self.patches[j.a].uv[j.contact.ka] @ place[j.a][0].T + place[j.a][1] - low) / step
            pb = (self.patches[j.b].uv[j.contact.kb] @ place[j.b][0].T + place[j.b][1] - low) / step
            j.filled, why = close(xyz, owner, how, pa, pb, number[j.a], number[j.b], REASONS[j.reason], step,
                                  (TOUCH_FILL_MM if j.reason == "touch" else MAX_GAP_MM) * self.mm / step, ALONG_MM * self.mm / step)
            if why:
                j.why = why
        return xyz, owner, how, step

    def upright(self, sheet, n):
        """Turn of the whole picture so that z grows down the rows, and the normal is that of the largest patch."""
        g = np.nanmean(slopes(self.patches[n])[:, 2], 0) @ sheet.pose[n][0].T  # how z climbs in the picture
        size = np.linalg.norm(g)
        row = g / size if size > 0.2 else np.array([1.0, 0.0])
        flip = np.sign(np.linalg.det(sheet.pose[n][0]))
        return np.stack([row, flip * np.array([-row[1], row[0]])])


def opening(own, free, pa, pb, a, b, most, along):
    """Free cells that lie between the patches a and b, where these are at most `most` cells apart, near the places where they meet."""
    met = np.zeros(own.shape, bool)
    for q in (pa, pb):
        k = np.rint(q).astype(int)
        met[tuple(k[((k >= 0) & (k < own.shape)).all(1)].T)] = True
    if not ((own == a).any() and (own == b).any() and met.any()):
        return np.zeros(own.shape, bool)
    here = np.stack(np.indices(own.shape))
    (da, ia), (db, ib) = (distance_transform_edt(own != q, return_indices=True) for q in (a, b))
    across = ((ia - here) * (ib - here)).sum(0) < -0.5 * da * db  # a on one side, b on the other
    return free & across & (da + db <= most + 1) & (distance_transform_edt(~met) <= along + da + db)


def close(xyz, owner, how, pa, pb, a, b, reason, step, most, along):
    """Fill the cells between two patches along their contact. Returns (cells filled, why not)."""
    pad = 12
    both = np.concatenate([pa, pb])
    lo = np.maximum(np.floor(both.min(0)).astype(int) - pad, 0)
    hi = np.minimum(np.ceil(both.max(0)).astype(int) + pad, owner.shape)
    box = slice(lo[0], hi[0]), slice(lo[1], hi[1])
    own, pts = owner[box], xyz[box]
    free = how[box] == 0
    way = opening(own, free, pa - lo, pb - lo, a, b, most, along)
    # corners and slits a cell wide are left over between the two: close them
    way = binary_closing(np.pad(way | (own == a) | (own == b), 2), np.ones((3, 3), bool))[2:-2, 2:-2] & free & binary_dilation(way, np.ones((3, 3), bool))
    parts, n = label(way, np.ones((3, 3)))
    grow = np.ones((3, 3), bool)
    for k in range(1, n + 1):  # a part must have both patches at its rim
        ring = binary_dilation(parts == k, grow)
        if not ((own[ring] == a).any() and (own[ring] == b).any()):
            way[parts == k] = False
    if not way.any():
        return 0, "" if touching(own, a, b) else "nothing to fill between them"
    got = plate(pts, way, how[box] > 0)
    if got is None:
        return 0, "the gap could not be filled smoothly"
    size = []
    test = pts.copy()
    test[way] = got
    for ax in (0, 1):
        d = np.linalg.norm(np.diff(test, axis=ax), axis=-1)
        new = (way[1:] | way[:-1]) if ax == 0 else (way[:, 1:] | way[:, :-1])
        size.append(d[new & np.isfinite(d)])
    size = np.concatenate(size) / step
    if (np.abs(size - 1) > UNEVEN).mean() > 0.2:
        return 0, f"left open: the filling would be stretched to {np.median(size):.2f} of its length"
    pts[way], how[box][way] = got, reason
    return int(way.sum()), ""


def touching(own, a, b):
    return bool((binary_dilation(own == a, np.ones((3, 3), bool)) & (own == b)).any())


def plate(pts, way, known):
    """The smoothest surface over the cells in way that goes on from the known ones around it: least bending, all solved at once.
    The known cells stay where they are. Letting them give, to take the slope from more of them, made it worse: papyrus bends that fast."""
    ring = binary_dilation(way, np.ones((3, 3), bool), iterations=2) & known
    if ring.sum() < 6:
        return None
    use, index = way | ring, np.full(way.shape, -1)
    index[way] = np.arange(way.sum())
    middle = pts[ring].mean(0, dtype=float)
    rows, cols, vals, right, n = [], [], [], [], 0
    for steps, weight in ((((0, 0), (1, 0), (2, 0)), (1, -2, 1)), (((0, 0), (0, 1), (0, 2)), (1, -2, 1)), (((0, 0), (0, 1), (1, 0), (1, 1)), (1.414, -1.414, -1.414, 1.414)),
                          (((0, 0), (1, 0)), (0.02, -0.02)), (((0, 0), (0, 1)), (0.02, -0.02))):  # the last two only hold cells that nothing else does
        reach = np.max(steps, 0)
        size = way.shape[0] - reach[0], way.shape[1] - reach[1]
        if min(size) <= 0:
            continue
        cut = lambda q, s: q[s[0] : s[0] + size[0], s[1] : s[1] + size[1]]
        i = np.flatnonzero(np.all([cut(use, s) for s in steps], 0) & np.any([cut(way, s) for s in steps], 0))
        b = np.zeros((len(i), 3))
        for s, w in zip(steps, weight):
            k, x = cut(index, s).ravel()[i], cut(pts, s).reshape(-1, 3)[i].astype(float) - middle
            inside = k >= 0
            rows.append(n + np.flatnonzero(inside)), cols.append(k[inside]), vals.append(np.full(inside.sum(), float(w)))
            b[~inside] -= w * x[~inside]
        right.append(b)
        n += len(i)
    if not n:
        return None
    m = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, int(way.sum()))).tocsc()
    try:
        out = splu((m.T @ m).tocsc()).solve(np.asarray(m.T @ np.concatenate(right))) + middle
    except RuntimeError:  # a corner that nothing holds
        return None
    return out if np.isfinite(out).all() else None


def write_sheet(path, xyz, owner, how, step, names, voxel_um, extra=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    good = how > 0
    r, c = np.flatnonzero(good.any(1)), np.flatnonzero(good.any(0))
    box = slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1)
    xyz, owner, how, good = xyz[box], owner[box], how[box], good[box]
    for d, axis in enumerate("xyz"):
        tifffile.imwrite(path / f"{axis}.tif", np.where(good, xyz[..., d], -1).astype(np.float32), compression="zlib")
    tifffile.imwrite(path / "how.tif", how, compression="zlib")
    tifffile.imwrite(path / "patch.tif", owner, compression="zlib")
    cell = (step * voxel_um / 1e4) ** 2
    p = xyz[good]
    meta = dict(format="tifxyz", type="seg", uuid=path.name, scale=[1 / step, 1 / step], bbox=[p.min(0).round(2).tolist(), p.max(0).round(2).tolist()],
                area_cm2=round(float(good.sum() * cell), 4), source="fiberjoin surface", patches=names,
                how={"0": "no surface", "1": "traced", **{str(v): f"filled: {k}" for k, v in REASONS.items()}},
                traced_cm2=round(float((how == TRACED).sum() * cell), 4), filled_cm2={k: round(float((how == v).sum() * cell), 4) for k, v in REASONS.items()})
    (path / "meta.json").write_text(json.dumps({**meta, **(extra or {})}, indent=1))
    return meta


def read_answers(path):
    """Joins and stops from pairs.csv or report.json of `fiberjoin patches`, or from the --report of `fiberjoin pieces`. [(a, b, decision, answer, why)]"""
    if str(path).endswith(".csv"):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if rows and not {"a", "b"} <= set(rows[0]):
            raise ValueError(f"{path} needs columns a and b")
        return [(r["a"], r["b"], (r.get("decision") or "") if "decision" in r else "given", r.get("answer"), r.get("why") or "") for r in rows]
    report = json.loads(Path(path).read_text())
    return [(*(r["pieces"] if "pieces" in r else (r["a"], r["b"])), r.get("decision") or "", r.get("answer"), r.get("why") or "") for r in report["pairs"]]


def sort_answers(answers, likely=False):
    """(joins, stops). In a report of `patches` an answer counts only as it was given in words: with too few rivals it is none."""
    joins, stops = [], []
    for a, b, decision, answer, *why in answers:
        if decision == "given":
            joins.append(Join(a, b, "given"))
        elif decision == "join" and answer in (None, "same sheet"):
            joins.append(Join(a, b, "fibres"))
        elif decision == "likely" and likely and not (why and why[0].startswith("only ")):
            joins.append(Join(a, b, "likely"))
        elif decision in STOPS and (decision == "conflict" or answer in (None, "other sheet")):
            stops.append((a, b))
    return joins, stops


def touches(a, b, voxel_um):
    """The rims of two patches touch along most of where they face each other, and go on at the same depth."""
    c = meeting(a, b, voxel_um, TOUCH_MM)
    c = c and meeting(a, b, voxel_um)
    return c is not None and c.gap_mm <= TOUCH_MM and c.length_mm >= LEAST_CONTACT_MM and c.high_um <= STEP_UM


_ALL = {}


def _take(state):
    _ALL.update(state)


def _touch(jobs):
    p = _ALL["patches"]
    return [(a, b) for a, b in jobs if touches(p[a], p[b], _ALL["um"])]


def find_touching(patches, voxel_um, but=(), workers=1):
    """Pairs whose rims touch, and that nobody has answered yet."""
    names, but = list(patches), {frozenset(q) for q in but}
    low, high = (np.array([getattr(patches[n], k) for n in names]) for k in ("low", "high"))
    reach, near = TOUCH_MM * 1000 / voxel_um + 1, []
    for i, n in enumerate(names):
        near += [(n, names[k]) for k in np.flatnonzero(((low[i + 1 :] - reach <= high[i]) & (high[i + 1 :] + reach >= low[i])).all(1)) + i + 1]
    near = [q for q in near if frozenset(q) not in but]
    parts, state = [near[k : k + 50] for k in range(0, len(near), 50)], dict(patches=patches, um=voxel_um)
    if workers > 1 and len(parts) > 1:
        with ProcessPoolExecutor(workers, initializer=_take, initargs=(state,)) as pool:
            found = list(pool.map(_touch, parts))
    else:
        _take(state)
        found = list(map(_touch, parts))
    return [Join(a, b, "touch") for part in found for a, b in part]


def surface_of_patches(folder, answers, voxel_um, out, touch=False, likely=False, step=None, least_cm2=0.0, workers=4, say=print):
    """Patches with a grid of their own. Writes one folder per surface, joins.csv and sheets.json."""
    joins, stops = sort_answers(answers, likely)
    paths = {p.name: p for p in sorted(Path(folder).iterdir()) if (p / "x.tif").exists()}
    wanted = set(paths) if touch else {n for j in joins for n in (j.a, j.b)}
    patches, refused = {}, {}
    for n in sorted(wanted & set(paths)):
        try:
            patches[n] = load_patch(n, paths[n])
        except ValueError as e:
            refused[n] = str(e)
            say(f"left out {n}: {e}")
    if touch:
        joins += find_touching(patches, voxel_um, [(j.a, j.b) for j in joins] + stops, workers)
    return build(patches, voxel_um, joins, stops, out, step, least_cm2, refused, say)


def build(patches, voxel_um, joins, stops, out, step=None, least_cm2=0.0, refused=None, say=print):
    maker = Builder(patches, voxel_um, joins, stops, say)
    sheets = [s for s in maker.run() if len(s.names) > 1]
    area = lambda n: len(patches[n].nodes) * np.prod(patches[n].step) * (voxel_um / 1e4) ** 2
    sheets.sort(key=lambda s: -sum(map(area, s.names)))
    out, rows = Path(out), []
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("sheet_*")):
        raise ValueError(f"{out} holds surfaces of an earlier run: give an empty folder")
    for s in sheets:
        if sum(map(area, s.names)) < least_cm2:
            continue
        name = f"sheet_{len(rows):04d}"
        try:
            xyz, owner, how, used = maker.draw(s, step)
        except ValueError as e:
            say(f"{name}: {e}")
            continue
        rows.append(dict(name=name, **{k: v for k, v in write_sheet(out / name, xyz, owner, how, used, s.names, voxel_um).items() if k in ("area_cm2", "traced_cm2", "filled_cm2", "patches")},
                         reasons=dict(Counter(j.reason for j in s.joins)), largest_patch_cm2=round(max(map(area, s.names)), 4)))
    write_joins(out / "joins.csv", joins)
    count = Counter(j.state for j in joins)
    (out / "sheets.json").write_text(json.dumps(dict(sheets=rows, joins=dict(count), stops=[list(q) for q in stops], left_out=refused or {}), indent=1))
    say(f"{len(rows)} surfaces from {len(patches)} patches; joins used {count['used']}, refused {count['refused']}")
    return rows, joins


def write_joins(path, joins):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "reason", "state", "why", "gap_mm", "contact_mm", "filled_cells"])
        for j in joins:
            c = j.contact
            w.writerow([j.a, j.b, j.reason, j.state, j.why, *((round(c.gap_mm, 3), round(c.length_mm, 1)) if c else ("", "")), j.filled])


def surface_of_trace(trace, folder, answers, voxel_um, out, likely=False, say=print):
    """Pieces cut out of one trace. They share its grid, so nothing is laid anew: the mesh the trace had at the cut comes back, only
    where the pieces were joined. A cut without mesh is filled."""
    xyz = read_mesh(trace).astype(np.float32)
    pieces = find_pieces(folder)
    names, labels = list(pieces), label_nodes(xyz, pieces)
    step = node_spacing(xyz, trace)
    valid = (xyz > 0).all(-1)
    joins, stops = sort_answers(answers, likely)
    where, home = {n: k + 1 for k, n in enumerate(names)}, {n: {n} for n in names}
    stops = {frozenset(q) for q in stops}
    for j in sorted(joins, key=lambda j: ORDER.index(j.reason)):
        if j.a not in where or j.b not in where:
            j.state, j.why = "refused", "no such piece"
            continue
        one, two = home[j.a], home[j.b]
        hit = one is not two and next((q for q in stops if len(q) == 2 and len(q & one) == 1 and len(q & two) == 1), None)
        if hit:
            j.state, j.why = "refused", f"would put {' and '.join(sorted(hit))} in one surface, and these were called different sheets"
            continue
        j.state = "used"
        if one is not two:
            one |= two
            for n in two:
                home[n] = one
    out, rows = Path(out), []
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("sheet_*")):
        raise ValueError(f"{out} holds surfaces of an earlier run: give an empty folder")
    reach = MAX_GAP_MM * 1000 / voxel_um
    sheets = sorted({id(h): h for h in home.values() if len(h) > 1}.values(), key=lambda h: -sum((labels == where[n]).sum() for n in h))
    for h in sheets:
        mine = [n for n in names if n in h]
        owner = np.zeros(labels.shape, np.uint16)
        for k, n in enumerate(mine):
            owner[labels == where[n]] = k + 1
        how, pts = (owner > 0).astype(np.uint8), np.where((owner > 0)[..., None], xyz, np.nan)
        for j in joins:
            if j.state != "used" or j.a not in h:
                continue
            a, b = (np.argwhere(owner == mine.index(n) + 1) for n in (j.a, j.b))
            pa, pb = facing_nodes(a, b, reach / step)
            if len(pa) < 2:
                j.why = "no edges face each other"
                continue
            most, along = reach / step, ALONG_MM * 1000 / voxel_um / step
            way = opening(owner, how == 0, pa, pb, mine.index(j.a) + 1, mine.index(j.b) + 1, most, along)
            way |= binary_closing(np.pad(way | (owner > 0), 2), np.ones((3, 3), bool))[2:-2, 2:-2] & (how == 0) & binary_dilation(way, np.ones((3, 3), bool))
            back = way & valid & (labels == 0)
            pts[back], how[back] = xyz[back], REASONS[j.reason]
            j.filled = int(back.sum())
            if (way & ~valid).any():
                j.filled += close(pts, owner, how, pa.astype(float), pb.astype(float), mine.index(j.a) + 1, mine.index(j.b) + 1, REASONS[j.reason], step, most, along)[0]
        name = f"sheet_{len(rows):04d}"
        meta = write_sheet(out / name, pts, owner, how, step, mine, voxel_um)
        rows.append(dict(name=name, area_cm2=meta["area_cm2"], traced_cm2=meta["traced_cm2"], filled_cm2=meta["filled_cm2"], patches=mine))
    write_joins(out / "joins.csv", joins)
    (out / "sheets.json").write_text(json.dumps(dict(sheets=rows, joins=dict(Counter(j.state for j in joins)), stops=[sorted(q) for q in stops], left_out={}), indent=1))
    say(f"{len(rows)} surfaces from {len(names)} pieces")
    return rows, joins


def facing_nodes(a, b, reach):
    """Nodes of a and b on one grid that are each other's nearest across the gap, both ways."""
    ta, tb = cKDTree(a), cKDTree(b)
    d, k = tb.query(a, distance_upper_bound=reach)
    i = np.flatnonzero(np.isfinite(d))
    i = i[ta.query(b[k[i]])[0] > 0.7 * d[i]]
    d2, k2 = ta.query(b, distance_upper_bound=reach)
    m = np.flatnonzero(np.isfinite(d2))
    m = m[tb.query(a[k2[m]])[0] > 0.7 * d2[m]]
    return np.concatenate([a[i], a[k2[m]]]), np.concatenate([b[k[i]], b[m]])
