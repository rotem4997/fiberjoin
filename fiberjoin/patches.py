"""Take separate patches, as they come out of a tracer, and prepare each facing pair for pieces.rejoin().

rejoin() was made for the pieces of one cut trace, which share one grid. Two separate patches do not: their grids can be
turned against each other, mirrored, or have another step. So each pair of rims that face each other across a gap is
laid on one new local grid, with a hole where the gap is. From there on the test is the same as for a cut trace.

In the new grid the rows run along the axis of the scroll and the normal points to its middle, as in the official
segments: the fibre comparison looks for fibres along rows and columns, and weighs the depth of the papyrus.
"""
from __future__ import annotations

import csv
import json
import shutil
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import binary_erosion, map_coordinates, uniform_filter
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .extend import CT
from .match import names_in_villa, not_tied
from .pieces import MAX_GAP_MM, RenderedSegment, node_spacing, point_file, read_mesh, rejoin
from .segment import split_level

GRID_UM = 93.62  # step of the new grid: 10 voxels of a 9.362 um scan
HALF_MM = 7.0  # the new grid reaches this far from the middle of the contact
MIN_CONTACT_MM = 1.4  # shorter contacts have no room for the narrowest strip
LEAN, FLAT_UM = 0.35, 30.0  # a facing rim may lie this far off the plane of the patch: share of the distance, plus um
OVERLAP_CM2 = 0.05  # two patches that lie on each other over more than this are not two sides of a gap
UNEVEN = 0.35  # a grid whose steps differ more than this from their median is refused
ON_PATCH = 0.99, 0.90  # share of a strip on its own patch, tried in turn. At a cut in one trace 0.7 will do; here the gap is wide, and
# nothing is known in it. The ragged rims of real patches leave every third pair no place at 0.99
FOLLOW_UM = 48  # grid on which the sheet is followed: small patches have no room for the usual one
RIM_CELL = 20.0  # steps of the patch coordinates
RIVALS = 10  # other patches near the gap that compete
FACES_IN = 0.15  # cosine between the normal and the way to the middle; below it, inner and outer side are not told apart
MOST_RIMS = 400  # rim nodes looked at closely per pair
OFF_GRID_MM = 0.25  # the two rims must fit one flat grid this well, along the gap


@dataclass
class Patch:
    name: str
    path: str
    xyz: np.ndarray
    step: tuple  # voxels between rows, and between columns
    ok: np.ndarray = field(init=False)
    nodes: np.ndarray = field(init=False)

    def __post_init__(self):
        self.ok, self.planes = (self.xyz > 0).all(-1), {}
        self.nodes = np.argwhere(self.ok)
        self.points = self.xyz[self.ok].astype(float)
        self.uv = self.nodes * np.array(self.step)
        self.tree, self.flat = cKDTree(self.points), cKDTree(self.uv)
        self.low, self.high = self.points.min(0), self.points.max(0)
        rim = self.ok & ~binary_erosion(self.ok, np.ones((3, 3)))
        self.rim = np.flatnonzero(rim[self.ok])

    def frame(self, k, reach):
        """The patch around node k as a plane: how a step in the grid moves in the scan, (3, 2)."""
        if (k, reach) not in self.planes:
            self.planes[k, reach] = self._frame(k, reach)
        return self.planes[k, reach]

    def _frame(self, k, reach):
        near = self.flat.query_ball_point(self.uv[k], reach)
        a = self.uv[near] - self.uv[near].mean(0)
        if len(near) < 6 or np.linalg.matrix_rank(a, tol=1e-3 * reach) < 2:
            return None
        return np.linalg.lstsq(a, self.points[near] - self.points[near].mean(0), rcond=None)[0].T

    @cached_property
    def normals(self):
        """The normal at every node, of the plane through the nodes within four steps: a least squares fit, all at once."""
        ok = self.ok.astype(float)
        mean = lambda a: uniform_filter(np.where(self.ok, a, 0.0), 9, mode="constant")
        n = uniform_filter(ok, 9, mode="constant") + 1e-12
        u, v = (g * s for g, s in zip(np.indices(ok.shape).astype(float), self.step))
        x = self.xyz.astype(float) - self.points.mean(0)
        mu, mv, mx = mean(u) / n, mean(v) / n, np.stack([mean(x[..., i]) for i in range(3)], -1) / n[..., None]
        uu, vv, uv = mean(u * u) / n - mu**2, mean(v * v) / n - mv**2, mean(u * v) / n - mu * mv
        xu, xv = (np.stack([mean(x[..., i] * q) for i in range(3)], -1) / n[..., None] - mx * mq[..., None] for q, mq in ((u, mu), (v, mv)))
        flat = uu * vv - uv**2 > 0.05 * (min(self.step) ** 2) * np.maximum(uu, vv)
        normal = np.cross(vv[..., None] * xu - uv[..., None] * xv, uu[..., None] * xv - uv[..., None] * xu)
        size = np.linalg.norm(normal, axis=-1)
        normal[~flat | (n < 5.5 / 81) | (size == 0)] = np.nan
        return (normal / np.where(size > 0, size, 1)[..., None])[self.ok]

    def sample(self, uv):
        """Points of the patch at grid positions; nan where one of the four corners is missing."""
        at = np.moveaxis(uv / np.array(self.step), -1, 0)
        out = np.stack([map_coordinates(self.xyz[..., d].astype(float), at, order=1, cval=0) for d in range(3)], -1)
        i, j = (np.floor(a + 1e-6).astype(int) for a in at)
        good = np.ones(i.shape, bool)
        for a, b in np.ndindex(2, 2):
            p, q = i + a * (at[0] - i > 1e-6), j + b * (at[1] - j > 1e-6)
            inside = (p >= 0) & (q >= 0) & (p < self.ok.shape[0]) & (q < self.ok.shape[1])
            good &= inside & self.ok[np.clip(p, 0, self.ok.shape[0] - 1), np.clip(q, 0, self.ok.shape[1] - 1)]
        out[~good] = np.nan
        return out


def load_patch(name, path):
    """Read a tifxyz patch, or say why it cannot be used."""
    xyz = read_mesh(path)
    ok = (xyz > 0).all(-1)
    if ok.sum() < 50:
        raise ValueError("it has almost no surface")
    steps = []
    for axis in (0, 1):
        a = np.linalg.norm(np.diff(xyz, axis=axis), axis=-1)
        a = a[ok[1:] & ok[:-1]] if axis == 0 else a[ok[:, 1:] & ok[:, :-1]]
        if len(a) < 20:
            raise ValueError("it has almost no surface")
        middle = float(np.median(a))
        if np.mean(np.abs(a / middle - 1) > UNEVEN) > 0.1:
            raise ValueError("the steps of its grid are too uneven: it is not flattened")
        steps.append(middle)
    if max(steps) < 1.05 * min(steps):  # an even grid: trust its meta.json, as for a cut trace
        steps = [node_spacing(xyz, path)] * 2
    a, b = (xyz[1:, :-1] - xyz[:-1, :-1]), (xyz[:-1, 1:] - xyz[:-1, :-1])
    both = ok[1:, :-1] & ok[:-1, :-1] & ok[:-1, 1:]
    lean = np.abs((a * b).sum(-1)[both]) / (np.linalg.norm(a[both], axis=-1) * np.linalg.norm(b[both], axis=-1) + 1e-9)
    if np.median(lean) > 0.35:
        raise ValueError("the rows and columns of its grid are not square to each other: it is not flattened")
    return Patch(name, str(path), xyz, tuple(steps))


def lean_samples(q, most=40):
    """Some points of a patch with the direction of its normal, seen along the scroll: (points, directions)."""
    p, n = [], []
    for k in range(0, len(q.points), max(1, len(q.points) // most)):
        f = q.frame(k, 4 * max(q.step))
        if f is not None:
            full = np.cross(f[:, 0], f[:, 1])
            m = full[:2]
            if np.linalg.norm(m) > 0.5 * np.linalg.norm(full):
                p.append(q.points[k]), n.append(m / np.linalg.norm(m))
    return np.array(p).reshape(-1, 3), np.array(n).reshape(-1, 2)


def thin_rim(q):
    """The rim as one point and one normal per small cell: enough to rule most pairs out without reading them."""
    k = q.rim[np.isfinite(q.normals[q.rim]).all(1)]
    if not len(k):
        return np.zeros((0, 6), np.float32)
    n = q.normals[k]
    _, cell = np.unique((q.points[k] // RIM_CELL).astype(int), axis=0, return_inverse=True)
    cell = cell.ravel()
    size = np.bincount(cell)
    return np.stack([np.bincount(cell, v) / size for v in np.c_[q.points[k], n].T], -1).astype(np.float32)


class Shelf:
    """The patches of a folder. Only the box around each is held; a patch is read when it is asked for, and the last few are kept."""

    KEEP = 500_000  # nodes held at once, about 0.3 GB: large patches count for more than small ones

    def __init__(self, names, paths, low, high, step, samples=(), rims=()):
        self.names, self.paths, self.low, self.high, self.step, self.samples = names, paths, np.array(low), np.array(high), np.array(step), samples
        self.rims = rims  # the rim of each patch, thinned to one point and normal per RIM_CELL
        self._held = OrderedDict()

    def __getstate__(self):  # a worker that starts as a new process reads its patches itself
        return {**self.__dict__, "_held": OrderedDict()}

    def __len__(self):
        return len(self.names)

    def __getitem__(self, k):
        if k not in self._held:
            self._held[k] = load_patch(self.names[k], self.paths[k])
            size = sum(len(p.nodes) for p in self._held.values())
            while size > self.KEEP and len(self._held) > 1:
                size -= len(self._held.popitem(last=False)[1].nodes)
        self._held.move_to_end(k)
        return self._held[k]

    def rims_near(self, reach):
        """Pairs of patches whose rims come within reach of each other somewhere, and some that do not quite."""
        size = int(np.ceil((reach + 2 * RIM_CELL) / RIM_CELL))
        who = np.repeat(np.arange(len(self)), [len(r) for r in self.rims])
        cells = (np.concatenate(self.rims)[:, :3] // (size * RIM_CELL)).astype(int)
        cells -= cells.min(0) - 1
        shape = cells.max(0) + 2
        there = csr_matrix((np.ones(len(who), np.int32), (np.ravel_multi_index(cells.T, shape), who)), shape=(int(np.prod(shape)), len(self)))
        used = np.unique(np.ravel_multi_index(cells.T, shape))
        at = np.stack(np.unravel_index(used, shape), -1)
        both = csr_matrix((len(self), len(self)), dtype=np.int32)
        for step in np.ndindex(3, 3, 3):  # each cell with itself and the 26 around it
            both = both + there[used].T @ there[np.ravel_multi_index((at + np.array(step) - 1).T, shape)]
        i, j = both.nonzero()
        return i[i < j], j[i < j]

    def near(self, low, high, reach):
        return np.flatnonzero(((self.low - reach <= high) & (self.high + reach >= low)).all(1))


def scroll_middle(shelf, bands=6):
    """The middle of the scroll as x and y over z, where the normals of all patches meet best. None if they do not say."""
    p, n = (np.concatenate([s[k] for s in shelf.samples]) for k in (0, 1))
    if len(p) < 30:
        return None
    edges = np.quantile(p[:, 2], np.linspace(0, 1, bands + 1))
    out = []
    for low, high in zip(edges[:-1], edges[1:]):
        k = (p[:, 2] >= low) & (p[:, 2] <= high)
        t = np.stack([-n[k, 1], n[k, 0]], -1)
        weight = np.ones(k.sum())
        for _ in range(20):  # least squares, with less and less say for normals that point elsewhere
            a, b = (t * weight[:, None]), (t * p[k, :2]).sum(-1) * weight
            sol, _, rank, sv = np.linalg.lstsq(a, b, rcond=None)
            if rank < 2 or sv[1] < 0.05 * sv[0]:
                sol = None
                break
            off = np.abs((t * (sol - p[k, :2])).sum(-1))
            weight = 1 / np.sqrt(1 + (off / (np.median(off) + 1e-6)) ** 2)
        if sol is not None:
            out.append((float(p[k, 2].mean()), *map(float, sol)))
    return np.array(out) if out else None


def upright(patch, k, middle, reach):
    """Turn at node k: the grid directions of the new rows and columns, as the rows of a (2, 2) matrix."""
    f = patch.frame(k, reach)
    if f is None:
        raise ValueError("the patch is too small there")
    size = np.linalg.norm(f, axis=0)
    along = f[2] / size  # how much a step in each grid direction climbs
    if np.linalg.norm(along) < 0.6:
        raise ValueError("the sheet lies across the axis of the scroll there, so the direction of its fibres is not known")
    row = along / np.linalg.norm(along)
    col = np.array([-row[1], row[0]])
    p = patch.points[k]
    centre = np.array([np.interp(p[2], middle[:, 0], middle[:, i]) for i in (1, 2)])
    normal = np.cross(f @ row, f @ col)
    inward = (normal[:2] @ (centre - p[:2])) / (np.linalg.norm(normal) * np.linalg.norm(centre - p[:2]) + 1e-9)
    if abs(inward) < FACES_IN:
        raise ValueError("the sheet runs straight at the middle of the scroll there, so its inner side is not known")
    if inward < 0:
        col = -col
    return np.stack([row, col])


def contact(a, b, voxel_um):
    """Where the rims of a and b face each other. None, or a dict with the paired rim nodes in the middle of the contact."""
    mm = 1000 / voxel_um
    reach = MAX_GAP_MM * mm + max(a.step + b.step)
    if (a.low - reach > b.high).any() or (b.low - reach > a.high).any():
        return None
    p = a.points[a.rim]
    d, j = b.tree.query(p, distance_upper_bound=reach)
    near = np.flatnonzero(np.isfinite(d))
    if len(near) < 3:
        return None
    # the way from the rim leads out of a, not over it
    near = near[a.tree.query(b.points[j[near]])[0] > 0.7 * d[near]]
    near = near[:: max(1, -(-len(near) // MOST_RIMS))]
    k, m, d = a.rim[near], j[near], d[near]
    w = b.points[m] - a.points[k]
    good = np.ones(len(k), bool)
    for patch, node in ((a, k), (b, m)):  # out along the plane of each, not up to the next sheet
        high = np.abs((w * patch.normals[node]).sum(1))
        flat = np.sqrt(np.maximum((w**2).sum(1) - high**2, 0))
        good &= (high <= LEAN * flat + FLAT_UM / voxel_um) & (flat >= 0.5 * min(a.step + b.step))  # nan: no plane there, so no
    k, m, d = k[good], m[good], d[good]
    if len(k) < 3:
        return None
    tree = cKDTree(a.points[k])
    count = np.array([len(v) for v in tree.query_ball_point(a.points[k], 3 * mm)])
    # the middle: the place with most contact around it, and of those the one nearest to their mean
    full = np.flatnonzero(count >= 0.9 * count.max())
    centre = full[int(np.linalg.norm(a.points[k[full]] - a.points[k[full]].mean(0), axis=1).argmin())]
    use = np.array(tree.query_ball_point(a.points[k[centre]], 4 * mm))
    length = np.linalg.norm(np.ptp(a.points[k[use]], axis=0)) / mm
    return dict(a=k[use], b=m[use], centre=int(k[centre]), at=a.points[k[centre]].round(1).tolist(), length_mm=float(length), gap_mm=float(np.median(d[use]) / mm))


def overlap_cm2(a, b, voxel_um):
    """How much of the smaller patch lies on the other one."""
    if (a.low > b.high).any() or (b.low > a.high).any():
        return 0.0
    small, large = (a, b) if len(a.points) * np.prod(a.step) < len(b.points) * np.prod(b.step) else (b, a)
    d, _ = large.tree.query(small.points, distance_upper_bound=0.75 * max(large.step) + FLAT_UM / voxel_um)
    return float(np.isfinite(d).sum() * np.prod(small.step) * (voxel_um / 1e4) ** 2)


def lay_together(a, b, c):
    """The grid of b in the grid of a: (turn, shift, off), with uv_a = turn @ uv_b + shift. turn may mirror."""
    turns, want = [], []
    for k, m in zip(c["a"], c["b"]):
        f, g = a.frame(k, 8 * max(a.step)), b.frame(m, 8 * max(b.step))
        if f is None or g is None:
            continue
        back = np.linalg.pinv(f)
        turns.append(back @ g)
        # the bend of the sheet is shared between the two planes
        w = b.points[m] - a.points[k]
        ahead = back @ w
        behind = back @ g @ np.linalg.pinv(g) @ w
        want.append((a.uv[k] + (ahead + behind) / 2, b.uv[m]))
    if len(turns) < 3:
        raise ValueError("the patches are too small at the gap")
    signs = np.sign(np.linalg.det(np.array(turns)))
    sign = 1 if signs.sum() >= 0 else -1
    if (signs == sign).mean() < 0.8:
        raise ValueError("the two rims do not lie flat to each other")
    u, _, v = np.linalg.svd(np.mean([t for t, s in zip(turns, signs) if s == sign], 0))
    turn = u @ np.diag([1, sign * np.sign(np.linalg.det(u @ v))]) @ v
    to, at = (np.array(q) for q in zip(*want))
    off = to - at @ turn.T
    shift = np.median(off, 0)
    return turn, shift, float(np.median(np.linalg.norm(off - shift, axis=1)))


def grid_around(centre, turn, half, step):
    n = np.arange(-int(half / step), int(half / step) + 1) * step
    r, c = np.meshgrid(n, n, indexing="ij")
    return centre + r[..., None] * turn[0] + c[..., None] * turn[1]


def write_mesh(path, xyz, step):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    good = np.isfinite(xyz).all(-1)
    for d, axis in enumerate("xyz"):
        tifffile.imwrite(path / f"{axis}.tif", np.where(good, xyz[..., d], -1).astype(np.float32))
    (path / "meta.json").write_text(json.dumps(dict(format="tifxyz", type="seg", uuid=path.name, scale=[1 / step, 1 / step])))
    return str(path)


def prepare(a, b, c, patches, middle, voxel_um, out):
    """Write the pair as one trace with its two pieces, and the rivals around it. Returns what rejoin() needs."""
    mm, step = 1000 / voxel_um, GRID_UM / voxel_um
    turn, shift, off = lay_together(a, b, c)
    if off > OFF_GRID_MM * mm:
        raise ValueError(f"the two rims do not fit one flat grid: {off / mm:.2f} mm off")
    way = upright(a, c["centre"], middle, 0.6 * mm)
    grid = grid_around(a.uv[c["centre"]], way, HALF_MM * mm, step)
    one, two = a.sample(grid), b.sample((grid - shift) @ turn)
    has_a, has_b = (np.isfinite(q).all(-1) for q in (one, two))
    has_b &= ~has_a
    # where a and b lie on each other only a counts; and only what hangs together with the contact
    joint = np.where(has_a[..., None], one, two)
    joint[~(has_a | has_b)] = np.nan
    out = Path(out)
    trace = write_mesh(out / "trace", joint, step)
    write_mesh(out / "pieces" / a.name, np.where(has_a[..., None], joint, np.nan), step)
    write_mesh(out / "pieces" / b.name, np.where(has_b[..., None], joint, np.nan), step)
    rivals, gap = [], (a.points[c["a"]] + b.points[c["b"]]) / 2
    middle_of_gap = gap[np.linalg.norm(gap - gap.mean(0), axis=1).argmin()]
    for index in patches.near(gap.min(0), gap.max(0), 2 * mm):
        q = a if patches.names[index] == a.name else b if patches.names[index] == b.name else patches[index]
        keep = np.ones(len(q.points), bool)
        if q is a or q is b:  # another turn of the same patch is a rival too
            here = a.uv[c["centre"]] if q is a else b.uv[c["b"]].mean(0)
            keep = np.linalg.norm(q.uv - here, axis=1) > 2.5 * HALF_MM * mm
        if not keep.any():
            continue
        d, k = (q.tree if keep.all() else cKDTree(q.points[keep])).query(middle_of_gap)
        if d < 2 * mm:
            rivals.append((float(d), q, int(np.flatnonzero(keep)[k]), not keep.all()))
    listed = []
    for d, q, k, turn_of_own in sorted(rivals, key=lambda v: v[0])[:RIVALS]:
        try:
            way_q = upright(q, k, middle, 0.6 * mm)
        except ValueError:
            continue
        name = f"{q.name}~turn" if turn_of_own else q.name
        listed.append((name, write_mesh(out / "rivals" / name, q.sample(grid_around(q.uv[k], way_q, HALF_MM * mm, step)), step)))
    angle = np.degrees(np.arctan2(turn[1, 0], turn[0, 0]))
    return dict(trace=trace, pieces=str(out / "pieces"), rivals=listed, turned_deg=round(float(angle), 1), mirrored=bool(np.linalg.det(turn) < 0),
                off_grid_mm=round(off / mm, 3), gap_mm=round(c["gap_mm"], 2), contact_mm=round(c["length_mm"], 1))


ANSWERS = {"join": "same sheet", "other sheet": "other sheet"}
WHY = {
    "likely": "leans to the same sheet, but only when both directions are averaged",
    "unsure": "the evidence is not clear enough",
    "unstable": "the answer changed when the strips were moved a little",
    "conflict": "some tests say the same sheet and others another sheet",
    "not testable": "no strip could be measured on both sides: it left the patch, met a hole, or too few neighbours could be compared",
}
FEWEST_RIVALS = 3  # an answer needs this many other sheets that could have won


def answer(row):
    """(answer, reason) in plain words for one pair of rejoin()'s report."""
    if row is None:
        return "can't tell", "the contact is too short for the narrowest strip"
    ran = [t for t in row["tests"] if "candidates" in t]
    rivals = int(np.median([len(set(t["candidates"]) - {"trace"}) for t in ran])) if ran else 0
    if row["decision"] in ANSWERS and rivals < FEWEST_RIVALS:
        return "can't tell", f"only {rivals} other sheets near the gap: too few to compare with"
    return ANSWERS.get(row["decision"], "can't tell"), WHY.get(row["decision"], f"compared with {rivals} other patches")


_ALL = {}


def _take(state):
    _ALL.update(state)


def _workers(n):
    """A pool whose workers hold what _ALL holds now, however they start: see pieces._workers."""
    return ProcessPoolExecutor(n, initializer=_take, initargs=(dict(_ALL),))


def _look(job):
    try:
        p = load_patch(*job)
    except (ValueError, OSError) as e:
        return f"{e}"
    return p.low, p.high, max(p.step), lean_samples(p), thin_rim(p)


def open_folder(folder, workers=4):
    """All patches in a folder that can be used, and what was refused with the reason."""
    found = [(p.name, str(p)) for p in sorted(Path(folder).iterdir()) if (p / "x.tif").exists()]
    if not found:
        raise ValueError(f"{folder} holds no tifxyz patches (folders with x.tif, y.tif and z.tif)")
    with ProcessPoolExecutor(workers) as pool:
        got = list(pool.map(_look, found, chunksize=8))
    good = [(*f, *g) for f, g in zip(found, got) if not isinstance(g, str)]
    refused = {n: g for (n, _), g in zip(found, got) if isinstance(g, str)}
    return Shelf(*map(list, zip(*good))) if good else [], refused


def may_face(one, two, reach, voxel_um):
    """From the thinned rims alone: could one lead out along its plane to the other? Looser than contact()."""
    slack = 1.5 * RIM_CELL
    d, k = cKDTree(two[:, :3]).query(one[:, :3], distance_upper_bound=reach + slack)
    near = np.flatnonzero(np.isfinite(d))
    if not len(near):
        return False
    w = two[k[near], :3] - one[near, :3]
    allowed = LEAN * d[near] + FLAT_UM / voxel_um + 0.5 * RIM_CELL
    return bool(((np.abs((w * one[near, 3:]).sum(1)) <= allowed) & (np.abs((w * two[k[near], 3:]).sum(1)) <= allowed)).any())


def _maybe(jobs):
    s = _ALL["patches"]
    return [(i, j) for i, j in jobs if may_face(s.rims[i], s.rims[j], _ALL["reach"], _ALL["voxel_um"])]


def _contact(job):
    a, b = (_ALL["patches"][k] for k in job)
    if len(a.rim) > len(b.rim):
        a, b, job = b, a, job[::-1]
    c = contact(a, b, _ALL["voxel_um"])
    return None if c is None else (*job, c, overlap_cm2(a, b, _ALL["voxel_um"]))


def find_pairs(patches, voxel_um, workers=4, only=None, within=None):
    """Rims that face each other: (index a, index b, contact, why it cannot be tested or None), longest first.
    only: look at these pairs of indices alone. within: (from, to), keep contacts at these heights."""
    reach = MAX_GAP_MM * 1000 / voxel_um + 2 * patches.step.max()
    quick = only is None
    if quick:
        i, j = patches.rims_near(reach)
        order = np.lexsort((j, i, patches.low[i, 2] // 500))  # neighbours after each other: fewer reads
        only = list(zip(i[order].tolist(), j[order].tolist()))
    if within is not None:
        inside = (patches.high[:, 2] + reach >= within[0]) & (patches.low[:, 2] - reach <= within[1])
        only = [(i, j) for i, j in only if inside[i] and inside[j]]
    _ALL.update(patches=patches, voxel_um=voxel_um, reach=reach)
    with _workers(workers) as pool:
        if quick:
            only = [q for part in pool.map(_maybe, [only[k : k + 500] for k in range(0, len(only), 500)]) for q in part]
        got = [g for g in pool.map(_contact, only, chunksize=32) if g]
    out = []
    for i, j, c, cm2 in got:
        if within is not None and not within[0] <= c["at"][2] <= within[1]:
            continue
        why = None
        if cm2 > OVERLAP_CM2:
            why = f"the patches lie on each other over {cm2:.2f} cm2: this is an overlap, not a gap"
        elif c["length_mm"] < MIN_CONTACT_MM:
            why = f"the rims face each other over only {c['length_mm']:.1f} mm"
        out.append((i, j, c, why))
    return sorted(out, key=lambda q: -q[2]["length_mm"])


def _pair(job):
    i, j, c, why, use = job
    patches, a, b = _ALL["patches"], _ALL["patches"][i], _ALL["patches"][j]
    at, began = c["at"], time.time()
    row = dict(a=a.name, b=b.name, answer="can't tell", why=why, decision=None, x=round(at[0]), y=round(at[1]), z=round(at[2]),
               gap_mm=round(c["gap_mm"], 2), contact_mm=round(c["length_mm"], 1))
    if why:
        return row, None, []
    work = Path(use["out"]) / "work" / f"{a.name}__{b.name}"
    try:
        made = prepare(a, b, c, patches, _ALL["middle"], use["voxel_um"], work)
        cfg = (use["voxel_um"], use["level"], use["ct"], use["ct_scale"], use["cache"])
        rivals = [RenderedSegment(n, p, *cfg, str(work / "strips")) for n, p in made["rivals"]]
        report, links = rejoin(made["trace"], made["pieces"], rivals, *cfg, str(work / "trace.zarr"), 1, patches=True, cover=ON_PATCH, holes=False, follow_um=FOLLOW_UM)
        found = report["pairs"][0] if report["pairs"] else None
        row["answer"], row["why"] = answer(found)
        row.update(decision=found and found["decision"], turned_deg=made["turned_deg"], mirrored=made["mirrored"], off_grid_mm=made["off_grid_mm"])
        if use["pictures"]:
            from .picture import draw

            row["picture"] = f"pictures/{a.name}__{b.name}.png"
            draw(work, row, use, Path(use["out"]) / row["picture"])
        return row, found, links["join"] if row["answer"] == "same sheet" else []
    except ValueError as e:
        row["why"] = str(e)
        return row, None, []
    finally:
        row["seconds"] = round(time.time() - began, 1)
        if not use["keep"]:
            shutil.rmtree(work, ignore_errors=True)


def check_scan(ct, ct_scale, cache):
    """A wrong address would otherwise show up as "can't tell" for every pair."""
    base, level = split_level(ct)
    for at, what in ((ct, "no such scan"), (f"{base}/{level + 1}", "the next coarser level of the scan is needed too, and missing")):
        try:
            CT(at, ct_scale, cache)
        except FileNotFoundError:
            raise ValueError(f"{what}: {at}") from None


def join_patches(folder, ct, voxel_um, out, level=1, ct_scale=1.0, cache=None, middle=None, workers=4, only=None, most=None, pictures=True, keep=False,
                 dry=False, within=None, say=print):
    """The whole way: a folder of patches and the scan in, one answer per facing pair out."""
    if not dry:
        check_scan(ct, ct_scale, cache)
    patches, refused = open_folder(folder, workers)
    for name, why in refused.items():
        say(f"left out {name}: {why}")
    if len(patches) < 2:
        raise ValueError("fewer than two patches can be used")
    middle = scroll_middle(patches) if middle is None else np.atleast_2d(np.asarray(middle, float))
    if middle is None:
        raise ValueError("the patches do not show where the middle of the scroll is: give it with --middle")
    blank = dict(answer="can't tell", decision=None)
    rows, tests, links = [], [], []
    if only:
        place, want = {n: k for k, n in enumerate(patches.names)}, []
        for a, b in dict.fromkeys(tuple(sorted(q)) for q in only):
            if a in place and b in place and a != b:
                want.append((place[a], place[b]))
            else:
                rows.append(dict(blank, a=a, b=b, why=f"{a if a not in place else b} is not in the folder or cannot be used" if a != b else "one patch twice"))
        pairs = find_pairs(patches, voxel_um, workers, want, within)
        seen = {frozenset(q[:2]) for q in pairs}
        rows += [dict(blank, a=patches.names[i], b=patches.names[j], why=f"no rims face each other within {MAX_GAP_MM} mm") for i, j in want
                 if frozenset((i, j)) not in seen]
    else:
        pairs = find_pairs(patches, voxel_um, workers, None, within)
    can = [q for q in pairs if q[3] is None]
    say(f"{len(patches)} patches, {len(pairs)} pairs of rims face each other, {len(can)} can be tested")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [q for q in pairs if q[3]] + (can[:most] if most is not None else can)
    use = dict(out=str(out), ct=ct, voxel_um=voxel_um, level=level, ct_scale=ct_scale, cache=cache, pictures=pictures, keep=keep)
    if dry:
        todo = [(i, j, c, why or "not tested yet") for i, j, c, why in pairs]
    _ALL.update(patches=patches, middle=middle)
    with _workers(workers) as pool:
        for row, found, points in pool.map(_pair, [(*q, use) for q in todo]):
            rows.append(row), links.extend(points)
            if found:
                tests.append(found)
                say(f"{row['answer']:11} {row['a']}  {row['b']}  ({row['why']})")
    if not keep and (out / "work").exists():
        (out / "work").rmdir()
    report = dict(settings={k: v for k, v in use.items() if k != "out"}, middle=middle.round(1).tolist(), left_out=refused, pairs=rows, tests=tests)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    folders = names_in_villa({**{(n,): Path(folder) / n for n in refused}, **{n.removesuffix(".tifxyz"): p for n, p in zip(patches.names, patches.paths)}}) if links else {}
    if lost := not_tied([(a, b) for a, b, _ in links], folders):
        say(lost)
    (out / "same-sheet.json").write_text(json.dumps(point_file(links, folders=folders), indent=1))
    with open(out / "pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["answer", "a", "b", "why", "gap_mm", "contact_mm", "x", "y", "z", "turned_deg", "mirrored", "off_grid_mm", "decision", "seconds", "picture"])
        w.writeheader(), w.writerows(rows)  # one row per pair, tested or not
    return report
