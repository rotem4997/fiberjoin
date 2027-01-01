import csv
import json
import multiprocessing
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest
import tifffile
from scipy.ndimage import gaussian_filter1d

from fiberjoin import patches as fp
from fiberjoin.cli import main
from fiberjoin.pieces import RenderedSegment, find_pieces, label_nodes, read_mesh

UM = 9.362
MM = 1000 / UM
MIDDLE = np.array([[0.0, 4000.0, 4000.0]])
RADIUS = 3000.0


def shelf(*ps):
    return fp.Shelf([p.name for p in ps], [p.path for p in ps], [p.low for p in ps], [p.high for p in ps], [max(p.step) for p in ps], [fp.lean_samples(p) for p in ps],
                    [fp.thin_rim(p) for p in ps])


def patch(root, name, along, up, radius=RADIUS, step=8.0, turn=0.0, mirror=False, squash=1.0):
    """A patch of a round sheet: along (from, to) the turn and up (from, to), in mm, on a grid turned by `turn` degrees."""
    along, up = np.array(along) * MM, np.array(up) * MM
    size = 1.5 * max(np.ptp(along), np.ptp(up))
    n = np.arange(-size / 2, size / 2, step)
    r, c = np.meshgrid(n, n * squash, indexing="ij")
    if mirror:
        c = -c
    s, k = np.sin(np.radians(turn)), np.cos(np.radians(turn))
    z, x = up.mean() + k * r - s * c, along.mean() + s * r + k * c
    angle = x / RADIUS
    xyz = np.stack([MIDDLE[0, 1] + radius * np.cos(angle), MIDDLE[0, 2] + radius * np.sin(angle), 5000 + z], -1)
    xyz[(x < along[0]) | (x > along[1]) | (z < up[0]) | (z > up[1])] = -1
    d = root / name
    d.mkdir(parents=True)
    for i, axis in enumerate("xyz"):
        tifffile.imwrite(d / f"{axis}.tif", xyz[..., i].astype(np.float32))
    (d / "meta.json").write_text(json.dumps(dict(format="tifxyz", type="seg", uuid=name, scale=[1 / step, 1 / step])))
    return fp.load_patch(name, d)


@pytest.mark.parametrize("how", [dict(), dict(turn=37), dict(turn=-84), dict(turn=180), dict(mirror=True), dict(turn=20, mirror=True), dict(step=20.0),
                                 dict(step=5.0, turn=60)])
def test_a_turned_mirrored_or_coarser_patch_lands_on_one_upright_grid(tmp_path, how):
    a, b = patch(tmp_path, "a", (-7, 0), (-5, 5), turn=-12), patch(tmp_path, "b", (0.5, 7), (-5, 5), **how)
    c = fp.contact(a, b, UM)
    assert abs(c["gap_mm"] - 0.5) < 0.25 and c["length_mm"] > 5
    made = fp.prepare(a, b, c, shelf(a, b), MIDDLE, UM, tmp_path / "out")
    assert made["mirrored"] == how.get("mirror", False) and made["off_grid_mm"] < 0.05
    xyz = read_mesh(made["trace"])
    labels = label_nodes(xyz, find_pieces(made["pieces"]))
    assert (labels == 1).sum() > 2000 and (labels == 2).sum() > 2000
    i, j = np.nonzero((labels[1:, 1:] > 0) & (labels[:-1, 1:] > 0) & (labels[1:, :-1] > 0))
    row, col = xyz[i + 1, j + 1] - xyz[i, j + 1], xyz[i + 1, j + 1] - xyz[i + 1, j]
    assert np.all(row[:, 2] > 0.95 * np.linalg.norm(row, axis=1))  # rows climb
    inward = np.append(MIDDLE[0, 1:], 0) - xyz[i + 1, j + 1] * [1, 1, 0]
    assert np.all((np.cross(row, col) * inward).sum(-1) > 0)
    # across the hole the grid runs on at the same pace: nodes are where the sheet would have them
    for r in range(50, 100, 10):
        one, two = np.flatnonzero(labels[r] == 1), np.flatnonzero(labels[r] == 2)
        k, m = max(((p, q) for p in (one[0], one[-1]) for q in (two[0], two[-1])), key=lambda v: -abs(v[0] - v[1]))
        angle = [np.arctan2(xyz[r, q, 1] - 4000, xyz[r, q, 0] - 4000) for q in (k, m)]
        assert abs(abs(angle[1] - angle[0]) * RADIUS - abs(m - k) * 10) < 0.06 * MM


def test_a_patch_above_the_other_is_found_too(tmp_path):
    a, b = patch(tmp_path, "a", (-5, 5), (-7, 0), turn=5), patch(tmp_path, "b", (-4, 6), (1.0, 7), turn=-30)
    c = fp.contact(a, b, UM)
    assert abs(c["gap_mm"] - 1.0) < 0.25


def test_the_next_sheet_and_far_patches_do_not_face_each_other(tmp_path):
    a = patch(tmp_path, "a", (-6, 0), (-5, 5))
    assert fp.contact(a, patch(tmp_path, "under", (-5, -1), (-4, 4), radius=RADIUS - 15), UM) is None
    assert fp.contact(a, patch(tmp_path, "far", (2.5, 7), (-5, 5)), UM) is None


def test_patches_on_each_other_are_refused_as_an_overlap(tmp_path):
    a, b = patch(tmp_path, "a", (-6, 1), (-5, 5)), patch(tmp_path, "b", (0, 7), (-3, 7), turn=25)
    assert fp.overlap_cm2(a, b, UM) > fp.OVERLAP_CM2
    pairs = fp.find_pairs(shelf(a, b), UM, 1)
    assert all(q[3] for q in pairs)


def test_a_grid_that_is_not_flattened_is_refused(tmp_path):
    a = patch(tmp_path, "a", (-6, 0), (-5, 5))
    xyz = a.xyz.copy()
    far = np.cumsum(np.geomspace(0.05, 20, xyz.shape[1]))
    xyz[..., 0] = np.where(a.ok, 1000 + 8 * far, -1)
    xyz[..., 1] = np.where(a.ok, 1000, -1)
    for i, axis in enumerate("xyz"):
        tifffile.imwrite(tmp_path / f"a/{axis}.tif", xyz[..., i])
    with pytest.raises(ValueError, match="uneven"):
        fp.load_patch("a", tmp_path / "a")


def test_unequal_steps_along_rows_and_columns_are_measured(tmp_path):
    a, b = patch(tmp_path, "a", (-7, 0), (-5, 5), squash=1.5), patch(tmp_path, "b", (0.5, 7), (-5, 5), turn=90)
    assert a.step == pytest.approx((8, 12), rel=0.01)
    made = fp.prepare(a, b, fp.contact(a, b, UM), shelf(a, b), MIDDLE, UM, tmp_path / "out")
    assert made["off_grid_mm"] < 0.05


def test_the_middle_is_found_from_the_patches(tmp_path):
    ps = [patch(tmp_path, f"p{k}", (15 * k, 15 * k + 8), (-5, 5), radius=RADIUS - 100 * k, turn=30 * k) for k in range(5)]
    m = fp.scroll_middle(shelf(*ps))
    assert np.abs(m[:, 1:] - 4000).max() < 60


def test_an_answer_needs_other_sheets_to_compare_with():
    def row(decision, others):
        return dict(decision=decision, tests=[dict(candidates={"trace": [4, 5], **{f"s{k}": [0, 200] for k in range(others)}})])

    assert fp.answer(row("join", 3))[0] == "same sheet" and fp.answer(row("other sheet", 5))[0] == "other sheet"
    assert fp.answer(row("join", 2))[0] == "can't tell"
    for d in ("likely", "unsure", "unstable", "conflict"):
        assert fp.answer(row(d, 5))[0] == "can't tell"
    assert fp.answer(None)[0] == "can't tell"


SPACING, SHEETS = 16, 7


@pytest.fixture(scope="module")
def scroll(tmp_path_factory):
    """A scan of round sheets, each with its own fibres along and across, and patches on them from two sides of a gap."""
    root = tmp_path_factory.mktemp("scroll")
    rng = np.random.default_rng(1)
    wide, high = 1040, 700  # a patch needs about 3.8 mm behind its edge to be followed
    z0, y0 = 5000 - high // 2, 4000 - wide // 2  # even, so that both levels start at the same place
    x0 = int(4000 + RADIUS - SHEETS * SPACING - 60)
    x0 -= x0 % 2
    shape = np.array([high, wide, 4000 + int(RADIUS) + 40 - x0])
    y, x = np.meshgrid(np.arange(wide) + y0 - 4000, np.arange(shape[2]) + x0 - 4000, indexing="ij")
    r, turn = np.hypot(x, y), np.arctan2(y, x) * RADIUS
    sheets = []
    for k in range(SHEETS):
        up, along = (gaussian_filter1d(rng.standard_normal(1600), 2.5) for _ in range(2))
        off = r - (RADIUS - k * SPACING)
        sheets.append((off < 0, np.exp(-((off / 4.0) ** 4)), (up / up.std() * 18)[np.clip(turn + 800, 0, 1599).astype(int)], along / along.std() * 18))
    vol = np.empty(shape, np.uint8)
    for z in range(0, high, 20):  # a few slices at a time: the whole scan as decimals would take over 4 GB
        part = np.full((min(20, high - z), *shape[1:]), 10, np.float32)
        for inner, body, up, along in sheets:
            part += body[None] * (120 + np.where(inner, along[z : z + 20][:, None, None], up[None]))
        vol[z : z + 20] = np.clip(part + rng.normal(0, 6, part.shape), 1, 255).astype(np.uint8)
    for level in (0, 1):  # the strips are read from the level above the one that is named
        if level:
            vol = vol[: high // 2 * 2, : wide // 2 * 2, : shape[2] // 2 * 2].reshape(high // 2, 2, wide // 2, 2, -1, 2).mean((1, 3, 5)).astype(np.uint8)
        ch, corner = 64, np.array([z0, y0, x0]) // 2**level
        first = corner // ch  # only the chunks around the patches exist
        pad = corner - first * ch
        full = np.zeros(-(-(pad + vol.shape) // ch) * ch, np.uint8)
        full[tuple(slice(p, p + n) for p, n in zip(pad, vol.shape))] = vol
        d = root / f"scan/{level}"
        d.mkdir(parents=True)
        (d / ".zarray").write_text(json.dumps(dict(zarr_format=2, shape=[int(v) for v in first * ch + full.shape], chunks=[ch] * 3, dtype="|u1",
                                                   compressor=None, fill_value=0, order="C", filters=None, dimension_separator=".")))
        for i, j, k in np.ndindex(*(np.array(full.shape) // ch)):
            part = full[i * ch : (i + 1) * ch, j * ch : (j + 1) * ch, k * ch : (k + 1) * ch]
            (d / ".".join(str(v) for v in first + (i, j, k))).write_bytes(part.tobytes())
    (root / "middle.txt").write_text("5000 4000 4000\n")
    return root


def run(scroll, folder, tmp_path, *more):
    main(["patches", str(folder), "--ct", str(scroll / "scan/0"), "--voxel-um", str(UM), "--middle", str(scroll / "middle.txt"), "--out", str(tmp_path / "out"),
          "--workers", "3", *more])
    return json.loads((tmp_path / "out/report.json").read_text())


def test_from_a_folder_of_patches_to_answers_and_pictures(scroll, tmp_path, capsys):
    pytest.importorskip("PIL")
    folder = tmp_path / "in"
    for k in range(SHEETS):
        if k != 3:
            patch(folder, f"s{k}", (-4.6, 4.6), (-3, 3), radius=RADIUS - k * SPACING)
    patch(folder, "one", (-4.6, -0.15), (-3, 3), radius=RADIUS - 3 * SPACING, turn=30)
    patch(folder, "two", (0.15, 4.6), (-3, 3), radius=RADIUS - 3 * SPACING, turn=-50, mirror=True, step=12.0)
    patch(folder, "scrap", (10, 12), (-3, 3))
    (folder / "scrap/x.tif").write_bytes(b"not a picture")
    (folder / "scrap/meta.json").write_text('{"name": "two"}')  # left out here, but villa would take it in under this name
    (tmp_path / "pairs.txt").write_text("one two\ns0, s1\none nobody\n")
    report = run(scroll, folder, tmp_path, "--pairs", str(tmp_path / "pairs.txt"))
    others = {(r["a"], r["b"]): r for r in report["pairs"] if "two" not in (r["a"], r["b"])}
    assert set(others) == {("nobody", "one"), ("s0", "s1")} and all(r["answer"] == "can't tell" and r["why"] for r in others.values())
    row, = [r for r in report["pairs"] if "two" in (r["a"], r["b"])]
    assert row["answer"] == "same sheet", row["why"]
    assert {row["a"], row["b"]} == {"one", "two"}
    assert "scrap" in report["left_out"]
    assert (tmp_path / "out" / row["picture"]).stat().st_size > 10000
    made = json.loads((tmp_path / "out/same-sheet.json").read_text())["collections"].values()
    assert {c["name"] for c in made} <= {"one_two", "two_one"}
    assert made and "two would have the same name" in capsys.readouterr().out
    assert not (tmp_path / "out/work").exists()
    with open(tmp_path / "out/pairs.csv") as f:
        assert sorted(r["answer"] for r in csv.DictReader(f)) == ["can't tell", "can't tell", "same sheet"]


def test_a_patch_on_the_next_sheet_is_not_joined(scroll, tmp_path):
    folder = tmp_path / "in"
    for k in range(SHEETS):
        if k not in (3, 4):
            patch(folder, f"s{k}", (-4.6, 4.6), (-3, 3), radius=RADIUS - k * SPACING)
    patch(folder, "one", (-4.6, -0.25), (-3, 3), radius=RADIUS - 3 * SPACING, turn=30)
    patch(folder, "two", (0.25, 4.6), (-3, 3), radius=RADIUS - 4 * SPACING)
    patch(folder, "right", (-0.2, 4.6), (-3, 3), radius=RADIUS - 3 * SPACING)
    patch(folder, "before", (-4.6, 0.2), (-3, 3), radius=RADIUS - 4 * SPACING)
    report = run(scroll, folder, tmp_path, "--pair", "one", "two", "--no-pictures")
    row, = report["pairs"]
    assert row["answer"] == "other sheet", row["why"]
    assert not json.loads((tmp_path / "out/same-sheet.json").read_text())["collections"]


@pytest.mark.parametrize("scan, says", [("scan", "level"), ("scan/7", "no such scan"), ("scan/1", "next coarser")])
def test_a_wrong_scan_stops_the_run_at_once(scroll, tmp_path, scan, says):
    for name, along in dict(a=(-3, -0.2), b=(0.2, 3)).items():
        patch(tmp_path / "in", name, along, (-3, 3))
    with pytest.raises(SystemExit, match=says):
        main(["patches", str(tmp_path / "in"), "--ct", str(scroll / scan), "--voxel-um", str(UM), "--middle", str(scroll / "middle.txt"),
              "--out", str(tmp_path / "out")])


def test_the_quick_normals_equal_a_plane_fitted_node_by_node(tmp_path):
    a = patch(tmp_path, "a", (-3, 0), (-3, 3), turn=33, squash=1.4)
    for k in (*a.rim[::60], *range(0, len(a.points), 700)):
        i, j = a.nodes[k]
        near = np.flatnonzero((np.abs(a.nodes - (i, j)) <= 4).all(1))
        t = np.linalg.lstsq(np.c_[a.uv[near], np.ones(len(near))], a.points[near], rcond=None)[0]
        n = np.cross(t[0], t[1])
        assert np.isnan(a.normals[k]).any() or np.allclose(a.normals[k], n / np.linalg.norm(n), atol=1e-4)
    assert np.isfinite(a.normals[a.rim]).all(1).mean() > 0.95


def test_no_facing_pair_is_lost_by_the_first_quick_look(tmp_path):
    ps = [patch(tmp_path, f"p{k}", (5 * k, 5 * k + 5 - gap), (-3, 3), turn=20 * k) for k, gap in enumerate((0.2, 0.6, 1.0, 1.4, 2.5, 3))]
    found = {frozenset(q[:2]) for q in fp.find_pairs(shelf(*ps), UM, 2)}
    assert found == {frozenset((k, k + 1)) for k in range(4)}
    assert found == {frozenset(q[:2]) for q in fp.find_pairs(shelf(*ps), UM, 2, [(i, j) for i in range(6) for j in range(i)])}


def test_large_patches_do_not_pile_up_in_memory(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(fp, "load_patch", lambda name, path: SimpleNamespace(name=name, nodes=range(400 if name == "big" else 10)))
    names = ["big", *(f"p{i}" for i in range(30)), "big"]
    shelf = fp.Shelf(names, names, [[0] * 3] * 32, [[1] * 3] * 32, [1] * 32)
    shelf.KEEP = 500
    for k in range(32):
        assert shelf[k].name == names[k] and shelf[k] is shelf[k]
        assert sum(len(p.nodes) for p in shelf._held.values()) <= 500


def test_a_lower_cover_is_used_only_where_a_higher_one_fits_nowhere():
    from fiberjoin.pieces import facing

    clean = np.zeros((60, 40), int)
    clean[:28], clean[32:] = 1, 2
    ragged = clean.copy()
    ragged[2:28:3, ::4] = ragged[33::3, ::4] = 0  # one node in twelve is missing everywhere
    for labels, strict in ((clean, True), (ragged, False)):
        high, low = (facing(labels, 0.1, 1.0, 2.0, share) for share in (0.99, 0.9))
        assert bool(high) == strict and low
        assert low[1, 2, "below"][2] <= (high or low)[1, 2, "below"][2]


START = """import multiprocessing, sys
from fiberjoin.cli import main
if __name__ == "__main__":
    multiprocessing.set_start_method(sys.argv.pop(1))
    main()
"""


def with_each_start(tmp_path, command, report, ways=None):
    """Run a command once for every way Python can start workers here. The reports, without the times."""
    (tmp_path / "start.py").write_text(START)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(q for q in sys.path if q), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    out = {}
    for how in ways or multiprocessing.get_all_start_methods():
        to = tmp_path / ("again" if ways else how)
        to.mkdir()
        done = subprocess.run([sys.executable, str(tmp_path / "start.py"), how, *command(to)], cwd=to, env=env, capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, f"{how}: {done.stderr[-2000:]}"
        got = json.loads((to / report).read_text())
        for row in got["pairs"]:
            row.pop("seconds", None)
        out[how] = got["pairs"]
    assert "spawn" in out
    return list(out.values())


def test_pieces_runs_however_the_workers_start(scroll, tmp_path):
    for k in range(SHEETS):
        patch(tmp_path / "all", f"s{k}", (-4.6, 4.6), (-3, 3), radius=RADIUS - k * SPACING)
    whole = read_mesh(tmp_path / "all/s3")
    x = np.arctan2(whole[..., 1] - MIDDLE[0, 2], whole[..., 0] - MIDDLE[0, 1]) * RADIUS * UM / 1000
    for name, own in dict(one=x < -0.15, two=x > 0.15).items():
        d = tmp_path / "pieces" / name
        d.mkdir(parents=True)
        for i, axis in enumerate("xyz"):
            tifffile.imwrite(d / f"{axis}.tif", np.where(own, whole[..., i], -1).astype(np.float32))
    segments = [dict(name=f"s{k}", mesh=str(tmp_path / f"all/s{k}")) for k in range(SHEETS) if k != 3]

    def command(to):
        spec = dict(voxel_um=UM, ct=str(scroll / "scan/0"), surfaces=str(to / "surf"), follow_um=48, patches=True, segments=segments)
        (to / "list.json").write_text(json.dumps(spec))
        return ["pieces", str(to / "list.json"), "--trace", str(tmp_path / "all/s3"), "--pieces", str(tmp_path / "pieces"), "--points", str(to / "j.json"),
                "--report", str(to / "r.json"), "--work", str(to / "work"), "--workers", "2"]

    first, *others = with_each_start(tmp_path, command, "r.json")
    assert [r["decision"] for r in first] == ["join"] and all(o == first for o in others)
    # other tools read this report: fields may be added, not renamed or dropped
    report = json.loads((tmp_path / "spawn/r.json").read_text())
    assert {"pairs", "groups", "area_cm2", "hole_at_cut"} <= set(report)
    assert {"pieces", "decision", "tests", "tests_that_match"} <= set(first[0])
    assert {"source", "target", "side", "size", "edge", "centre", "gap_mm", "verdict", "winner", "confidence", "candidates", "strength", "from_extension_um",
            "from_trace_um", "same_place", "same", "touches"} <= {k for t in first[0]["tests"] for k in t}
    # with a surface volume at hand the first pool is skipped, and the second has to stand by itself
    ready = str(next(tmp_path.glob("*/work")))
    assert with_each_start(tmp_path, lambda to: [*command(to), "--volume", ready], "r.json", ["spawn"]) == [first]


def test_patches_runs_however_the_workers_start(scroll, tmp_path):
    folder = tmp_path / "in"
    for k in range(SHEETS):
        if k != 3:
            patch(folder, f"s{k}", (-4.6, 4.6), (-3, 3), radius=RADIUS - k * SPACING)
    patch(folder, "one", (-4.6, -0.15), (-3, 3), radius=RADIUS - 3 * SPACING, turn=30)
    patch(folder, "two", (0.15, 4.6), (-3, 3), radius=RADIUS - 3 * SPACING)

    def command(to):
        return ["patches", str(folder), "--ct", str(scroll / "scan/0"), "--voxel-um", str(UM), "--middle", str(scroll / "middle.txt"), "--out", str(to / "out"),
                "--workers", "2", "--heights", "4000", "6000", "--most", "1"]

    first, *others = with_each_start(tmp_path, command, "out/report.json")
    assert "same sheet" in [r["answer"] for r in first] and all(o == first for o in others)


def test_a_mesh_that_goes_round_twice_reaches_a_new_process_whole(scroll, tmp_path):
    a = np.arange(0, 2.5 * 2 * np.pi, 0.05)
    z, r = np.arange(60)[:, None] * 20.0 + 200, 400 + 30 * a / (2 * np.pi)
    (tmp_path / "long").mkdir()
    for n, q in dict(x=1000 + r * np.cos(a), y=1000 + r * np.sin(a), z=np.broadcast_to(z, (60, len(a)))).items():
        tifffile.imwrite(tmp_path / f"long/{n}.tif", np.broadcast_to(q, (60, len(a))).astype(np.float32))
    s = RenderedSegment("long", str(tmp_path / "long"), 9.6, 1, str(scroll / "scan/0"), 1.0, None, tmp_path / "surf")
    here = s.xyz[30, 150].astype(float)
    t = pickle.loads(pickle.dumps(s))
    names = [q.name for q in s.turns(here, here, 80, own=(30, 150))]
    assert len(names) > 1 and names == [q.name for q in t.turns(here, here, 80, own=(30, 150))]
