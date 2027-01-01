"""fiberjoin surface: one surface from joined patches, on made-up sheets whose shape is known."""
import json

import numpy as np
import pytest
import tifffile

from fiberjoin import surface
from fiberjoin.cli import main
from fiberjoin.patches import write_mesh
from fiberjoin.pieces import read_mesh

UM, STEP = 10.0, 10.0  # a node every .1 mm


def sheet(u, v, r=600.0):
    """A rolled sheet: v runs round it, u up it."""
    return np.stack([2000 + r * np.cos(v / r), 2000 + r * np.sin(v / r), 1000 + u], -1)


def patch(path, u0, u1, v0, v1, turn=0.0, mirror=False, step=STEP, r=600.0):
    c = np.array([(u0 + u1) / 2, (v0 + v1) / 2])
    n = int(np.hypot(u1 - u0, v1 - v0) / step / 2) + 2
    g = np.stack(np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1), indexing="ij"), -1) * step
    way = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]) @ np.diag([1, -1 if mirror else 1])
    q = g @ way.T + c
    x = sheet(q[..., 0], q[..., 1], r)
    x[(q[..., 0] < u0) | (q[..., 0] > u1) | (q[..., 1] < v0) | (q[..., 1] > v1)] = np.nan
    return write_mesh(path, x, step)


def off(xyz, r=600.0):
    return np.abs(np.hypot(xyz[..., 0] - 2000, xyz[..., 1] - 2000) - r) * UM


def load(d):
    return read_mesh(d), tifffile.imread(d / "how.tif"), tifffile.imread(d / "patch.tif"), json.loads((d / "meta.json").read_text())


@pytest.mark.parametrize("turn,mirror,step", [(0, False, 10.0), (0.7, False, 10.0), (2.5, True, 10.0), (1.2, True, 8.0)])
def test_a_gap_is_filled_on_the_sheet(tmp_path, turn, mirror, step):
    patch(tmp_path / "p" / "a", 0, 600, 0, 400), patch(tmp_path / "p" / "b", 0, 600, 480, 800, turn, mirror, step)
    main(["surface", str(tmp_path / "p"), "--voxel-um", "10", "--pair", "a", "b", "--out", str(tmp_path / "o")])
    xyz, how, own, meta = load(tmp_path / "o" / "sheet_0000")
    assert set(np.unique(how)) == {0, 1, surface.REASONS["given"]}
    assert off(xyz[how > 0]).max() < 12
    assert abs(meta["area_cm2"] - 0.48) < 0.025  # 6 x 8 mm, with the gap
    assert how[how > 0].size > 0.93 * how[how.any(1)][:, how.any(0)].size
    assert set(np.unique(own[how == 1])) == {1, 2} and (own[how > 1] == 0).all()
    size = np.linalg.norm(np.diff(xyz, axis=1), axis=-1)[(how[:, 1:] > 0) & (how[:, :-1] > 0)]
    assert np.percentile(np.abs(size / STEP - 1), 99) < 0.2


def test_different_sheets_stay_apart_also_by_way_of_a_third(tmp_path):
    for n, v in (("a", 0), ("b", 340), ("c", 680)):
        patch(tmp_path / "p" / n, 0, 600, v, v + 300)
    (tmp_path / "pairs.csv").write_text("answer,a,b,why,decision\nsame sheet,a,b,,join\nsame sheet,b,c,,join\nother sheet,a,c,,other sheet\n")
    rows, joins = surface.surface_of_patches(tmp_path / "p", surface.read_answers(tmp_path / "pairs.csv"), UM, tmp_path / "o")
    assert [len(r["patches"]) for r in rows] == [2]
    assert sorted(j.state for j in joins) == ["refused", "used"]
    assert "different sheets" in next(j.why for j in joins if j.state == "refused")


def test_what_only_nearly_was_an_answer_is_not_used():
    rows = [("a", "b", "join", "can't tell", "only 2 other sheets near the gap: too few to compare with"), ("a", "c", "likely", "can't tell", "leans"),
            ("a", "d", "likely", "can't tell", "only 1 other sheets near the gap"), ("a", "e", "unsure", "can't tell", ""), ("a", "f", "join", None, "")]
    assert [(j.b, j.reason) for j in surface.sort_answers(rows)[0]] == [("f", "fibres")]
    assert [(j.b, j.reason) for j in surface.sort_answers(rows, likely=True)[0]] == [("c", "likely"), ("f", "fibres")]


def test_a_patch_that_lies_over_the_other_is_refused(tmp_path):
    patch(tmp_path / "p" / "a", 0, 600, 0, 400), patch(tmp_path / "p" / "b", 0, 600, 200, 700, r=612.0)
    rows, joins = surface.surface_of_patches(tmp_path / "p", [("a", "b", "given", None)], UM, tmp_path / "o")
    assert not rows and joins[0].state == "refused" and joins[0].why


def test_touching(tmp_path):
    patch(tmp_path / "p" / "a", 0, 600, 0, 400), patch(tmp_path / "p" / "b", 0, 600, 410, 800, 1.0)
    patch(tmp_path / "p" / "far", 0, 600, 900, 1200)
    rows, joins = surface.surface_of_patches(tmp_path / "p", [], UM, tmp_path / "o", touch=True)
    assert [set(r["patches"]) for r in rows] == [{"a", "b"}] and joins[0].reason == "touch"
    # an answer of the fibres goes before touching
    rows, joins = surface.surface_of_patches(tmp_path / "p", [("a", "b", "other sheet", "other sheet")], UM, tmp_path / "o2", touch=True)
    assert not rows


def test_a_ring_of_patches_closes(tmp_path):
    for k, (u, v) in enumerate([(0, 0), (0, 340), (340, 0), (340, 340)]):
        patch(tmp_path / "p" / f"p{k}", u, u + 300, v, v + 300, 0.4 * k, k == 2)
    rows, joins = surface.surface_of_patches(tmp_path / "p", [("p0", "p1", "given", None), ("p1", "p3", "given", None), ("p3", "p2", "given", None), ("p2", "p0", "given", None)], UM, tmp_path / "o")
    assert len(rows) == 1 and all(j.state == "used" for j in joins)
    xyz, how, _, _ = load(tmp_path / "o" / "sheet_0000")
    assert off(xyz[how > 0]).max() < 12


def test_pieces_of_a_trace_get_its_mesh_back_where_they_were_joined(tmp_path):
    u, v = np.meshgrid(np.arange(60) * STEP, np.arange(90) * STEP, indexing="ij")
    x = sheet(u, v)
    trace = x.copy()
    trace[20:30, 28:32] = np.nan  # a hole in the mesh at the first cut
    write_mesh(tmp_path / "trace", trace, STEP)
    for n, (a, b) in dict(one=(0, 28), two=(32, 58), three=(62, 90)).items():
        q = np.full_like(x, np.nan)
        q[:, a:b] = trace[:, a:b]
        write_mesh(tmp_path / "p" / n, q, STEP)
    (tmp_path / "r.json").write_text(json.dumps(dict(pairs=[dict(pieces=["one", "two"], decision="join"), dict(pieces=["three", "two"], decision="unsure")])))
    main(["surface", str(tmp_path / "p"), "--trace", str(tmp_path / "trace"), "--voxel-um", "10", "--answers", str(tmp_path / "r.json"), "--out", str(tmp_path / "o")])
    xyz, how, _, meta = load(tmp_path / "o" / "sheet_0000")
    assert how.shape == (60, 58) and (how > 0).all() and set(meta["patches"]) == {"one", "two"}
    assert (how[:, 28:32] == surface.REASONS["fibres"]).all() and (how[:, :28] == 1).all()
    assert np.abs(xyz - x[:, :58]).max() < 1.5
    assert not (tmp_path / "o" / "sheet_0001").exists()


def test_an_earlier_run_is_not_overwritten(tmp_path):
    patch(tmp_path / "p" / "a", 0, 600, 0, 400), patch(tmp_path / "p" / "b", 0, 600, 480, 800)
    surface.surface_of_patches(tmp_path / "p", [("a", "b", "given", None)], UM, tmp_path / "o")
    with pytest.raises(ValueError, match="earlier run"):
        surface.surface_of_patches(tmp_path / "p", [("a", "b", "given", None)], UM, tmp_path / "o")
