import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from scipy.ndimage import gaussian_filter1d

from fiberjoin import cli
from fiberjoin.cli import in_words, load_segments, main, pixel_of
from fiberjoin.core import (WEAK_FIBRES, Params, above_chance, chance_scales, combine, compare_scales, describe_scales, fit_weights, rank,
                             self_strength)
from fiberjoin.extend import CT, ROWS, _nodes_at, extend
from fiberjoin.match import match, match_largest, name_in_villa, names_in_villa, not_tied, point_collections
from fiberjoin.pieces import (ALONE_UM, LEAST_ROWS, NOT_ASKED, RenderedSegment, Renderer, after_following, decide, facing, find_pieces, groups, hole_between, holds, join_points,
                              label_nodes, node_spacing, point_file, off_from_before, off_where_asked, read_mesh, STAYS_UM, strip_places, together, widest)
from fiberjoin import segment
from fiberjoin.segment import SIDES, Segment, TooThin

H, W, NODE = 900, 1600, 10


def write_sheet(root, name, seed, z, axis):
    """A flat sheet whose fibres run along `axis`, with noise that differs everywhere."""
    rng = np.random.default_rng(seed)
    across = gaussian_filter1d(rng.standard_normal(H if axis == 1 else W), 2)
    across = across / across.std() * 12
    img = 120 + (across[:, None] if axis == 1 else across[None]) + rng.normal(0, 12, (H, W))
    vol = np.repeat(np.clip(img, 1, 255).astype(np.uint8)[None], 28, 0)
    d = root / name
    (d / "vol/1").mkdir(parents=True)
    (d / "vol/1/.zarray").write_text(json.dumps(dict(zarr_format=2, shape=[28, H, W], chunks=[28, 128, 128], dtype="|u1",
                                                     compressor=None, fill_value=0, order="C", filters=None, dimension_separator="/")))
    pad = np.zeros((28, -(-H // 128) * 128, -(-W // 128) * 128), np.uint8)
    pad[:, :H, :W] = vol
    for i in range(pad.shape[1] // 128):
        for j in range(pad.shape[2] // 128):
            f = d / f"vol/1/0/{i}/{j}"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(pad[:, i * 128 : i * 128 + 128, j * 128 : j * 128 + 128].tobytes())
    rows, cols = np.mgrid[0 : H // NODE, 0 : W // NODE].astype(np.float32) * 2 * NODE + 100
    (d / "mesh").mkdir()
    for n, a in dict(x=cols, y=rows, z=np.full_like(rows, z)).items():
        tifffile.imwrite(d / f"mesh/{n}.tif", a)
    return dict(name=name, mesh=str(d / "mesh"), volume=str(d / "vol"))


def sheets(root, axis):
    return [write_sheet(root, f"s{k}", k, 1000 + 20 * k, axis) for k in range(6)]


@pytest.fixture(scope="module")
def vertical(tmp_path_factory):
    return sheets(tmp_path_factory.mktemp("v"), 0)


@pytest.fixture(scope="module")
def horizontal(tmp_path_factory):
    return sheets(tmp_path_factory.mktemp("h"), 1)


def load(spec):
    return [Segment(s["name"], s["mesh"], s["volume"], 9.362) for s in spec]


SMALL = Params(width=14.0)


@pytest.mark.parametrize("side", SIDES)
def test_right_sheet_wins_on_every_side(side, vertical, horizontal):
    segs = load(horizontal if side in ("right", "left") else vertical)
    edge, centre = {"below": (350, 800), "above": (550, 800), "right": (700, 450), "left": (900, 450)}[side]
    r = match(segs[2], edge, centre, side, 2.0, segs, SMALL)
    assert r["order"][0] == "s2" and r["verdict"] == "match"
    # each link starts at the edge and lands about one gap further on, in the right direction
    k = 0 if side in ("right", "left") else 1
    step = np.array([b[k] - a[k] for a, b in r["links"]]) * 9.362 / 1000
    assert len(step) and np.all(np.sign(step) == (1 if side in ("below", "right") else -1))
    assert np.all(abs(abs(step) - 2.0) < 0.4)


def test_unsure_when_the_true_sheet_is_missing(vertical):
    segs = load(vertical)
    verdicts = [match(segs[k], 350, 800, "below", 2.0, segs[:k] + segs[k + 1 :], SMALL)["verdict"] for k in range(6)]
    assert verdicts.count("unsure") == 6


def test_winner_must_beat_chance_and_the_runner_up():
    chance = [0.08, 0.1, 0.12]
    assert rank({"a": 0.5, "b": 0.1}, chance)["verdict"] == "match"
    assert rank({"a": 0.5, "b": 0.49}, chance)["verdict"] == "unsure"
    assert rank({"a": 0.13, "b": 0.05}, chance)["verdict"] == "unsure"
    assert rank({}, [])["order"] == []


def test_points_hold_only_confident_links(vertical):
    segs = load(vertical)
    r = match(segs[1], 350, 800, "below", 2.0, segs, SMALL)
    doc = point_collections([r, {**r, "verdict": "unsure"}], scale=0.5)
    assert len(doc["collections"]) == len(r["links"]) > 0
    ids = [i for c in doc["collections"].values() for i in c["points"]]
    assert len(ids) == len(set(ids)) == 2 * len(r["links"])
    first = next(iter(doc["collections"]["0"]["points"].values()))
    assert first["p"] == pytest.approx([x / 2 for x in r["links"][0][0]])


def test_bad_place_is_reported(vertical):
    segs = load(vertical)
    with pytest.raises(ValueError):
        match(segs[0], 20, 800, "below", 2.0, segs, SMALL)


def test_command_line(vertical, tmp_path, capsys):
    cfg = tmp_path / "segments.json"
    cfg.write_text(json.dumps(dict(voxel_um=9.362, segments=vertical)))
    pts = tmp_path / "p.json"
    main(["match", str(cfg), "--source", "s3", "--side", "below", "--edge", "350", "--centre", "800", "--gap", "2",
          "--include-source", "--points", str(pts)])
    assert json.loads(capsys.readouterr().out)["order"][0] == "s3"
    assert json.loads(pts.read_text())["collections"]


class FlatScan:
    """A scan of the test sheets: a bright layer every 20 voxels in z."""

    scale = 1.0

    def sample(self, xyz):
        z = (xyz[..., 2] - 1000 + 10) % 20 - 10
        return (200 * np.exp(-((z / 3) ** 2))).astype(np.float32)


@pytest.mark.parametrize("side", SIDES)
def test_following_the_scan_lands_on_the_same_sheet(side, vertical):
    seg = load(vertical)[2]
    edge, centre = {"below": (350, 800), "above": (550, 800), "right": (700, 450), "left": (900, 450)}[side]
    followed, plate = extend(seg, edge, centre, side, 2.0, 12.0, FlatScan())
    assert np.abs(followed[:, 2] - 1040).max() < 2 and np.abs(plate[:, 2] - 1040).max() < 2
    k = 0 if side in ("right", "left") else 1
    moved = (np.median(followed[:, k]) - (100 + 2 * edge)) * 9.362 / 1000
    assert abs(moved * (1 if side in ("below", "right") else -1) - 2.0) < 0.4


def test_match_with_scan_and_without_the_true_sheet(vertical):
    segs = load(vertical)
    r = match(segs[2], 350, 800, "below", 2.0, segs, SMALL, ct=FlatScan())
    assert r["order"][0] == "s2" and r["verdict"] == "match" and r["confidence"] > 0.9
    r = match(segs[2], 350, 800, "below", 2.0, segs[:2] + segs[3:], SMALL, ct=FlatScan())
    assert r["verdict"] == "unsure" and r["none_of_these"] > 0.5


def test_scan_samples_match_the_array(tmp_path):
    data = np.random.default_rng(0).integers(0, 255, (20, 24, 28), np.uint8)
    (tmp_path / ".zarray").write_text(json.dumps(dict(shape=data.shape, chunks=[8, 8, 8], dtype="|u1", compressor=None,
                                                      fill_value=0, order="C", filters=None, dimension_separator=".")))
    pad = np.pad(data, ((0, 4), (0, 0), (0, 4)))
    for i, j, k in np.ndindex(3, 3, 4):
        (tmp_path / f"{i}.{j}.{k}").write_bytes(pad[i * 8 : i * 8 + 8, j * 8 : j * 8 + 8, k * 8 : k * 8 + 8].tobytes())
    got = CT(str(tmp_path)).sample(np.array([[5.0, 6, 7], [7.5, 7, 8], [3, 7.25, 15]]))
    want = [data[7, 6, 5], data[8, 7, 7:9].mean(), 0.75 * data[15, 7, 3] + 0.25 * data[15, 8, 3]]
    assert got == pytest.approx(want, abs=1e-3)


def test_both_kinds_of_evidence_count():
    p = combine([6, 0, 0], [20, 20, 200])
    assert p.argmax() == 0 and p.sum() == pytest.approx(1)
    assert combine([0, 0], [150, 150]).argmax() == 2  # none of these


def test_fitted_weights_have_the_right_sign():
    rng = np.random.default_rng(1)
    cases = []
    for _ in range(40):
        right = np.arange(6) == rng.integers(6)
        cases.append((rng.normal(0, 1, 6) + 4 * right, np.where(right, 20, 150) * rng.uniform(0.6, 1.6, 6), right))
    a, b, _ = fit_weights(cases)
    assert a > 0 and b > 0


def test_largest_strip_falls_back_to_a_smaller_one(vertical):
    segs = load(vertical)
    r = match_largest(segs[2], 350, 800, "below", 2.0, segs, ct=FlatScan())  # these sheets are only 30 mm wide
    assert r["strip_mm"] == [24.0, 3.0] and r["order"][0] == "s2"
    with pytest.raises(ValueError):
        match_largest(segs[0], 20, 800, "below", 2.0, segs, ct=FlatScan())


def test_facing_pieces_are_found_on_every_side():
    labels = np.zeros((60, 90), int)
    labels[:28, :40], labels[31:, :40], labels[:, 43:] = 1, 2, 3
    found = facing(labels, 0.19, 1.0, 3.0)
    assert found[1, 2, "below"][0] == 27 and 1 <= found[1, 2, "below"][2] <= 3  # up to 30% of a strip may miss its piece
    assert found[2, 1, "above"][0] == 31
    assert found[1, 3, "right"][0] == 39 and found[3, 1, "left"][0] == 43
    assert (1, 2, "right") not in found


def one(source, same=True, verdict="match", size="3x1", strength=0.0, own=20.0, near=55.0):
    return dict(source=source, target="b" if source == "a" else "a", size=size, verdict=verdict, same=same, same_place=[],
                side="below" if source == "a" else "above", candidates=dict(trace=[strength, own], w1=[0.0, near], w2=[0.5, 260.0]))


def test_two_sides_together_are_reported_apart():
    # one side is convincing and the other is not; averaged they are
    assert decide([one("a", strength=6), one("b", verdict="unsure", strength=2)]) == "likely"
    assert decide([one("a", strength=6), one("b", verdict="unsure", strength=2, size="6x2")]) == "unsure"
    assert decide([one("a", strength=6), one("b", verdict="unsure", strength=2), one("b", same=False)]) == "other sheet"
    assert decide([one("a", verdict="unsure"), one("b", verdict="unsure", strength=-3)]) == "unsure"


def test_a_change_of_sheet_is_not_likely():
    # the trace runs from w1 onto w2, so it lies with w2 seen from one side and with w1 seen from the other
    a = one("a", verdict="unsure") | dict(winner="trace", same_place=["w2"], candidates=dict(trace=[5.0, 50.0], w1=[5.0, 40.0], w2=[5.0, 50.0]))
    b = one("b", verdict="unsure") | dict(winner="trace", same_place=["w1"], candidates=dict(trace=[5.0, 50.0], w1=[5.0, 50.0], w2=[5.0, 40.0]))
    assert decide([a, b]) == "unsure"
    b = b | dict(same_place=["trace", "w2"], winner="w2", candidates=dict(trace=[4.0, 20.0], w1=[0.0, 150.0], w2=[4.0, 20.0]))
    a = a | dict(candidates=dict(trace=[4.0, 20.0], w1=[0.0, 150.0], w2=[4.0, 20.0]))
    assert decide([a, b]) in ("likely", "join")  # w2 is the same sheet as the trace all along


def test_pieces_join_only_when_both_sides_agree():
    assert decide([one("a"), one("b")]) == "join"
    assert decide([one("a"), one("b", verdict="unsure")]) == "unsure"
    assert decide([one("a"), one("b", size="6x2")]) == "unsure"
    assert decide([one("a"), one("b"), one("a", same=False, size="6x2")]) == "conflict"
    assert decide([one("a", same=False)]) == "other sheet"
    assert decide([dict(source="a", target="b", size="3x1", error="x")]) == "not testable"
    assert groups("abcd", [("a", "b"), ("b", "d")]) == [["a", "b", "d"]]


def test_a_link_holds_only_if_it_comes_out_as_strong_again():
    assert holds("join", ["join", "likely", "unsure", "conflict"]) == 1
    assert holds("likely", ["join", "likely", "unsure", "conflict"]) == 2


def test_cut_trace_from_folder_to_points(vertical, tmp_path):
    from pathlib import Path

    whole = np.stack([tifffile.imread(Path(vertical[2]["mesh"]) / f"{a}.tif") for a in "xyz"], -1)
    parts = dict(top=(slice(0, 44), slice(None)), low=(slice(46, None), slice(None)))
    for name, cut in parts.items():
        d = tmp_path / f"pieces/{name}.tifxyz"
        d.mkdir(parents=True)
        for k, a in enumerate("xyz"):
            tifffile.imwrite(d / f"{a}.tif", whole[cut][..., k])
    pieces = find_pieces(tmp_path / "pieces")
    labels = label_nodes(whole.astype(float), pieces)
    assert list(pieces) == ["low", "top"] and (labels[:44] == 2).all() and (labels[46:] == 1).all() and not labels[44:46].any()
    doc = point_file([("low", "top", join_points(whole.astype(float), labels, 1, 2, 0.19))])
    assert len(doc["collections"]) == 8
    for c in doc["collections"].values():
        low, top = (q["p"] for q in c["points"].values())
        assert low[1] > top[1] and low[0] == top[0]  # one point in each piece, straight across the cut
    with pytest.raises(ValueError):
        label_nodes(whole.astype(float) + [0, 0, 500], pieces)


def test_rendered_surface_volume_shows_the_sheet_in_the_middle():
    rows, cols = np.mgrid[0:14, 0:14].astype(float) * 20 + 100
    xyz = np.stack([cols, rows, np.full_like(rows, 300)], -1)

    class Scan:
        def sample(self, p):
            return 200 * np.exp(-(((p[..., 2] - 149.75) / 1.5) ** 2))  # z = 300, read one level coarser

    a = Renderer(xyz, 10, Scan(), 1.0).tile(0, 0)
    assert a.shape == (28, 128, 128) and set(a.mean((1, 2)).argsort()[-2:]) == {13, 14}


def test_reading_survives_a_short_server_failure(monkeypatch):
    class Answer:
        def __init__(self, code):
            self.status_code, self.content = code, b"ok"

        def raise_for_status(self):
            if self.status_code >= 400:
                raise segment.requests.HTTPError(str(self.status_code))

    monkeypatch.setattr(segment.time, "sleep", lambda s: None)
    answers = iter([503, 429, 200])
    monkeypatch.setattr(segment.requests.Session, "get", lambda *a, **k: Answer(next(answers)))
    assert segment._read("https://x", "0") == b"ok"
    monkeypatch.setattr(segment.requests.Session, "get", lambda *a, **k: Answer(503))
    with pytest.raises(segment.requests.HTTPError):
        segment._read("https://x", "0")


def strip_of_fibres(seed, contrast, rows=560, cols=1300, depth=28):
    rng = np.random.default_rng(seed)
    across = gaussian_filter1d(rng.standard_normal(cols), 2)
    img = 120 + across / across.std() * contrast + rng.normal(0, 12, (rows, cols))
    return np.repeat(np.clip(img, 1, 255).astype(np.uint8)[None], depth, 0)


def test_second_reading_knows_the_same_fibres_from_others():
    a, other = strip_of_fibres(1, 6), strip_of_fibres(2, 6)
    near = describe_scales(a[:, :160], True, 107, 0.0187)
    scores, chance = [], []
    for far in (a[:, 267:427], other[:, 267:427]):
        b = describe_scales(far, False, 107, 0.0187)
        scores.append(compare_scales(near, b, 0.0187))
        chance += chance_scales(near, b, 0.0187)
    same, different = above_chance(scores, chance)
    assert same > 4 and same > different + 3


def test_own_strength_tells_fibres_from_noise():
    weights = Params().vertical_weights
    assert self_strength(strip_of_fibres(3, 8), 160, 107, 0.0187, weights) > 3
    noise = [self_strength(strip_of_fibres(k, 0), 160, 107, 0.0187, weights) for k in range(4, 9)]
    assert np.median(noise) < WEAK_FIBRES
    assert self_strength(strip_of_fibres(3, 8)[:, :200], 160, 107, 0.0187, weights) is None  # too few rows


def test_the_scan_alone_joins_only_where_it_is_plain():
    def both(**k):
        return decide([one(p, verdict="unsure", **{"strength": 1.0, "near": 130.0, **k}) for p in "ab"])

    assert both() == "join"
    assert both(near=55.0) == "unsure"  # another wrap is too close: the scan may slip onto it
    assert both(own=45.0) == "unsure"  # the scan does not lead straight to the other piece
    assert both(strength=-3.0) == "unsure"  # the fibres speak against it
    assert decide([one("a", verdict="unsure", strength=1.0, near=130.0)]) == "unsure"  # one side only
    assert decide([one("a", verdict="unsure", strength=1.0, near=130.0), one("b", verdict="unsure", strength=1.0, near=130.0),
                   one("b", same=False, size="6x2")]) == "other sheet"


def test_no_join_where_the_listed_wraps_overlap():
    a, b = one("a"), one("b")
    assert decide([a | dict(same_place=["w1"]), b]) == "join"  # near, but not on it
    assert decide([a | dict(touches=["w1"]), b | dict(touches=["w1"])]) == "join"  # the published copy of the trace
    assert decide([a | dict(touches=["w1"]), b | dict(touches=["w2"])]) == "unsure"  # it changes wraps at the cut
    assert decide([a | dict(touches=["w1"]), b]) == "unsure"
    assert decide([a | dict(touches=["w1", "w2"]), b | dict(touches=["w1", "w2"])]) == "unsure"  # two wraps on one sheet


def test_no_join_where_the_scan_leads_off_the_trace():
    assert decide([one("a", own=49.0), one("b", own=49.0)]) == "join"
    assert decide([one("a", own=88.0, strength=3.5), one("b", own=20.0)]) == "unsure"
    assert decide([one("a", own=88.0, strength=3.5), one("a", own=20.0, size="2x1"), one("a", own=21.0, size="4x1.5"), one("b")]) == "join"  # one odd width


def spiral(folder, turns, rows=60, step=20.0):
    """A sheet wound round a scroll that leans, as tifxyz."""
    a = np.arange(0, turns * 2 * np.pi, step / 400)
    r = 400 + 30 * a / (2 * np.pi)
    z = np.arange(rows)[:, None] * step + 200
    planes = dict(x=1000 + r * np.cos(a) + z / 10, y=1000 + r * np.sin(a) - z / 20, z=np.broadcast_to(z, (rows, len(a))))
    folder.mkdir()
    for n, p in planes.items():
        tifffile.imwrite(folder / f"{n}.tif", p.astype(np.float32))
    return folder


def empty_scan(root):
    for level in "01":
        (root / level).mkdir(parents=True)
        (root / level / ".zarray").write_text(json.dumps(dict(zarr_format=2, shape=[256] * 3, chunks=[128] * 3, dtype="|u1",
            compressor=None, fill_value=7, order="C", filters=None, dimension_separator=".")))
    return str(root / "0")


def test_a_long_mesh_competes_turn_by_turn(tmp_path):
    ct = empty_scan(tmp_path / "scan.zarr")
    s = RenderedSegment("long", str(spiral(tmp_path / "long", 3.4)), 9.6, 1, ct, 1.0, None, tmp_path / "surf")
    col = int(1.5 * 2 * np.pi * 400 / 20)
    here = s.xyz[30, col].astype(float)
    turns = s.turns(here, here, 80, own=(30, col))
    assert len(turns) == 3 and turns[0].name == "long"
    assert [round(float(t.nearest(here)[0]) / 30) for t in turns] == [0, 1, 1]
    assert len({t.name for t in turns}) == 3
    # the two sides of a gap give the turns the same names
    other = s.xyz[30, col + 5].astype(float)
    assert {t.name for t in s.turns(other, here, 80, own=(30, col + 5))} == {t.name for t in turns}


def test_a_single_wrap_is_left_whole(tmp_path):
    ct = empty_scan(tmp_path / "scan.zarr")
    s = RenderedSegment("one", str(spiral(tmp_path / "one", 1.05)), 9.6, 1, ct, 1.0, None, tmp_path / "surf")
    assert s.turns(np.array([1400.0, 1000, 500]), np.array([1400.0, 1000, 500]), 80) == [s]


def test_segment_without_surface_volume_is_built_when_needed(tmp_path):
    ct = empty_scan(tmp_path / "scan.zarr")
    s = RenderedSegment("one", str(spiral(tmp_path / "one", 1.05)), 9.6, 1, ct, 1.0, None, tmp_path / "surf")
    assert not list((tmp_path / "surf/one/1").glob("0.*"))
    assert (s.window(200, 200, 20, 30) == 7).all()
    assert len(list((tmp_path / "surf/one/1").glob("0.*"))) == 1


def test_node_spacing_trusts_the_mesh_over_a_wrong_scale(tmp_path):
    d = spiral(tmp_path / "one", 1.05)
    (d / "meta.json").write_text(json.dumps(dict(scale=[0.1, 0.1])))
    assert 19 < node_spacing(read_mesh(d), d) < 23
    (d / "meta.json").write_text(json.dumps(dict(scale=[0.05, 0.05])))
    assert node_spacing(read_mesh(d), d) == 20


def test_overlapping_patches_do_not_stop_a_join_but_a_parting_one_does():
    a, b = one("a") | dict(touches=["p1", "p2"]), one("b") | dict(touches=["p2"])
    assert decide([a, b]) == "unsure" and decide([a, b], patches=True) == "join"
    a["from_trace_um"], b["from_trace_um"] = dict(trace=0.0, p1=5.0, p2=9.0), dict(trace=0.0, p1=900.0, p2=12.0)
    assert decide([a, b], patches=True) == "join"  # p1 simply ends
    b["from_trace_um"]["p1"] = 110.0
    assert decide([a, b], patches=True) == "unsure"  # p1 goes on, one sheet away


def test_a_fine_grid_reads_the_mesh_between_its_nodes():
    r, c = np.mgrid[0:6, 0:7].astype(float)
    xyz, valid = np.stack([c * 10, r * 10, r + c], -1), np.ones((6, 7), bool)
    valid[4, 4] = False
    p, ok = _nodes_at(xyz, valid, np.array([1.0, 2.5, 4.0]), np.array([0.5, 3.0, 3.5]))
    assert np.allclose(p[1, 0], [5, 25, 3]) and np.allclose(p[2, 1], [30, 40, 7])
    assert ok.tolist() == [[True] * 3, [True] * 3, [True, True, False]]


def test_a_link_needs_the_scan_to_stay_on_the_trace_from_both_pieces():
    def off(a, b):
        return off_from_before([("a", k, um) for k, um in zip((0.3, 0.5, 0.8), a)] + [("b", k, um) for k, um in zip((0.3, 0.5, 0.8), b)])

    assert abs(off((20, 20, 20), (30, 30, 30)) - 30) < 1e-6
    assert off((20, 20, 20), (30, 30, 90)) < STAYS_UM  # one bad start does not decide alone
    assert off((20, 20, 20), (95, 95, 95)) > STAYS_UM  # nor does one good piece
    assert off((20, 20, 20), (None, None, None)) > STAYS_UM  # not followed: do not join
    assert off_from_before([("a", 0.3, 10.0)]) > STAYS_UM and off_from_before([]) > STAYS_UM


def test_the_widest_strips_that_ran_from_both_pieces_are_used():
    ran = [dict(source="a", size="6x2", verdict="match"), dict(source="b", size="6x2"),
           *(dict(source=p, size=size, verdict="unsure") for p in "ab" for size in ("2x1", "3x1"))]
    assert widest(ran) == "3x1" and widest(ran[:2]) is None


def test_following_from_before_the_cut_takes_links_away_and_adds_likely_ones():
    assert after_following("join", STAYS_UM - 1, True) == "join" and after_following("likely", STAYS_UM + 1, True) == "unsure"
    for left_open in ("unsure", "unstable"):
        assert after_following(left_open, ALONE_UM - 1, True) == "likely"
        assert after_following(left_open, ALONE_UM + 1, True) == left_open
        assert after_following(left_open, ALONE_UM - 1, False) == left_open  # the listed wraps contradict each other
    for refused in ("other sheet", "conflict", "not testable"):
        assert after_following(refused, 1.0, True) == refused


def test_distance_beside_a_hole_or_rim_is_measured_from_the_nodes_that_exist(tmp_path):
    spec = write_sheet(tmp_path, "s", 0, 1000, 0)
    whole = Segment("s", spec["mesh"], spec["volume"], 9.362)
    for axis in "xyz":
        a = tifffile.imread(f"{spec['mesh']}/{axis}.tif")
        a[:, 80:84] = -1  # a gap of four columns
        tifffile.imwrite(f"{spec['mesh']}/{axis}.tif", a)
    holed = Segment("s", spec["mesh"], spec["volume"], 9.362)
    points = whole.xyz[10:60, [76, 78, 79, 84, 85, 87]].reshape(-1, 3) + [3, 0, 2]
    assert np.allclose(holed.distance(points), 2, atol=1e-3)


def test_a_start_without_enough_mesh_is_no_distance():
    led = [("a", 0.3, 10.0), ("b", 0.3, 20.0), ("a", 0.5, NOT_ASKED), ("b", 0.5, 12.0), ("a", 0.8, NOT_ASKED), ("b", 0.8, NOT_ASKED)]
    assert off_from_before(led) > off_where_asked(led) and 12 <= off_where_asked(led) <= 20
    assert off_where_asked([(p, 0.3, NOT_ASKED) for p in "ab"]) is None
    assert off_where_asked([("a", 0.3, None), ("b", 0.3, 5.0)]) > STAYS_UM  # followed and lost is not the same
    um = off_from_before(led)
    assert after_following("join", um, True, off_where_asked(led)) == "join" and after_following("join", um, True, None) == "unsure"
    assert after_following("unsure", um, True, off_where_asked(led)) == "unsure"  # no new link from half an answer
    between = (ALONE_UM + STAYS_UM) / 2
    assert after_following("join", between, True, between) == "join" and after_following("join", between, True, between, True) == "unsure"


def test_following_rests_on_the_rows_there_are():
    class Blank:
        scale, node_voxels = 1.0, 5

        def sample(self, xyz):
            return np.zeros(np.shape(xyz)[:-1], np.float32)

    def flat(n):
        i, j = np.mgrid[0:n, 0:40]
        return SimpleNamespace(xyz=np.stack([5.0 * j + 5, 5.0 * i + 5, np.full(i.shape, 50.0)], -1), valid=np.ones(i.shape, bool),
                               per_node=1, px_mm=0.05, spacing=5.0)

    for n, least, asked in ((ROWS, ROWS, True), (ROWS - 5, ROWS, False), (ROWS - 5, LEAST_ROWS, True), (LEAST_ROWS - 1, LEAST_ROWS, False)):
        call = lambda: extend(flat(n), n - 1, 20, "below", 0.2, 1.0, Blank(), least)
        if asked:
            led, _ = call()
            assert np.allclose(led[..., 2], 50, atol=1)
        else:
            with pytest.raises(ValueError, match="behind the edge"):
                call()


def thin_mesh(folder, rows=60, cols=80):
    """Points, but never two beside each other: the step of the grid cannot be measured."""
    folder.mkdir()
    keep = np.zeros((rows, cols), bool)
    keep[::2, ::2] = True
    r, c = np.mgrid[:rows, :cols] * 20.0 + 100
    for n, a in dict(x=c, y=r, z=np.full((rows, cols), 200.0)).items():
        tifffile.imwrite(folder / f"{n}.tif", np.where(keep, a, -1).astype(np.float32))
    return folder


def test_a_neighbour_too_thin_to_measure_is_left_out_and_named(tmp_path, monkeypatch, capsys):
    ct, thin = empty_scan(tmp_path / "scan.zarr"), thin_mesh(tmp_path / "thin")
    with pytest.raises(TooThin):
        RenderedSegment("thin", str(thin), 9.6, 1, ct, 1.0, None, tmp_path / "surf")
    good = str(spiral(tmp_path / "good", 1.05))
    spec = dict(voxel_um=9.6, ct=ct, surfaces=str(tmp_path / "surf"), segments=[dict(name="thin", mesh=str(thin)), dict(name="good", mesh=good)])
    listed = tmp_path / "list.json"
    listed.write_text(json.dumps(spec))
    out = []
    assert list(load_segments(listed, left_out=out)) == ["good"] and out == ["thin"]
    assert "thin is left out" in capsys.readouterr().err

    # the run goes on with the others, and its report says who was missing
    seen = []
    monkeypatch.setattr(cli, "rejoin", lambda trace, pieces, segs, *a: (seen.extend(s.name for s in segs), (dict(pairs=[], groups=[]), dict(join=[], likely=[])))[1])
    run = ["pieces", str(listed), "--trace", good, "--pieces", "p", "--points", str(tmp_path / "j.json"), "--report", str(tmp_path / "r.json")]
    main(run)
    assert seen == ["good"] and json.loads((tmp_path / "r.json").read_text())["left_out"] == ["thin"]
    listed.write_text(json.dumps({**spec, "segments": spec["segments"][1:]}))
    main(run)
    assert "left_out" not in json.loads((tmp_path / "r.json").read_text())


def test_a_ready_segment_too_thin_to_measure_is_left_out(vertical, tmp_path):
    thin = dict(vertical[0], name="thin", mesh=str(thin_mesh(tmp_path / "thin", H // NODE, W // NODE)))
    listed = tmp_path / "list.json"
    listed.write_text(json.dumps(dict(voxel_um=9.362, segments=[thin, vertical[1]])))
    assert list(load_segments(listed)) == [vertical[1]["name"]]


def test_a_strip_covered_by_exactly_the_share_asked_for_is_taken():
    labels = np.zeros((46, 30), int)
    labels[:22, 10:17], labels[24:, 10:17] = 1, 2  # 7 columns, for strips 10 wide: 70%
    found = facing(labels, 0.1, 1.0, 1.0)
    assert (1, 2, "below") in found and (2, 1, "above") in found
    assert strip_places(labels, 0.1, 1.0, 1.0) == found
    assert not strip_places(labels, 0.1, 1.0, 1.0, (0.99, 0.9))
    # several shares: the first that fits decides
    labels[:22, 5:25] = 1
    labels[24:, 5:25] = 2
    assert strip_places(labels, 0.1, 1.0, 1.0, (0.99, 0.9)) == facing(labels, 0.1, 1.0, 1.0, 0.99)


def test_a_place_can_be_given_as_a_row_and_column_of_the_mesh():
    valid = np.ones((90, 160), bool)
    valid[45:] = False
    seg = SimpleNamespace(name="mine", valid=valid, per_node=10.0)
    assert pixel_of(seg, "below", 44, 80) == (445, 805) and pixel_of(seg, "right", 44, 80) == (805, 445)
    for row, col, why in ((45, 80, "hole"), (90, 80, "outside"), (-1, 80, "outside")):
        with pytest.raises(SystemExit, match=why):
            pixel_of(seg, "below", row, col)


def test_match_wants_one_way_of_saying_where_the_gap_is(tmp_path):
    for place in ([], ["--edge", "5"], ["--node", "1", "2", "--edge", "5", "--centre", "5"]):
        with pytest.raises(SystemExit, match="say where the gap is"):
            main(["match", "list.json", "--source", "a", "--side", "below", "--gap", "1", *place])


def test_the_node_gives_the_same_answer_as_the_pixels(vertical, tmp_path, capsys):
    listed = tmp_path / "list.json"
    listed.write_text(json.dumps(dict(voxel_um=9.362, segments=vertical)))
    run = ["match", str(listed), "--source", vertical[0]["name"], "--side", "below", "--gap", "1", "--include-source"]
    main([*run, "--node", "44", "80"])
    by_node = capsys.readouterr()
    main([*run, "--edge", "445", "--centre", "805"])
    by_pixel = capsys.readouterr()
    assert by_node.out == by_pixel.out and "--edge 445 --centre 805" in by_node.err
    assert "fiberjoin: " in by_pixel.err


def test_the_sentence_says_match_only_for_a_match():
    r = dict(order=["b", "a"], verdict="match", confidence=0.93, same_place=[], none_of_these=0.02, extension="followed")
    assert in_words(r, "a").startswith("Match") and "far side" in in_words(r, "b")
    for change in (dict(verdict="unsure", confidence=0.5), dict(verdict="unsure", none_of_these=0.6), dict(confidence=None, verdict="unsure")):
        text = in_words({**r, **change}, "a")
        assert text.startswith("Unsure") and "Nothing is linked" in text
    assert in_words(dict(order=[]), "a").startswith("No listed segment")


def test_a_hole_at_the_cut_is_told_from_a_cut():
    labels = np.zeros((40, 40), int)
    labels[:18], labels[22:] = 1, 2
    whole, torn = np.ones((40, 40), bool), labels > 0
    for turn in (lambda v: v, lambda v: v.T):
        assert hole_between(turn(torn), turn(labels), 1, 2, 8) and hole_between(turn(torn), turn(labels), 2, 1, 8)
        assert not hole_between(turn(whole), turn(labels), 1, 2, 8)
    assert not hole_between(torn, labels, 1, 2, 2)  # too far apart to be a pair
    labels[18:22, :25] = 1  # they touch along more than half of the edge: a hole beside it does not separate them
    assert not hole_between(labels > 0, labels, 1, 2, 8)


def test_a_wrong_path_or_a_broken_list_is_said_plainly(tmp_path):
    listed = tmp_path / "list.json"
    run = ["match", str(listed), "--source", "a", "--side", "below", "--gap", "1", "--node", "1", "1"]
    with pytest.raises(SystemExit, match="fiberjoin: "):
        main(run)
    listed.write_text("{")
    with pytest.raises(SystemExit, match="not valid JSON"):
        main(run)
    listed.write_text(json.dumps(dict(voxel_um=9.362, ct="no/such/scan/0", segments=[dict(name="a", mesh=str(tmp_path / "none"))])))
    with pytest.raises(SystemExit, match="a: not found"):
        main(run)


def test_a_scan_is_split_from_its_level_also_on_windows(tmp_path):
    assert segment.split_level(str(tmp_path / "scan.zarr" / "2")) == ((tmp_path / "scan.zarr").as_posix(), 2)
    assert segment.split_level("https://x/scan.zarr/0/") == ("https://x/scan.zarr", 0)
    assert segment.split_level("scan.zarr/0/") == ("scan.zarr", 0)
    with pytest.raises(ValueError, match="must end with its level"):
        segment.split_level("scan.zarr")


def test_a_file_that_another_worker_is_reading_is_left_in_place(tmp_path, monkeypatch):
    done, mine = tmp_path / "0.0.0", tmp_path / "0.0.0.7"
    mine.write_bytes(b"new")

    def refuse(a, b):
        raise PermissionError(b)

    monkeypatch.setattr(segment.os, "replace", refuse)
    with pytest.raises(PermissionError):
        segment.put(mine, done)
    done.write_bytes(b"there")
    segment.put(mine, done)
    assert done.read_bytes() == b"there" and not mine.exists()


def test_points_name_the_two_surfaces_for_villa(tmp_path):
    """villa's object store ties a point collection to two surfaces by its name, and else to the largest surface near."""
    link = [("p1", "p2", [([1, 2, 3], [4, 5, 6]), ([1, 2, 4], [4, 5, 7])])]
    made = [list(point_file(link, folders={"p1": "mine"})["collections"].values()) for _ in range(2)]
    assert [c["name"] for c in made[0]] == ["between_surfaces__mine__p2"] * 2
    assert [c["metadata"]["pair"] for c in made[0]] == ["p1_p2_0", "p1_p2_1"]
    assert made[0][0]["uuid"] == made[1][0]["uuid"] != made[0][1]["uuid"]  # the same link again is the same link, another one is not
    alike = list(point_file(link, folders={"p1": None, "p2": "w"})["collections"].values())
    assert alike[0]["name"] == "p1_p2"
    assert made[0][0]["uuid"] != point_file(link, 2.0, {"p1": "mine"})["collections"]["0"]["uuid"]
    r = dict(verdict="match", source="w1", order=["w2"], links=[([1, 2, 3], [4, 5, 6])], margin=1.0)
    assert [c["name"] for c in point_collections([r], folders={"w2": "sheet"})["collections"].values()] == ["between_surfaces__w1__sheet"]
    (tmp_path / "a.b.tifxyz").mkdir()
    assert name_in_villa(tmp_path / "a.b.tifxyz") == name_in_villa(f"{tmp_path}/a.b.tifxyz/") == "a.b"
    for text, name in (('{"name": "named"}', "named"), ("not json", "a.b"), ("[]", "a.b"), ('{"name": null}', "a.b")):
        (tmp_path / "a.b.tifxyz/meta.json").write_text(text)
        assert name_in_villa(tmp_path / "a.b.tifxyz") == name
    # a name is of use only if no other surface has it, linked or not; two turns of one mesh are one surface
    folders = names_in_villa({"p1": "/x/w.1", "p2": "/x/v", "p3": "/y/w.2", "t": "/x/t", "t@2": "/x/t/"})
    assert folders == {"p1": None, "p2": "v", "p3": None, "t": "t", "t@2": "t"}
    assert "1 of 2" in not_tied([("p2", "p1"), ("p2", "t")], folders) and not_tied([("p2", "t"), ("t", "t@2")], folders) is None


@pytest.mark.parametrize("winner", ["s2", "s2@1", None])
def test_match_writes_its_points_whatever_the_answer(vertical, tmp_path, monkeypatch, winner):
    """Names are looked up only for a match, in the user's own cache, and a lost connection costs the name and not the links."""
    import fiberjoin.cli as cli

    asked = []

    def offline(base, name, cache=None):
        asked.append(cache)
        raise ConnectionError("offline")

    r = dict(verdict="match" if winner else "unsure", order=[winner] if winner else [], source="s3", links=[([1, 2, 3], [4, 5, 6])], margin=1.0, candidates=[], confidence=0.9)
    monkeypatch.setattr(cli, "match_largest", lambda *a, **k: r)
    monkeypatch.setattr(cli, "in_words", lambda *a: "")
    f = tmp_path / "list.json"
    f.write_text(json.dumps(dict(voxel_um=9.6, level=1, segments=vertical)))
    segs = cli.load_segments(f)
    monkeypatch.setattr(cli, "load_segments", lambda *a, **k: segs)
    f.write_text(json.dumps(dict(voxel_um=9.6, level=1, cache="~/there", segments=[{**s, "mesh": f"https://far/{s['name']}.tifxyz"} for s in vertical])))
    monkeypatch.setattr("fiberjoin.match._read", offline)
    cli.main(["match", str(f), "--source", "s3", "--side", "below", "--edge", "350", "--centre", "800", "--gap", "2", "--points", str(tmp_path / "o.json")])
    made = list(json.loads((tmp_path / "o.json").read_text())["collections"].values())
    assert [c["name"] for c in made] == (["between_surfaces__s3__s2"] if winner else [])
    assert [Path(f) for f in asked] == ([Path("~/there").expanduser()] * 2 if winner else [])
