"""Gaps where the mesh, or the papyrus, is missing between two pieces."""
import numpy as np
import pytest

from fiberjoin.extend import hollow_share
from fiberjoin.pieces import HOLE_GAP_MM, NODES_MM, across, facing, strip_places


def torn(rows=80, cols=60, low=38, high=43):
    labels = np.zeros((rows, cols), int)
    labels[:low], labels[high:] = 1, 2
    return labels, labels > 0


@pytest.mark.parametrize("side, turn", [("below", lambda a: a), ("right", lambda a: a.T)])
def test_strips_start_behind_the_rims_of_a_hole(side, turn):
    labels, mesh = torn()
    old = facing(turn(labels), 0.19, 2.0, 6.0)[1, 2, side]
    new = facing(turn(labels), 0.19, 2.0, 6.0, mesh=turn(mesh))[1, 2, side]
    assert old[2] <= 2  # the old strips reach into the hole from both sides
    assert new[0] - 37 + 42 - (new[0] + new[2]) <= 2 and new[2] >= 3  # at most one row of eleven without mesh, on either side
    assert across(turn(mesh), new, side, 32) >= 0.5 and across(np.ones_like(turn(mesh)), new, side, 32) == 0


def test_with_mesh_everywhere_the_places_do_not_change():
    labels, _ = torn(low=38, high=41)
    assert strip_places(labels, 0.19, 1.0, 3.0) == strip_places(labels, 0.19, 1.0, 3.0, mesh=np.ones_like(labels, bool))


def test_a_hole_wider_than_the_reach_is_no_pair():
    wide = int(HOLE_GAP_MM / 0.19) + 4
    labels, mesh = torn(rows=100, low=38, high=38 + wide)
    assert not facing(labels, 0.19, 1.0, 3.0, mesh=mesh)


class Flat:
    """A scan with one bright sheet at z = 50, and nothing at all beyond `empty`."""

    def __init__(self, empty, dark=40.0):
        self.empty, self.dark = empty, dark

    def sample(self, x):
        return np.where((np.abs(x[..., 2] - 50) <= 2) & ~self.empty(x), 120.0, self.dark)


def test_papyrus_in_the_gap_is_seen():
    r, c = np.mgrid[0:60, 0:40]
    sheet = np.stack([c * 5.0 + 10, r * 5.0 + 10, np.full(r.shape, 50.0)], -1)
    known, bare = r < 20, (r >= 20) & (r < 40)
    assert hollow_share(sheet, known, bare, Flat(lambda x: np.zeros(x.shape[:-1], bool))) == 0
    assert hollow_share(sheet, known, bare, Flat(lambda x: x[..., 1] >= 107)) == 1
    assert 0.4 < hollow_share(sheet, known, bare, Flat(lambda x: x[..., 1] >= 160)) < 0.6
    assert hollow_share(sheet, known, np.zeros_like(bare), Flat(lambda x: x[..., 1] > 0)) is None  # the pieces meet
    assert hollow_share(sheet, known, (r == 20) & (c < 4), Flat(lambda x: x[..., 1] < 0)) == 1  # too little to measure


def test_a_rim_is_carried_on_along_the_sheet_and_never_past_the_middle():
    from fiberjoin.extend import grow_rims

    r, c = np.mgrid[0:60, 0:30]
    xyz = np.stack([c * 20.0 + 10, r * 20.0 + 10, np.full(r.shape, 50.0)], -1)
    labels = np.zeros(r.shape, int)
    labels[:28], labels[32:] = 1, 2
    torn_mesh = np.where((labels > 0)[..., None], xyz, 0)
    scan = Flat(lambda x: np.zeros(x.shape[:-1], bool))
    scan.scale, scan.voxel_mm = 1.0, 0.0094
    out = grow_rims(torn_mesh, labels, 20.0, scan, 1)
    new = (out > 0).all(-1) & (labels == 0)
    assert new[[28, 31]].mean() > 0.8 and not new[29:31].any()
    assert np.abs(out[new] - xyz[new]).max() < 4  # voxels, a fifth of the distance between nodes
    assert (out[labels > 0] == xyz[labels > 0]).all()


@pytest.mark.parametrize("turn", [lambda a: a, lambda a: a.T])
def test_the_width_of_a_hole(turn):
    from fiberjoin.pieces import hole_width

    labels, mesh = torn(low=38, high=43)
    assert hole_width(turn(labels), turn(mesh), 1, 2, 0.19) == pytest.approx(5 * 0.19)
    assert hole_width(turn(labels), np.ones_like(turn(mesh)), 1, 2, 0.19) == 0


def test_a_piece_that_leaves_its_sheet_before_the_cut():
    from fiberjoin.pieces import glides
    assert glides([("a", "below", 5.0), ("b", "above", -60.0)]) > 30 > glides([("a", "below", 5.0), ("b", "above", -8.0)])
    assert glides([("a", "below", None)]) is None and glides([]) is None


class Layers:
    """A scan of flat layers, 130 um apart, at half the size of 10 um voxels."""

    def sample(self, xyz):
        z = ((xyz[..., 2] + 0.5) * 2 - 0.5) * 10
        return (100 + 80 * np.cos(2 * np.pi * z / 130)).astype(np.float32)


@pytest.mark.parametrize("turn", [lambda a: a, lambda a: a.swapaxes(0, 1)])
def test_layers_climb_against_a_piece_that_glides(turn):
    from fiberjoin.lean import lean
    from fiberjoin.pieces import GLIDES_UM, may_glide
    rows, cols = np.mgrid[:80, :60]
    mesh = np.stack([100 + cols * 10.0, 100 + rows * 10.0, np.full(rows.shape, 130.0)], -1)  # nodes .1 mm apart
    one, two = rows < 38, rows > 43
    stays = lean(turn(mesh), turn(one), turn(two), 0.1, 10.0, Layers())
    mesh[..., 2] += 13 * np.clip((rows - 23) / 14, 0, 1)
    climbs = lean(turn(mesh), turn(one), turn(two), 0.1, 10.0, Layers())
    assert stays < 5 and 60 < climbs < 140
    assert may_glide(5.0, [stays, None]) < GLIDES_UM <= may_glide(5.0, [stays, climbs]) and may_glide(500.0, [None, None]) == 170


def test_three_measures_tell_one_sheet_from_two():
    from fiberjoin.lean import carried_on, climbs_between
    from fiberjoin.pieces import APART_UM, apart
    rows, cols = np.mgrid[:80, :60]
    mesh = np.stack([100 + cols * 10.0, 100 + rows * 10.0, np.full(rows.shape, 130.0)], -1)
    one, two = rows < 38, rows > 43
    found = [f(mesh, one, two, 0.1, 10.0, *x) for f, x in ((carried_on, ()), (climbs_between, (Layers(),)))]
    assert max(found) < 5 and apart(4.0, *found) < APART_UM
    mesh[two, 2] += 13  # the other piece lies on the next layer
    found = [f(mesh, one, two, 0.1, 10.0, *x) for f, x in ((carried_on, ()), (climbs_between, (Layers(),)))]
    assert min(found) > 60 and apart(120.0, *found) > APART_UM
    assert carried_on(mesh, rows < 38, rows > 37, 0.1, 10.0) is None  # they touch: there is no gap to carry the shape into
    assert apart(None, 10.0, None) > apart(10.0, 10.0, None) > apart(10.0, 10.0, 10.0)


def test_a_scan_without_a_half_size_is_said_and_a_failure_is_not_hidden(tmp_path, monkeypatch):
    from fiberjoin import pieces
    assert pieces._half_scan(str(tmp_path / "scan" / "0"), None) is False and pieces._half_scan("scan/full", None) is False

    def broken(*a):
        raise ConnectionError("no network")
    monkeypatch.setattr(pieces, "CT", broken)
    with pytest.raises(ConnectionError):
        pieces._half_scan("https://x/0", None)


@pytest.mark.parametrize("turn", [lambda a: a, lambda a: a.T])
def test_the_size_of_the_smaller_piece(turn):
    from fiberjoin.lean import size_at_the_cut
    one, two = np.zeros((2, 80, 60), bool)
    one[:38], two[44:64, 10:40] = True, True
    deep, area = size_at_the_cut(turn(one), turn(two), 0.1)
    assert 1.7 < deep < 2.0 and area == pytest.approx(6.0)


def test_the_three_measures_only_on_meshes_like_those_tested():
    usual = lambda mm: any(low <= mm <= high for low, high in NODES_MM)
    assert all(map(usual, (0.154, 0.1586, 0.1862, 0.1877))) and not any(map(usual, (0.048, 0.168, 0.2)))
    for low, high in NODES_MM:  # the widest strip is an odd number of nodes high in all of the range
        assert {round(2.0 / mm) % 2 for mm in (low, high)} == {1}
