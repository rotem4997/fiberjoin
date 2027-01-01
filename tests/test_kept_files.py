"""Kept files belong to one mesh, a scan is found by a Windows path, and the answers have a place before the work starts."""
import time
from concurrent.futures import ProcessPoolExecutor

import pytest
from test_patches import RADIUS, UM, patch, scroll  # noqa: F401

from fiberjoin import cli, pieces


def _ask(a):
    folder, gate, mesh = a
    while time.time() < gate:
        pass
    return str(pieces.kept_for(folder, dict(mesh=mesh))[0])


@pytest.mark.parametrize("before", ["nothing", "empty", "older version", "link"])
def test_commands_that_start_together_share_one_folder(tmp_path, before):
    with ProcessPoolExecutor(4) as pool:
        for i in range(15):
            f = tmp_path / f"kept{i}"
            if before == "link":
                (tmp_path / f"far{i}").mkdir()
                try:
                    f.symlink_to(tmp_path / f"far{i}", target_is_directory=True)
                except OSError:
                    pytest.skip("no links here")
            elif before != "nothing":
                f.mkdir()
            if before == "older version":
                (f / "0.0.0").write_text("old")
            got = set(pool.map(_ask, [(str(f), time.time() + .02, "a")] * 4))
            assert len(got) == 1 and (got == {str(f)}) == (before != "older version")
            assert pieces.kept_for(f, dict(mesh="b"))[0] != f
    assert not [p for p in tmp_path.rglob("*") if p.name.count(".") > 1 and p.name != "0.0.0"]  # nothing half made is left


def test_a_corrected_mesh_is_not_read_from_the_old_files(scroll, tmp_path):  # noqa: F811
    ct = str(scroll / "scan/0")
    mesh = tmp_path / "mine"
    patch(tmp_path, "mine", (-4.6, 4.6), (-3, 3))
    make = lambda folder: pieces.RenderedSegment("mine", str(mesh), UM, 1, ct, 1.0, None, tmp_path / folder)
    first = make("kept")
    before = first.window(300, 300, 64, 64).copy()
    assert make("kept").folder == first.folder  # the same again is kept
    patch(tmp_path / "new", "mine", (-4.6, 4.6), (-3, 3), radius=RADIUS - 7)
    mesh = tmp_path / "new/mine"
    after = make("kept").window(300, 300, 64, 64)
    assert (after == make("clean").window(300, 300, 64, 64)).all() and (after != before).any()


@pytest.mark.parametrize("path", ["none/there/j.json", "file/j.json"])
def test_the_place_for_the_answers_is_tried_first(tmp_path, path):
    (tmp_path / "file").write_text("")
    if path.startswith("file"):
        with pytest.raises(OSError):
            cli.can_write(str(tmp_path / path))
    else:
        cli.can_write(None, str(tmp_path / path))
        assert (tmp_path / path).parent.is_dir() and not (tmp_path / path).exists()


def test_the_scan_at_half_size_is_found_by_a_windows_path(monkeypatch):
    from pathlib import PureWindowsPath

    from fiberjoin import segment
    monkeypatch.setattr(segment, "Path", PureWindowsPath)
    asked = []
    monkeypatch.setattr(pieces, "CT", lambda url, *a: asked.append(url))
    pieces._half_scan("C:\\data\\scan.zarr\\0", None)
    assert asked == ["C:/data/scan.zarr/1"]
