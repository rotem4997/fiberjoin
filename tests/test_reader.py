import json
import sys
from pathlib import Path

import pytest

import fiberjoin
from fiberjoin import reader
from fiberjoin.cli import main
from test_fiberjoin import vertical  # noqa: F401

HERE = Path(fiberjoin.__file__).parent
AT = ["match", "LIST", "--source", "s3", "--side", "below", "--edge", "350", "--centre", "800", "--gap", "2", "--include-source"]


def listed(tmp_path, segments):
    f = tmp_path / "list.json"
    f.write_text(json.dumps(dict(voxel_um=9.6, level=1, segments=segments)))
    return [str(f) if a == "LIST" else a for a in AT]


def test_without_pytorch_it_says_so_at_once(vertical, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(SystemExit, match="needs PyTorch.*pip install torch"):
        main([*listed(tmp_path, vertical), "--reader", "plymatch"])


def test_the_answer_of_match_stays_and_the_reader_never_decides(vertical, tmp_path, monkeypatch, capsys):  # noqa: F811
    run = listed(tmp_path, vertical)
    main(run)
    plain = json.loads(capsys.readouterr().out)
    monkeypatch.setattr(reader, "ready", lambda: None)
    main([*run, "--reader", "plymatch"])
    said = capsys.readouterr()
    asked = json.loads(said.out)
    second = asked.pop("reader")
    assert asked == plain
    assert second["ranking"] is None and second["decides"] is False and "scan to be followed" in second["why"]  # no scan in this list
    assert second["by"] == "Carl Lange" and second["licence"] == "MIT" and "not asked" in said.err


def test_a_network_is_not_asked_about_the_scroll_it_learned_from():
    at = lambda s: dict(ct=f"s3://vesuvius-challenge-open-data/{s}/volumes/x.zarr/0", segments=[])
    assert reader.networks_for(at("PHerc0172")) == ("139",)
    assert reader.networks_for(at("PHerc0139")) == ("172",)
    assert reader.networks_for(at("PHerc1667")) == reader.networks_for(at("PHerc1720")) == ("139", "172")
    assert reader.networks_for(at("PHerc0172"), "both") == ("139", "172") and reader.networks_for(at("PHerc0172"), "172") == ("172",)


def test_strips_can_be_drawn_from_the_scan_on_every_side(tmp_path):
    pytest.importorskip("torch")
    import numpy as np

    from fiberjoin.extend import CT
    from fiberjoin.segment import View

    class Sheet:
        pass

    scan = tmp_path / "scan"
    scan.mkdir()
    z, y, x = np.mgrid[:64, :128, :128]
    data = (40 + y + x // 2).astype(np.uint8)  # brighter with every row and column
    (scan / ".zarray").write_text(json.dumps(dict(shape=data.shape, chunks=[64, 128, 128], dtype="|u1", compressor=None, fill_value=0, order="C", filters=None)))
    (scan / "0.0.0").write_bytes(data.tobytes())
    n = np.arange(0, 128, 8, dtype=np.float32)
    row, col = np.meshgrid(n, n, indexing="ij")
    sheet = Sheet()
    vars(sheet).update(name="flat", shape=(28, 64, 64), per_node=4.0, px_mm=2 * 0.0094, voxel_um=9.4, spacing=8.0, xyz=np.stack([col, row, np.full_like(row, 32)], -1),
                            valid=np.ones(row.shape, bool))
    layers = reader.from_scan(CT(str(scan)), 9.4)
    for side in ("below", "above", "right", "left"):
        u, v = View(sheet, side).from_pixel(30, 30)
        out, layer_um = layers(sheet, side, 2 * u, 2 * v, 16, 24, True)
        middle = out[14].astype(float)
        away = np.diff(middle.mean(1)).mean()
        assert out.shape == (28, 16, 24) and layer_um == 9.4 and (middle > 0).all()
        assert away * (1 if side in ("below", "right") else -1) > 0.3  # u runs away from the edge


def test_the_licence_travels_with_the_copied_code():
    assert "Carl Lange" in (HERE / "_plymatch/LICENSE").read_text()
    assert sorted(f.name for f in (HERE / "_plymatch").glob("*.pt")) == ["trained-on-0139.pt", "trained-on-0172.pt"]


def test_the_networks_tell_the_same_strip_from_another():
    torch = pytest.importorskip("torch")
    from fiberjoin._plymatch.network import CONTEXT, trained

    noise = torch.Generator().manual_seed(0)
    one, two = (torch.nn.functional.avg_pool1d(torch.randn(12, 8, 640 + 2 * CONTEXT + 4, generator=noise), 5, 1)[None] * 2 for _ in range(2))
    with torch.inference_mode():
        for net in trained():
            a, b = (net.pattern(x, True)[0] for x in (one, two))
            edge = CONTEXT // 2
            assert net.agreement(a[:, edge:-edge], a[:, edge - 8 : 8 - edge]) > net.agreement(a[:, edge:-edge], b[:, edge - 8 : 8 - edge])


def test_both_readers_must_name_the_same_sheet():
    near, far = [dict(probability=0.6), dict(probability=0.1)], [dict(probability=0.05), dict(probability=0.02)]
    assert reader.agreed(["a", "b"], [0.9, 0.05], near) == "a"
    assert reader.agreed(["a", "b"], [0.7, 0.05], near) is None  # plymatch is not sure
    assert reader.agreed(["a", "b"], [0.05, 0.9], near) is None  # it names the other one
    assert reader.agreed(["a", "b"], [0.9, 0.05], far) is None  # we would say none of these


def test_the_fibres_must_fit_at_the_mesh_itself():
    assert reader.at_its_mesh([1.0, 8.0, 10.0, 7.0, 2.0])
    assert reader.at_its_mesh([1.0, 8.0, 7.0, 10.0, 2.0])  # somewhat better beside it: meshes are not exact
    assert not reader.at_its_mesh([9.0, 5.0, 3.0, 1.0, 0.0])  # the fibres lie in front of it
