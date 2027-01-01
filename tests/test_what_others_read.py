"""Other tools read our saved results and import some of our names. They stay where they are; new ones may be added.

files_others_read.json: every file under results/ and examples/ in the public 0.8.0, with its fields."""
import csv
import gzip
import json
from pathlib import Path

import pytest

from fiberjoin import Segment, core, extend, match, pieces, segment

ROOT = Path(__file__).parent.parent
FILES = json.loads((Path(__file__).parent / "files_others_read.json").read_text())


def fields(path):
    if path.suffix == ".csv":
        return set(next(csv.reader(path.read_text().splitlines())))
    if path.name.endswith(".jsonl.gz"):
        return set(json.loads(gzip.open(path, "rt").readline()))
    data = json.load(gzip.open(path, "rt") if path.suffix == ".gz" else open(path))
    return set(data) if isinstance(data, dict) else {k for row in data if isinstance(row, dict) for k in row}


@pytest.mark.parametrize("name", FILES)
def test_a_published_file_keeps_its_name_and_fields(name):
    assert (ROOT / name).is_file()
    if FILES[name]:
        assert set(FILES[name]) <= fields(ROOT / name)


def test_names_used_by_other_tools_exist():
    for module, names in ((match, ["match", "match_largest"]), (core, ["combine", "WEIGHTS", "MIN_CONFIDENCE", "Params"]), (extend, ["CT", "extend"]),
                          (segment, ["Segment", "View", "_read"]), (pieces, ["read_mesh", "rejoin", "RenderedSegment"])):
        for name in names:
            assert hasattr(module, name), f"{module.__name__}.{name}"
    assert Segment is segment.Segment


def test_fields_a_pieces_report_has_only_sometimes_keep_their_names():
    text = Path(pieces.__file__).read_text()
    for name in ("before_moving", "held_when_moved", "when_moved", "before_following_further", "off_the_trace_from_before_um", "starts_followed", "median_strength", "why", "error"):
        assert f'"{name}"' in text or f"{name}=" in text, name
