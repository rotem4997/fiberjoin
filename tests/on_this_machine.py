"""Does fiberjoin run on this machine, and how much memory does it need? Runs the tests, then one small `pieces` and one small `patches` run on a made-up scan.

    pip install ".[test]" psutil
    python tests/on_this_machine.py

The memory is the most that the whole family of processes held at one time. Pages that processes share are counted more than once, so it is rather too high."""
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil
import tifffile

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import test_patches as made  # noqa: E402

LINES = []


def measured(what, command, good=lambda: True):
    start, most = time.time(), 0
    said = tempfile.TemporaryFile()
    run = subprocess.Popen([sys.executable, *command], cwd=HERE.parent, stdout=said, stderr=subprocess.STDOUT)
    family = psutil.Process(run.pid)
    while run.poll() is None:
        held = 0
        try:
            members = [family, *family.children(recursive=True)]
        except psutil.Error:
            members = []
        for p in members:
            try:
                held += p.memory_info().rss
            except psutil.Error:
                pass
        most = max(most, held)
        time.sleep(0.2)
    said.seek(0)
    text = said.read().decode("utf-8", "replace")
    print(text, flush=True)
    fine = run.returncode == 0 and good()
    LINES.append(f"| {what} | {'passed' if fine else '**FAILED**'} | {most / 1e6:.0f} MB | {time.time() - start:.0f} s |")
    print(LINES[-1], flush=True)
    if os.environ.get("GITHUB_ACTIONS"):  # shown on the page of the run, also to those who are not signed in
        more = "" if fine else "%0A" + "%0A".join(text.replace("%", "%25").splitlines()[-25:])
        print(f"::{'notice' if fine else 'error'}::{what}: {'passed' if fine else 'FAILED'}, {most / 1e6:.0f} MB, {time.time() - start:.0f} s{more}", flush=True)
    return fine


class Here:
    def __init__(self, path):
        self.path = path

    def mktemp(self, name):
        (self.path / name).mkdir()
        return self.path / name


def main():
    sys.stdout.reconfigure(errors="replace")  # a Windows console does not know every character
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = Path(d)
        make = made.scroll
        scroll = getattr(make, "__wrapped__", None) or make._get_wrapped_function()
        scan = scroll(Here(d))
        for k in range(made.SHEETS):
            made.patch(d / "all", f"s{k}", (-4.6, 4.6), (-3, 3), radius=made.RADIUS - k * made.SPACING)
            if k != 3:
                made.patch(d / "in", f"s{k}", (-4.6, 4.6), (-3, 3), radius=made.RADIUS - k * made.SPACING)
        # sheet s3, once as two halves of one trace and once as two separate patches
        whole = made.read_mesh(d / "all/s3")
        x = np.arctan2(whole[..., 1] - 4000, whole[..., 0] - 4000) * made.RADIUS * made.UM / 1000
        for name, own in dict(one=x < -0.15, two=x > 0.15).items():
            (d / "pieces" / name).mkdir(parents=True)
            for i, axis in enumerate("xyz"):
                tifffile.imwrite(d / "pieces" / name / f"{axis}.tif", np.where(own, whole[..., i], -1).astype(np.float32))
        made.patch(d / "in", "one", (-4.6, -0.15), (-3, 3), radius=made.RADIUS - 3 * made.SPACING, turn=30)
        made.patch(d / "in", "two", (0.15, 4.6), (-3, 3), radius=made.RADIUS - 3 * made.SPACING, turn=-50, mirror=True, step=12.0)
        segments = [dict(name=f"s{k}", mesh=str(d / f"all/s{k}")) for k in range(made.SHEETS) if k != 3]
        (d / "list.json").write_text(json.dumps(dict(voxel_um=made.UM, ct=str(scan / "scan/0"), surfaces=str(d / "surf"), follow_um=48, patches=True, segments=segments)))
        run = ["-m", "fiberjoin.cli"]
        fine = [
            measured("test_fiberjoin.py", ["-m", "pytest", "-q", "tests/test_fiberjoin.py"]),
            measured("test_patches.py", ["-m", "pytest", "-q", "tests/test_patches.py"]),
            measured("small `pieces` run, 2 workers", [*run, "pieces", str(d / "list.json"), "--trace", str(d / "all/s3"), "--pieces", str(d / "pieces"), "--points",
                     str(d / "j.json"), "--report", str(d / "r.json"), "--work", str(d / "work"), "--workers", "2"],
                     lambda: [r["decision"] for r in json.loads((d / "r.json").read_text())["pairs"]] == ["join"]),
            measured("small `patches` run, 2 workers", [*run, "patches", str(d / "in"), "--ct", str(scan / "scan/0"), "--voxel-um", str(made.UM), "--middle",
                     str(scan / "middle.txt"), "--out", str(d / "out"), "--workers", "2"],
                     lambda: "same sheet" in [r["answer"] for r in json.loads((d / "out/report.json").read_text())["pairs"]]),
        ]
    text = "\n".join([f"### {platform.platform()}, {platform.machine()}, Python {platform.python_version()}, {psutil.virtual_memory().total / 1e9:.0f} GB", "",
                      "| what | result | most memory | time |", "|---|---|---|---|", *LINES, ""])
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0 if all(fine) else 1


if __name__ == "__main__":
    sys.exit(main())
