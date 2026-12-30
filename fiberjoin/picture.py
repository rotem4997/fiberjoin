"""One picture per pair: the papyrus on both sides of the gap laid flat, and a cut through the scan across the gap."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .extend import CT
from .pieces import read_mesh
from .segment import Segment

ONE, TWO, OTHER = (70, 160, 255), (255, 150, 40), (110, 220, 130)
COLOUR = {"same sheet": (90, 220, 120), "other sheet": (255, 100, 90), "can't tell": (230, 210, 90)}
SIZE, DEEP_MM, HALF_MM = 560, 0.7, 3.0


def _grey(a, ok):
    if not ok.any():
        return np.zeros((*a.shape, 3), np.uint8)
    low, high = np.percentile(a[ok], [2, 98])
    g = np.where(ok, np.clip((a - low) / (high - low + 1e-6), 0, 1) * 215 + 20, 0)
    return np.repeat(g[..., None], 3, -1).astype(np.uint8)


def _across(labels):
    """Middle of the gap, in nodes, and the way across it from piece 1 to piece 2."""
    from scipy.spatial import cKDTree

    p, q = np.argwhere(labels == 1), np.argwhere(labels == 2)
    d, k = cKDTree(q).query(p)
    mid = (np.array(labels.shape) - 1) / 2
    near = np.argsort(np.linalg.norm(p - mid, axis=1) + 3 * d)[:15]
    way = (q[k[near]] - p[near]).mean(0)
    return (p[near] + q[k[near]]).mean(0) / 2, way / (np.linalg.norm(way) + 1e-9)


def draw(work, row, use, path):
    from PIL import Image, ImageDraw, ImageFont

    work, um, mm = Path(work), use["voxel_um"], 1000 / use["voxel_um"]
    xyz = read_mesh(work / "trace")
    labels = sum((k + 1) * (read_mesh(work / "pieces" / row[n]) > 0).all(-1) for k, n in enumerate("ab"))
    step = 1 / json.loads((work / "trace/meta.json").read_text())["scale"][0]
    # the flat view: the layers around the surface
    seg = Segment("trace", str(work / "trace"), str(work / "trace.zarr"), um, use["level"], None)
    a = seg.window(0, 0, seg.shape[1], seg.shape[2])
    m = a.shape[0] // 2
    flat = a[m - 3 : m + 3].astype(np.float32).mean(0)
    node = [np.minimum((np.arange(n) / seg.per_node).astype(int), s - 1) for n, s in zip(flat.shape, labels.shape)]
    label = labels[np.ix_(*node)]
    view = _grey(flat, (flat > 0) & (label > 0))
    for k, colour in ((1, ONE), (2, TWO)):
        here = label == k
        view[here] = (0.86 * view[here] + 0.14 * np.array(colour)).astype(np.uint8)
    flat_view = Image.fromarray(view).resize((SIZE, SIZE), Image.LANCZOS)
    pen = ImageDraw.Draw(flat_view)
    # the cut: straight across the gap, along the mean normal there
    mid, way = _across(labels)
    ends = [(mid + s * way * HALF_MM * mm / step + 0.5) / np.array(labels.shape) * SIZE for s in (-1, 1)]
    pen.line([tuple(e[::-1]) for e in ends], fill=(255, 255, 255), width=1)
    i, j = np.nonzero((labels > 0) & (np.hypot(*(np.indices(labels.shape) - mid[:, None, None])) < 1.5 * mm / step))
    uv, p = (np.stack([i, j], -1) - mid) * step, xyz[i, j].astype(float)
    fit = np.linalg.lstsq(np.c_[uv, np.ones(len(uv))], p, rcond=None)[0]
    ahead, normal = way @ fit[:2], np.cross(fit[0], fit[1])
    ahead, normal, centre = ahead / np.linalg.norm(ahead), normal / np.linalg.norm(normal), fit[2]
    side = np.cross(ahead, normal)
    ct = CT(use["ct"], use["ct_scale"], use["cache"])
    lines = [(read_mesh(q), OTHER) for q in sorted((work / "rivals").iterdir())] if (work / "rivals").exists() else []
    lines += [(read_mesh(work / "pieces" / row[n]), c) for n, c in (("a", ONE), ("b", TWO))]

    def cut(half_mm, deep_mm):
        """The scan on that plane, bare and with the patches drawn in."""
        zoom = SIZE / (2 * half_mm * mm)
        r, deep = (np.arange(-v * mm, v * mm + 0.25, min(1.0, 2 / zoom)) for v in (half_mm, deep_mm))
        at = centre + r[None, :, None] * ahead + deep[:, None, None] * normal
        grey = ct.sample(at.reshape(-1, 3)).reshape(at.shape[:2])
        bare = Image.fromarray(_grey(grey, np.isfinite(grey) & (grey > 0))).resize((SIZE, int(2 * deep_mm * mm * zoom)), Image.LANCZOS)
        drawn = bare.copy()
        pen = ImageDraw.Draw(drawn)
        for mesh, colour in lines:
            ok = (mesh > 0).all(-1)
            w = mesh.astype(float) - centre
            x, y, off = w @ ahead, w @ normal, w @ side
            for one, two in (((slice(None, -1), slice(None)), (slice(1, None), slice(None))), ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
                hit = ok[one] & ok[two] & (off[one] * off[two] <= 0) & (np.abs(x[one]) < half_mm * mm) & (np.abs(y[one]) < deep_mm * mm)
                f = off[one][hit] / (off[one][hit] - off[two][hit] + 1e-12)
                for u, v in zip(x[one][hit] + f * (x[two] - x[one])[hit], y[one][hit] + f * (y[two] - y[one])[hit]):
                    u, v = (u + half_mm * mm) * zoom, (v + deep_mm * mm) * zoom
                    pen.ellipse([u - 1.5, v - 1.5, u + 1.5, v + 1.5], fill=colour)
        return bare, drawn

    cuts = [*cut(HALF_MM, DEEP_MM), cut(1.2, 0.58)[1]]
    font = ImageFont.load_default(17)
    small = ImageFont.load_default(13)
    page = Image.new("RGB", (2 * SIZE + 30, SIZE + 96), (24, 24, 26))
    pen = ImageDraw.Draw(page)
    pen.text((10, 8), row["answer"], fill=COLOUR[row["answer"]], font=font)
    pen.text((130, 11), row["why"], fill=(220, 220, 220), font=small)
    pen.text((10, 36), row["a"], fill=ONE, font=small)
    pen.text((10 + pen.textlength(row["a"] + "   ", font=small), 36), row["b"], fill=TWO, font=small)
    pen.text((10, 58), f"laid flat, {labels.shape[0] * step / mm:.0f} mm wide; white: the cut", fill=(170, 170, 170), font=small)
    pen.text((SIZE + 20, 58), f"the cut through the scan, {2 * HALF_MM:.0f} mm wide: bare, with the patches (green: others), and closer", fill=(170, 170, 170), font=small)
    page.paste(flat_view, (10, 82))
    top = 82
    for c in cuts:
        page.paste(c, (SIZE + 20, top))
        top += c.height + 9
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    page.save(path)
