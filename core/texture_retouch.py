"""Erase hand-written inventory marks (marker ink, paint) from a textured OBJ's atlas.

Marks are picked by a few seed boxes on the atlas pages; the region then grows over the 3D
surface (same side only, by normal) so a number split across UV charts is erased everywhere it
landed. Inside the region thin dark strokes (marker) and saturated yellow/red paint are detected,
then filled with a nearby patch of the same surface (shift-copy) whose seam is removed with a
harmonic (Poisson-membrane) correction, so the metal grain stays instead of a smooth smear.

    python -m core.texture_retouch erase <textured.obj> <spec.json>

spec.json: {"radius_mm": 6, "seeds": [{"page": 0, "box": [x0, y0, x1, y1]}, ...]}
Originals are kept next to each page as `<name>.pre_retouch_bak` (never overwritten).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None


# ---------------------------------------------------------------- mesh / atlas geometry
def obj_pages(obj_path: Path) -> list[Path]:
    """Texture page of each material, in `usemtl` order of first appearance."""
    obj_path = Path(obj_path)
    order: list[str] = []
    mtl = None
    with open(obj_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("mtllib "):
                mtl = line.split(maxsplit=1)[1].strip()
            elif line.startswith("usemtl "):
                n = line.split(maxsplit=1)[1].strip()
                if n not in order:
                    order.append(n)
    maps: dict[str, Path] = {}
    if mtl:
        cur = None
        for line in (obj_path.parent / mtl).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("newmtl "):
                cur = line.split(maxsplit=1)[1].strip()
            elif line.strip().startswith("map_Kd") and cur:
                maps[cur] = obj_path.parent / line.strip().split(maxsplit=1)[1].strip()
    return [maps[n] for n in order if n in maps]


def face_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def seed_faces(VT: np.ndarray, FT: np.ndarray, FM: np.ndarray, seeds: list[dict], size: int) -> np.ndarray:
    cen = VT[FT].mean(1)
    cx, cy = cen[:, 0] * size, (1.0 - cen[:, 1]) * size
    sel = np.zeros(len(FT), bool)
    for s in seeds:
        x0, y0, x1, y1 = s["box"]
        sel |= (FM == int(s["page"])) & (cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)
    return sel


def seed_points(V: np.ndarray, F: np.ndarray, seed: np.ndarray, max_points: int = 4000) -> list[list[float]]:
    """UV-independent form of a seed: [x, y, z, nx, ny, nz] samples of the seed faces (STL mm)."""
    idx = np.where(seed)[0]
    if len(idx) > max_points:
        idx = idx[np.linspace(0, len(idx) - 1, max_points).astype(int)]
    c = V[F[idx]].mean(1)
    n = face_normals(V, F[idx])
    return np.round(np.hstack([c, n]), 4).tolist()


def faces_near_points(V: np.ndarray, F: np.ndarray, pts: np.ndarray, tol_mm: float = 1.0, min_cos: float = 0.3) -> np.ndarray:
    cen = V[F].mean(1)
    nrm = face_normals(V, F)
    tree = cKDTree(pts[:, :3])
    lo, hi = pts[:, :3].min(0) - tol_mm, pts[:, :3].max(0) + tol_mm
    cand = np.where(np.all((cen >= lo) & (cen <= hi), axis=1))[0]
    d, j = tree.query(cen[cand], distance_upper_bound=tol_mm)
    ok = np.isfinite(d)
    cand, j = cand[ok], j[ok]
    same = np.einsum("ij,ij->i", nrm[cand], pts[j, 3:6]) > min_cos
    out = np.zeros(len(F), bool)
    out[cand[same]] = True
    return out


def grow_region(V: np.ndarray, F: np.ndarray, seed: np.ndarray, radius_mm: float, min_cos: float = 0.3) -> np.ndarray:
    """Faces within radius_mm (3D) of a seed face and facing the same way (not the other wall side)."""
    cen = V[F].mean(1)
    nrm = face_normals(V, F)
    sidx = np.where(seed)[0]
    if not len(sidx):
        return seed.copy()
    tree = cKDTree(cen[sidx])
    lo, hi = cen[sidx].min(0) - radius_mm, cen[sidx].max(0) + radius_mm
    cand = np.where(np.all((cen >= lo) & (cen <= hi), axis=1))[0]
    d, j = tree.query(cen[cand], distance_upper_bound=radius_mm)
    ok = np.isfinite(d)
    cand, j = cand[ok], j[ok]
    same_side = np.einsum("ij,ij->i", nrm[cand], nrm[sidx[j]]) > min_cos
    out = seed.copy()
    out[cand[same_side]] = True
    return out


def rasterize(VT: np.ndarray, FT: np.ndarray, FM: np.ndarray, faces: np.ndarray, page: int, size: int) -> np.ndarray:
    img = Image.new("L", (size, size), 0)
    dr = ImageDraw.Draw(img)
    for f in np.where(faces & (FM == page))[0]:
        uv = VT[FT[f]]
        dr.polygon([(float(u * size), float((1.0 - v) * size)) for u, v in uv], fill=255, outline=255)
    return np.asarray(img) > 0


# ---------------------------------------------------------------- mark detection
def _bg_median(a: np.ndarray, size: int, f: int = 6) -> np.ndarray:
    """Large-window median (local background), computed at 1/f resolution and upsampled."""
    small = a[::f, ::f]
    m = ndimage.median_filter(small, size=max(3, size // f | 1))
    up = np.repeat(np.repeat(m, f, axis=0), f, axis=1)[: a.shape[0], : a.shape[1]]
    return ndimage.uniform_filter(up, size=f)


def _rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = rgb.astype(np.float32) / 255.0
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn + 1e-6
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-6), 0)
    return h, s, mx


def detect_marks(rgb: np.ndarray, region: np.ndarray, stroke_px: int = 24, dark_delta: float = 18.0) -> np.ndarray:
    """Thin dark strokes (marker) + saturated yellow/orange/red paint inside `region`."""
    out = np.zeros(region.shape, bool)
    lab, _ = ndimage.label(ndimage.binary_dilation(region, iterations=stroke_px))
    for sl in ndimage.find_objects(lab):
        if sl is None:
            continue
        out[sl] |= _detect_marks_crop(rgb[sl], region[sl], stroke_px, dark_delta)
    return out


def _detect_marks_crop(rgb: np.ndarray, region: np.ndarray, stroke_px: int, dark_delta: float) -> np.ndarray:
    L = rgb.astype(np.float32).mean(-1)
    # black-hat: a closing with a disc wider than the stroke fills strokes but not big patina blobs
    r = max(3, stroke_px // 2 + 4)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = (xx * xx + yy * yy) <= r * r
    closed = ndimage.grey_closing(L, footprint=disc)
    dark = (closed - L) > dark_delta
    h, s, v = _rgb_to_hsv(rgb)
    # paint: clearly more saturated than the greyish metal around (yellow / orange / red hues)
    s_bg = _bg_median(s, 4 * r + 1)
    paint = (s > np.maximum(0.25, s_bg + 0.12)) & (v > 0.3) & ((h < 70) | (h > 330))
    m = (dark | paint) & region
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
        m = np.isin(lab, 1 + np.where(sizes >= 40)[0])
    return ndimage.binary_dilation(m, iterations=5)


# ---------------------------------------------------------------- fill
def _membrane(diff_boundary: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Harmonic interpolation inside `hole` of values given on its outer ring (diff_boundary, HxWxC)."""
    H, W = hole.shape
    idx = -np.ones((H, W), np.int64)
    ys, xs = np.nonzero(hole)
    n = len(ys)
    idx[ys, xs] = np.arange(n)
    rows, cols, vals = [np.arange(n)], [np.arange(n)], [np.full(n, 4.0)]
    C = diff_boundary.shape[2]
    rhs = np.zeros((n, C), np.float64)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ny, nx = np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)
        inside = idx[ny, nx] >= 0
        rows.append(np.arange(n)[inside]); cols.append(idx[ny, nx][inside]); vals.append(-np.ones(inside.sum()))
        rhs[~inside] += diff_boundary[ny[~inside], nx[~inside]]
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    sol = np.stack([spsolve(A, rhs[:, c]) for c in range(C)], 1)
    out = np.zeros(hole.shape + (C,), np.float64)
    out[ys, xs] = sol
    return out


def _nearby_grain(rgb: np.ndarray, source_ok: np.ndarray, win: tuple, hole: np.ndarray, max_shift: int) -> np.ndarray:
    """High-pass texture of the closest shifted window whose hole footprint is all clean texels."""
    y0, y1, x0, x1 = win
    h, w = hole.shape
    step = max(8, min(h, w) // 4)
    cands = sorted(
        ((dy, dx) for dy in range(-max_shift, max_shift + 1, step) for dx in range(-max_shift, max_shift + 1, step)),
        key=lambda d: d[0] * d[0] + d[1] * d[1],
    )
    for dy, dx in cands:
        sy0, sx0 = y0 + dy, x0 + dx
        if sy0 < 0 or sx0 < 0 or sy0 + h > rgb.shape[0] or sx0 + w > rgb.shape[1]:
            continue
        if source_ok[sy0:sy0 + h, sx0:sx0 + w][hole].all():
            src = rgb[sy0:sy0 + h, sx0:sx0 + w].astype(np.float64)
            return src - ndimage.gaussian_filter(src, sigma=(6, 6, 0))
    return np.zeros(hole.shape + (rgb.shape[2],))


def fill_marks(
    rgb: np.ndarray, marks: np.ndarray, source_ok: np.ndarray, chart: np.ndarray | None = None, max_shift: int = 400
) -> tuple[np.ndarray, int]:
    """Fill each mark component from the best-matching shifted patch of `source_ok` texels."""
    out = rgb.astype(np.float64).copy()
    lab, n = ndimage.label(ndimage.binary_dilation(marks, iterations=2))
    filled = 0
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        pad = 12
        y0, y1 = max(0, sl[0].start - pad), min(rgb.shape[0], sl[0].stop + pad)
        x0, x1 = max(0, sl[1].start - pad), min(rgb.shape[1], sl[1].stop + pad)
        hole = lab[y0:y1, x0:x1] == k
        ring = ndimage.binary_dilation(hole, iterations=6) & ~hole & ~marks[y0:y1, x0:x1]
        tgt = out[y0:y1, x0:x1]
        h, w = hole.shape
        best, best_err = None, np.inf
        step = max(8, min(h, w) // 3)
        for dy in range(-max_shift, max_shift + 1, step):
            for dx in range(-max_shift, max_shift + 1, step):
                if abs(dy) < h * 0.6 and abs(dx) < w * 0.6:
                    continue  # must not overlap the hole itself
                sy0, sx0 = y0 + dy, x0 + dx
                if sy0 < 0 or sx0 < 0 or sy0 + h > rgb.shape[0] or sx0 + w > rgb.shape[1]:
                    continue
                # gutter texels of the target (outside every chart) need no valid source
                need = (hole | ring) if chart is None else ((hole | ring) & chart[y0:y1, x0:x1])
                if not source_ok[sy0:sy0 + h, sx0:sx0 + w][need].all():
                    continue
                src = rgb[sy0:sy0 + h, sx0:sx0 + w].astype(np.float64)
                err = float(np.mean((src[ring] - tgt[ring]) ** 2)) + 0.002 * (dx * dx + dy * dy)
                if err < best_err:
                    best, best_err = src, err
        if best is None:
            # no clean patch: smooth harmonic fill from the ring + grain (high-pass) of a nearby clean area
            smooth = _membrane(np.where(ring[..., None], tgt, 0.0), hole)
            grain = _nearby_grain(rgb, source_ok, (y0, y1, x0, x1), hole, max_shift)
            tgt[hole] = (smooth + grain)[hole]
            filled += 1
            continue
        diff = np.zeros_like(tgt)
        diff[ring] = tgt[ring] - best[ring]
        ring_any = ndimage.binary_dilation(hole, iterations=1) & ~hole
        diff[ring_any & ~ring] = 0
        corr = _membrane(diff, hole)
        patch = best + corr
        tgt[hole] = patch[hole]
        filled += 1
    return np.clip(out, 0, 255).astype(np.uint8), filled


def neutralize_paint_tint(rgb: np.ndarray, region: np.ndarray, win: int = 81) -> np.ndarray:
    """Leftover paint tint (faint halo of yellow/red paint) -> chroma of the surrounding surface.

    Keeps each texel's luminance and grain, only its colour (chroma) is replaced by the local
    median chroma, and only where it is clearly more saturated than that surround."""
    out = rgb.copy()
    lab, _ = ndimage.label(ndimage.binary_dilation(region, iterations=win // 2))
    for sl in ndimage.find_objects(lab):
        if sl is None:
            continue
        x = rgb[sl].astype(np.float32)
        h, s, v = _rgb_to_hsv(rgb[sl])
        s_bg = _bg_median(s, win)
        tint = region[sl] & (s > s_bg + 0.05) & ((h < 75) | (h > 330))
        if not tint.any():
            continue
        tint = ndimage.binary_dilation(tint, iterations=3) & region[sl]
        lum = x.mean(-1, keepdims=True)
        chroma = x - lum
        bg_chroma = np.stack([_bg_median(chroma[..., c], win) for c in range(3)], -1)
        w = ndimage.gaussian_filter(tint.astype(np.float32), 2)[..., None]
        y = x * (1 - w) + (lum + bg_chroma) * w
        out[sl] = np.clip(y, 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------- white background in weave gaps
def darken_white_gaps(rgb: np.ndarray, colour: tuple[int, int, int] = (40, 29, 21), win: int = 240) -> tuple[np.ndarray, np.ndarray]:
    """Woven objects (181m-32): the scan closes the gaps between the strips, so the white studio seen
    through them lands on the surface as pale blobs. Bamboo has little blue, the studio has much: around
    each blue-rich blob the pale rim gets the colour of the weave nearby and the core becomes
    shadow-coloured, as a gap looks. Returns (image, weight 0..1).
    Only for warm-coloured weave, never for objects with grey/white paint."""
    x = np.stack([ndimage.gaussian_filter(rgb[..., c].astype(np.float32), 2.5) for c in range(3)], -1)
    f = 8  # weave colour nearby = low percentile per window, so dense blobs do not lift it
    small = x[f // 2 :: f, f // 2 :: f]
    base = np.stack([ndimage.gaussian_filter(ndimage.percentile_filter(small[..., c], 35, size=win // f), 4) for c in range(3)], -1)
    base = np.stack([np.asarray(Image.fromarray(base[..., c]).resize(rgb.shape[1::-1], Image.Resampling.BILINEAR)) for c in range(3)], -1)
    pale = x[..., 2] / np.maximum(x[..., 0], 1.0)
    extra = (x[..., 2] - base[..., 2]) * np.clip((pale - 0.60) / 0.15, 0, 1)
    core = ndimage.binary_opening(extra > 19, iterations=5)  # thin glints on the strips stay
    near = ndimage.gaussian_filter(ndimage.binary_dilation(core, iterations=22).astype(np.float32), 5)
    w = np.clip((extra - 7) / 13, 0, 1) * near
    d = np.clip((extra - 18) / 32, 0, 1)[..., None]
    fill = base * (1 - d) + np.array(colour, np.float32) * d
    out = rgb * (1 - w[..., None]) + fill * w[..., None]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), w


def shade_empty_gaps(rgb: np.ndarray, colour: tuple[int, int, int] = (40, 29, 21), fade_px: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Gaps where every photo saw only the studio stay unpainted (pure black, ragged edge). Give them the same
    shadow colour as the other gaps, fading in from the weave around them. Returns (image, filled mask)."""
    empty = ndimage.binary_dilation(ndimage.binary_opening(rgb.max(-1) == 0, iterations=1), iterations=3)
    out = rgb.copy()
    lab, n = ndimage.label(empty)
    pad = 24
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        w = tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in sl)
        hole, known = lab[w] == i, ~empty[w]
        if not known.any():
            continue
        dist, (yy, xx) = ndimage.distance_transform_edt(~known, return_indices=True)
        rim = rgb[w][yy, xx].astype(np.float32)
        rim = np.stack([ndimage.gaussian_filter(rim[..., c], 3) for c in range(3)], -1)
        d = np.clip(dist / fade_px, 0, 1)[..., None]
        out[w][hole] = np.clip(rim * (1 - d) + np.array(colour, np.float32) * d + 0.5, 0, 255).astype(np.uint8)[hole]
    return out, empty


def darken_gaps_obj(obj_path: Path, log=print, fresh: bool = False) -> dict[str, Any]:
    """`darken_white_gaps` on every page of a textured OBJ; originals kept as `.pre_retouch_bak`.
    `fresh`: the pages were just baked, so a backup from an earlier bake is out of date."""
    info = {}
    for tex in obj_pages(obj_path):
        bak = tex.with_name(tex.name + ".pre_retouch_bak")
        if fresh or not bak.is_file():
            shutil.copy2(tex, bak)
        with Image.open(bak) as im:
            out, w = darken_white_gaps(np.asarray(im.convert("RGB")))
        out, empty = shade_empty_gaps(out)
        Image.fromarray(out).save(tex)
        info[tex.name] = round(100 * float(((w > 0.5) | empty).mean()), 3)
        log(f"[retouch] {tex.name}: white gaps on {info[tex.name]} % of the page darkened")
    return info


# ---------------------------------------------------------------- driver
def erase_marks(obj_path: Path, spec: dict[str, Any], mesh: tuple | None = None, log=print) -> dict[str, Any]:
    obj_path = Path(obj_path)
    if mesh is None:
        from tools.render_textured_view import load_textured_obj

        V, F, VT, FT, FM, _ = load_textured_obj(obj_path)
    else:
        V, F, VT, FT, FM = mesh
    pages = obj_pages(obj_path)
    with Image.open(pages[0]) as im:
        size = im.width
    radius = float(spec.get("radius_mm", 6.0))
    seed = np.zeros(len(F), bool)
    region_f = np.zeros(len(F), bool)
    halo_f = np.zeros(len(F), bool)
    for s in spec.get("seeds", []):
        if "points" in s:
            sf = faces_near_points(V, F, np.asarray(s["points"], np.float64), float(s.get("tol_mm", 1.0)))
        else:
            sf = seed_faces(VT, FT, FM, [s], size)
        r = float(s.get("radius_mm", radius))  # per seed: keep it small next to real fine detail
        seed |= sf
        region_f |= grow_region(V, F, sf, r)
        halo_f |= grow_region(V, F, sf, r + 25.0)  # same surface around: patch source
    log(f"[retouch] seed faces {int(seed.sum())} -> region {int(region_f.sum())} (radius {radius} mm)")
    info: dict[str, Any] = {"pages": []}
    for p, tex in enumerate(pages):
        if not (region_f & (FM == p)).any():
            continue
        # + a few texels of chart gutter, so bilinear/mip sampling at chart edges cannot bleed ink back
        region = ndimage.binary_dilation(rasterize(VT, FT, FM, region_f, p, size), iterations=6)
        chart = rasterize(VT, FT, FM, halo_f, p, size)
        source = ndimage.binary_erosion(chart, iterations=3)
        bak = tex.with_name(tex.name + ".pre_retouch_bak")
        if not bak.is_file():
            shutil.copy2(tex, bak)
        with Image.open(bak) as im:
            rgb = np.asarray(im.convert("RGB"))
        marks = detect_marks(rgb, region, int(spec.get("stroke_px", 24)), float(spec.get("dark_delta", 18)))
        out, nfill = fill_marks(rgb, marks, source & ~marks, chart)
        out = neutralize_paint_tint(out, region)
        Image.fromarray(out).save(tex)
        np.save(tex.with_name(tex.name + ".retouch_mask.npy"), np.packbits(marks))
        log(f"[retouch] {tex.name}: region {int(region.sum())} px, marks {int(marks.sum())} px, {nfill} patches filled")
        info["pages"].append({"texture": str(tex), "region_px": int(region.sum()), "mark_px": int(marks.sum()), "filled": nfill})
    (obj_path.parent / "texture_retouch.json").write_text(json.dumps({"spec": spec, **info}, indent=2), encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("erase")
    e.add_argument("obj", type=Path)
    e.add_argument("spec", type=Path)
    g = sub.add_parser("gaps", help="woven objects: pale studio background seen through the weave -> shadow colour")
    g.add_argument("obj", type=Path)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    if a.cmd == "gaps":
        darken_gaps_obj(a.obj)
        return 0
    erase_marks(a.obj, json.loads(a.spec.read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
