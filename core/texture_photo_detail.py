"""Sharpen part of a textured OBJ with fine detail re-projected from the sharpest photos.

Metashape blends several cameras per face, so a region that one photo shows in perfect focus
(e.g. the tail fins of a mortar shell shot head-on) can still come out soft in the atlas. This
module keeps the atlas colour (low frequencies) and replaces its fine luminance detail with the
detail of the sharpest aligned photo, texel by texel:

  1. region of interest (ROI) = faces seen by the `--roi` cameras (facing them);
  2. candidate cameras = those that see most of the ROI, ranked by coverage x angle x photo
     sharpness (always including the ROI cameras);
  3. every ROI texel is projected into each candidate (Metashape camera model, occlusion by
     ray cast, inside the mask) and takes the colour of the camera with the highest local
     sharpness x cos^2 there;
  4. new = atlas + gain * (highpass(photo atlas) - highpass(atlas)), luminance only, clamped,
     feathered at the region border.

    python -m core.texture_photo_detail <textured.obj> --cameras cameras.json --T T_ms_to_stl.npy
        --roi DSC09323 [--cams 8] [--sigma 2.5] [--gain 1.0] [--clamp 45]

Pages are overwritten in place; originals kept once as `<page>.pre_photo_detail_bak`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None

_Y = np.array([0.299, 0.587, 0.114], np.float32)


def _material_pages(obj: Path) -> dict[int, Path]:
    """Material index (order of first `usemtl`, as load_textured_obj numbers them) -> texture path."""
    names: dict[str, int] = {}
    mtl = None
    with open(obj, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("usemtl "):
                names.setdefault(line.split(maxsplit=1)[1].strip(), len(names))
            elif line.startswith("mtllib "):
                mtl = line.split(maxsplit=1)[1].strip()
    out: dict[int, Path] = {}
    if mtl:
        cur = None
        for line in (obj.parent / mtl).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("newmtl "):
                cur = line.split(maxsplit=1)[1].strip()
            elif line.strip().startswith("map_Kd") and cur in names:
                out[names[cur]] = obj.parent / line.split(maxsplit=1)[1].strip()
    return out


def _face_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def roi_faces(rc, V, F, N, views, T, labels, scale: float = 0.35, min_cos: float = 0.2) -> np.ndarray:
    roi = np.zeros(len(F), bool)
    for lbl in labels:
        v = views[lbl]
        R_c, c = v.in_stl(T)
        hit = rc.render_camera(R_c, c, v.sensor, scale=scale)
        ok = hit["geometry_ids"].ravel() >= 0
        pid = hit["primitive_ids"].ravel()[ok]
        pid = np.unique(pid)
        cosv = np.einsum("ij,ij->i", (c - V[F[pid]].mean(1)), N[pid]) / np.maximum(
            np.linalg.norm(c - V[F[pid]].mean(1), axis=1), 1e-9)
        roi[pid[cosv > min_cos]] = True
    return roi


def rank_cameras(rc, V, F, N, roi, views, T, roi_labels, n_cams: int, log: Callable) -> list[str]:
    from core.multipose_consistency import _project_visible
    from core.photo_sharpness import masked_sharpness

    ids = np.where(roi)[0]
    rng = np.random.default_rng(0)
    if len(ids) > 20000:
        ids = rng.choice(ids, 20000, replace=False)
    cen, nrm = V[F[ids]].mean(1), N[ids]
    rows = []
    for lbl, v in views.items():
        if v.photo_path is None or not v.photo_path.is_file():
            continue
        idx, _uv, cosv, _d = _project_visible(rc, cen, nrm, v, T, 0.3, 0.5)
        if len(idx) < 0.2 * len(ids) and lbl not in roi_labels:
            continue
        rows.append([lbl, len(idx) / len(ids), float(np.mean(cosv)) if len(idx) else 0.0])
    sharp = {}
    for lbl, _, _ in rows:
        v = views[lbl]
        s = masked_sharpness(v.photo_path, v.mask_path) if v.mask_path and v.mask_path.is_file() else None
        sharp[lbl] = s or 0.0
    med = float(np.median([s for s in sharp.values() if s > 0])) if any(sharp.values()) else 1.0
    scored = sorted(((cov * cs * min(2.0, sharp[l] / med), l, cov, cs, sharp[l] / med) for l, cov, cs in rows), reverse=True)
    chosen = [l for l in roi_labels if l in views]
    for sc, l, cov, cs, sr in scored:
        if len(chosen) >= n_cams:
            break
        if l not in chosen:
            chosen.append(l)
    for sc, l, cov, cs, sr in scored:
        if l in chosen:
            log(f"  cam {l}: ROI coverage {cov:.2f}, cos {cs:.2f}, sharpness x{sr:.2f}")
    return chosen


def _raster_faces(VT, FT, faces: np.ndarray, size: int) -> np.ndarray:
    """Face-index map (int32, -1 = none) of `faces` on one page."""
    img = Image.new("I", (size, size), -1)
    dr = ImageDraw.Draw(img)
    for f in faces:
        uv = VT[FT[f]]
        dr.polygon([(float(u * size), float((1.0 - v) * size)) for u, v in uv], fill=int(f), outline=int(f))
    return np.asarray(img, dtype=np.int32)


def _texel_positions(V, F, VT, FT, fmap: np.ndarray, size: int):
    ys, xs = np.nonzero(fmap >= 0)
    f = fmap[ys, xs]
    u = (xs + 0.5) / size
    v = 1.0 - (ys + 0.5) / size
    t = VT[FT[f]]  # (n, 3, 2)
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    v0, v1 = b - a, c - a
    p = np.stack([u, v], 1) - a
    d = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    d = np.where(np.abs(d) < 1e-15, 1e-15, d)
    w1 = (p[:, 0] * v1[:, 1] - p[:, 1] * v1[:, 0]) / d
    w2 = (v0[:, 0] * p[:, 1] - v0[:, 1] * p[:, 0]) / d
    w1, w2 = np.clip(w1, 0, 1), np.clip(w2, 0, 1)
    s = w1 + w2
    over = s > 1
    w1[over] /= s[over]
    w2[over] /= s[over]
    w0 = 1 - w1 - w2
    P = w0[:, None] * V[F[f, 0]] + w1[:, None] * V[F[f, 1]] + w2[:, None] * V[F[f, 2]]
    return ys, xs, f, P


def _sharpness_map(img: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    y = img @ _Y
    lap = np.abs(ndimage.laplace(ndimage.gaussian_filter(y, 0.7)))
    return ndimage.gaussian_filter(lap, sigma)


def _norm_blur(x: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    num = ndimage.gaussian_filter(x * m, sigma)
    den = ndimage.gaussian_filter(m.astype(np.float32), sigma)
    return num / np.maximum(den, 1e-4)


def photo_detail(obj: Path, cameras_json: Path, T_path: Path, roi_labels: list[str], n_cams: int = 8,
                 sigma: float = 2.5, gain: float = 1.0, clamp: float = 45.0,
                 log: Callable = print) -> dict[str, Any]:
    from core.multipose_consistency import _project_visible, load_image, load_views, mask_sd
    from core.raycast_camera import MeshRaycaster, sample_grid_bilinear
    from tools.render_textured_view import load_textured_obj

    obj = Path(obj)
    T = np.load(str(T_path))
    V, F, VT, FT, FM, _tex = load_textured_obj(obj)
    del _tex
    pages = _material_pages(obj)
    N = _face_normals(V, F)
    rc = MeshRaycaster()
    rc.add_mesh(V, F)
    views = {v.label: v for v in load_views(cameras_json)}
    missing = [l for l in roi_labels if l not in views]
    if missing:
        raise SystemExit(f"ROI camera(s) not aligned / unknown: {missing}")
    roi = roi_faces(rc, V, F, N, views, T, roi_labels)
    log(f"ROI: {int(roi.sum())} faces seen by {roi_labels}")
    cams = rank_cameras(rc, V, F, N, roi, views, T, roi_labels, n_cams, log)
    log(f"Detail cameras: {cams}")
    report: dict[str, Any] = {"roi_faces": int(roi.sum()), "cameras": cams, "pages": {}}

    for m, page in sorted(pages.items()):
        sel = np.where(roi & (FM == m))[0]
        if len(sel) == 0:
            continue
        with Image.open(page) as im:
            base = np.asarray(im.convert("RGB"), dtype=np.float32)
        size = base.shape[0]
        fmap = _raster_faces(VT, FT, sel, size)
        ys, xs, f, P = _texel_positions(V, F, VT, FT, fmap, size)
        nrm = N[f]
        n = len(ys)
        log(f"Page {page.name}: {n:,} ROI texels")
        best = np.zeros(n, np.float32)
        col = np.zeros((n, 3), np.float32)
        for lbl in cams:
            v = views[lbl]
            idx, uv, cosv, _d = _project_visible(rc, P, nrm, v, T, 0.25, 0.4)
            if len(idx) == 0:
                continue
            if v.mask_path is not None and v.mask_path.is_file():
                sd = mask_sd(v.mask_path, v.sensor, 0.5)
                # >= 8 photo px inside the mask: no white turntable / background bleed along silhouettes
                inm = sample_grid_bilinear(sd, uv[:, 0] * 0.5, uv[:, 1] * 0.5) > 4.0
                idx, uv, cosv = idx[inm], uv[inm], cosv[inm]
            img = load_image(v.photo_path, v.sensor, 1.0).astype(np.float32)
            sh = _sharpness_map(img)
            sc = sample_grid_bilinear(sh, uv[:, 0], uv[:, 1]) * cosv.astype(np.float32) ** 2
            better = sc > best[idx]
            ib = idx[better]
            best[ib] = sc[better]
            col[ib] = sample_grid_bilinear(img, uv[better, 0], uv[better, 1])
            log(f"  {lbl}: {len(idx):,} texels visible, best for {int(better.sum()):,}")
            del img, sh
        have = best > 0
        Pimg = np.zeros_like(base)
        M = np.zeros(base.shape[:2], bool)
        Pimg[ys[have], xs[have]] = col[have]
        M[ys[have], xs[have]] = True
        Mf = M.astype(np.float32)
        yb, yp = base @ _Y, Pimg @ _Y
        hp_b = yb - _norm_blur(yb, Mf, sigma)
        hp_p = yp - _norm_blur(yp, Mf, sigma)
        delta = np.clip(gain * hp_p - hp_b, -clamp, clamp) * Mf
        w = ndimage.gaussian_filter(ndimage.binary_erosion(M, iterations=2).astype(np.float32), 1.5)
        out = np.clip(base + (delta * w)[..., None], 0, 255).astype(np.uint8)
        bak = page.with_suffix(page.suffix + ".pre_photo_detail_bak")
        if not bak.exists():
            shutil.copy2(page, bak)
        Image.fromarray(out).save(page)
        hp_new = (out.astype(np.float32) @ _Y)
        hp_new = hp_new - _norm_blur(hp_new, Mf, sigma)
        rep = {
            "texels": int(n), "texels_with_photo": int(have.sum()),
            "detail_rms_before": round(float(np.sqrt(np.mean(hp_b[M] ** 2))), 2),
            "detail_rms_photo": round(float(np.sqrt(np.mean(hp_p[M] ** 2))), 2),
            "detail_rms_after": round(float(np.sqrt(np.mean(hp_new[M] ** 2))), 2),
        }
        report["pages"][page.name] = rep
        log(f"  {page.name}: {rep}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("obj", type=Path)
    ap.add_argument("--cameras", type=Path, required=True)
    ap.add_argument("--T", type=Path, required=True)
    ap.add_argument("--roi", nargs="+", required=True, help="camera label(s) that show the region to sharpen")
    ap.add_argument("--cams", type=int, default=8)
    ap.add_argument("--sigma", type=float, default=2.5)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--clamp", type=float, default=45.0)
    a = ap.parse_args(argv)
    rep = photo_detail(a.obj, a.cameras, a.T, a.roi, a.cams, a.sigma, a.gain, a.clamp)
    out = a.obj.parent / "work" / "photo_detail.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    raise SystemExit(main())
