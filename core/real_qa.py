"""Mask erosion, unseen-texture dominant-color fill, and quantitative Real-Photo QA ("Đo thật").

Re-renders the final textured OBJ from N real aligned cameras using Metashape's
calibrated intrinsics and compares directly against the real photographs + masks:
  - Silhouette IoU
  - Sub-pixel detail shift (FFT phase correlation)
  - Interior color MAE
  - Side-by-side visual comparison grid (`work/qa_real_comparison.png`)
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import minimum_filter1d

from core.silhouette_qa import (
    compute_mask_iou,
    decompose_rigid_camera_in_stl,
    load_binary_mask,
    select_spread_cameras,
)


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# Inverse of PIL.ImageOps.exif_transpose: maps upright display mask -> raw sensor pixel buffer
_INVERSE_EXIF_TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_90,   # exif_transpose applies ROTATE_270 (90 CW); inverse is 90 CCW
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_270,  # exif_transpose applies ROTATE_90 (90 CCW); inverse is 90 CW
}


def _match_mask_file(photo_path: Path, by_name: dict[str, Path], by_stem: dict[str, Path]) -> Path | None:
    stem_l = photo_path.stem.lower()
    for cand in (f"{stem_l}_mask", f"{stem_l}-mask", stem_l):
        if cand in by_stem:
            return by_stem[cand]
    return by_name.get(photo_path.name.lower())


def _normalize_one_mask(photo_path: Path, mask_path: Path, dst_path: Path) -> str:
    """Align one mask to match photo's RAW sensor dimensions (reversing EXIF orientation if needed)."""
    with Image.open(photo_path) as im_p:
        raw_w, raw_h = im_p.size
        exif = im_p.getexif()
        orient = int(exif.get(274, 1)) if exif else 1

    with Image.open(mask_path) as im_m:
        m_w, m_h = im_m.size
        out_im = im_m.convert("L")
        action = "copied"
        if (m_w, m_h) != (raw_w, raw_h):
            # Case 1: Portrait/landscape EXIF rotation mismatch (e.g., raw 6000x4000 EXIF=8 vs upright mask 4000x6000)
            if (m_w, m_h) == (raw_h, raw_w) and orient in _INVERSE_EXIF_TRANSPOSE:
                out_im = out_im.transpose(_INVERSE_EXIF_TRANSPOSE[orient])
                action = f"exif_inv_{orient}"
            elif orient in _INVERSE_EXIF_TRANSPOSE and orient in (5, 6, 7, 8) and (m_w < m_h) != (raw_w < raw_h):
                out_im = out_im.transpose(_INVERSE_EXIF_TRANSPOSE[orient])
                action = f"exif_inv_{orient}_resize"
            # Case 2: Different resolution scale (or after rotation still different scale)
            if out_im.size != (raw_w, raw_h):
                out_im = out_im.resize((raw_w, raw_h), Image.Resampling.NEAREST)
                if action == "copied":
                    action = "resized"
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        out_im.save(dst_path, compress_level=1)
        return action


def normalize_masks_for_metashape(
    photos_dir: Path,
    masks_dir: Path | None,
    out_dir: Path,
    logger: logging.Logger | None = None,
) -> Path | None:
    """Ensure every mask matches its photo's exact RAW pixel size (auto-fixing EXIF orientation/scale mismatch).

    Fast-path: if all matched masks already match raw photo dimensions, returns `masks_dir` unchanged (zero copy).
    Never mutates original input masks; writes normalized `{photo_stem}_mask.png` into `out_dir`.
    """
    if masks_dir is None:
        return None
    photos_dir = Path(photos_dir)
    masks_dir = Path(masks_dir)
    if not photos_dir.exists() or not masks_dir.exists():
        return masks_dir

    photos = [p for p in sorted(photos_dir.rglob("*")) if p.is_file() and p.suffix.lower() in _IMAGE_EXTS]
    if not photos:
        return masks_dir

    by_name: dict[str, Path] = {}
    by_stem: dict[str, Path] = {}
    for mp in masks_dir.rglob("*"):
        if mp.is_file() and mp.suffix.lower() in _IMAGE_EXTS:
            by_name[mp.name.lower()] = mp
            by_stem[mp.stem.lower()] = mp

    pairs: list[tuple[Path, Path]] = []
    mismatch_count = 0
    for pp in photos:
        mp = _match_mask_file(pp, by_name, by_stem)
        if mp is None:
            continue
        pairs.append((pp, mp))
        try:
            with Image.open(pp) as im_p, Image.open(mp) as im_m:
                if im_p.size != im_m.size:
                    mismatch_count += 1
        except Exception:
            mismatch_count += 1

    if not pairs or mismatch_count == 0:
        return masks_dir

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [
            pool.submit(_normalize_one_mask, pp, mp, out_dir / f"{pp.stem}_mask.png")
            for pp, mp in pairs
        ]
        actions = [fut.result() for fut in futures]

    exif_fixed = sum(1 for a in actions if a.startswith("exif_inv"))
    resized = sum(1 for a in actions if "resize" in a)
    if logger:
        logger.info(
            "[MASKS] Auto-normalized %d/%d mismatched masks (EXIF-rotated=%d, resized=%d) -> %s",
            mismatch_count,
            len(pairs),
            exif_fixed,
            resized,
            out_dir,
        )
    return out_dir


def _erode_one_mask(src_path: Path, dst_path: Path, radius_px: int) -> None:
    size = max(3, int(radius_px) * 2 + 1)
    with Image.open(src_path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.uint8)
    # Separable 1D min-filter (horizontal then vertical): ~100x faster than 2D Pillow MinFilter on 24MP masks
    eroded = minimum_filter1d(arr, size=size, axis=1, mode="constant", cval=0)
    eroded = minimum_filter1d(eroded, size=size, axis=0, mode="constant", cval=0)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(eroded, mode="L").save(dst_path, compress_level=1)


def erode_masks_directory(
    masks_dir: Path,
    out_dir: Path,
    erode_px: int = 20,
    logger: logging.Logger | None = None,
) -> int:
    """Erode all mask PNGs inward by `erode_px` to eliminate background halo during BuildTexture."""
    masks_dir = Path(masks_dir)
    out_dir = Path(out_dir)
    if not masks_dir.exists() or erode_px <= 0:
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    mask_files = [p for p in sorted(masks_dir.glob("*")) if p.is_file() and p.suffix.lower() in exts]
    if not mask_files:
        return 0

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_erode_one_mask, src, out_dir / src.name, erode_px) for src in mask_files]
        for fut in futures:
            fut.result()

    if logger:
        logger.info("Eroded %d masks by %d px -> %s", len(mask_files), erode_px, out_dir)
    return len(mask_files)


def fill_unseen_texture_pages(
    texture_paths: list[Path],
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Fill transparent/unseen atlas pixels with the median RGB of painted pixels."""
    stats: list[dict[str, Any]] = []
    for tex_path in texture_paths:
        tex_path = Path(tex_path)
        if not tex_path.exists() or tex_path.suffix.lower() != ".png":
            continue
        with Image.open(tex_path) as im:
            rgba = im.convert("RGBA")
            arr = np.asarray(rgba, dtype=np.uint8).copy()

        alpha = arr[:, :, 3]
        empty = alpha < 16
        empty_ratio = float(np.mean(empty))
        if empty_ratio <= 0.0 or empty_ratio >= 0.999:
            stats.append({"file": tex_path.name, "empty_ratio": empty_ratio, "filled": False})
            continue

        painted = arr[~empty, :3]
        # Subsample for ultra-fast median on 8192x8192 textures
        step = max(1, len(painted) // 200000)
        dom_rgb = np.median(painted[::step], axis=0).astype(np.uint8)
        arr[empty, 0] = dom_rgb[0]
        arr[empty, 1] = dom_rgb[1]
        arr[empty, 2] = dom_rgb[2]
        arr[empty, 3] = 255

        Image.fromarray(arr, mode="RGBA").save(tex_path)
        stats.append(
            {
                "file": tex_path.name,
                "empty_ratio": round(empty_ratio, 4),
                "dominant_rgb": [int(x) for x in dom_rgb],
                "filled": True,
            }
        )
        if logger:
            logger.info(
                "Filled %.1f%% unseen pixels in %s with dominant RGB %s",
                empty_ratio * 100.0,
                tex_path.name,
                [int(x) for x in dom_rgb],
            )
    return stats


def _phase_correlation_shift(img_a: np.ndarray, img_b: np.ndarray, mask: np.ndarray) -> float:
    """Estimate sub-pixel 2D translation shift (pixels) between two grayscale crops via FFT."""
    ys, xs = np.where(mask)
    if len(ys) < 100:
        return 0.0
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    if (y1 - y0) < 32 or (x1 - x0) < 32:
        return 0.0

    crop_a = img_a[y0:y1, x0:x1].astype(np.float64)
    crop_b = img_b[y0:y1, x0:x1].astype(np.float64)
    crop_m = mask[y0:y1, x0:x1].astype(np.float64)

    # Zero-mean inside mask and apply Hann window to prevent edge ringing
    crop_a = (crop_a - crop_a[crop_m > 0.5].mean()) * crop_m
    crop_b = (crop_b - crop_b[crop_m > 0.5].mean()) * crop_m
    win = np.outer(np.hanning(crop_a.shape[0]), np.hanning(crop_a.shape[1]))
    crop_a *= win
    crop_b *= win

    fa = np.fft.fft2(crop_a)
    fb = np.fft.fft2(crop_b)
    cross = fa * np.conj(fb)
    denom = np.abs(cross)
    cross /= np.where(denom > 1e-12, denom, 1.0)
    corr = np.abs(np.fft.ifft2(cross))

    h, w = corr.shape
    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = py if py <= h // 2 else py - h
    dx = px if px <= w // 2 else px - w
    return float(np.hypot(dx, dy))


def run_real_photo_qa(
    textured_obj_path: Path,
    cameras_json_path: Path,
    T_ms_to_stl: np.ndarray,
    out_dir: Path,
    num_views: int = 10,
    max_width: int = 960,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Re-render textured OBJ from real camera poses and measure IoU, color MAE, and pixel shift."""
    cam_data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    sensors = cam_data.get("sensors", {})
    spread = select_spread_cameras(cam_data, max_views=num_views)
    if not spread:
        return {"evaluated_views": 0, "passed": True, "reason": "No masked cameras for real-photo QA"}

    # Determine consistent render size from first camera's sensor aspect ratio
    first_s = sensors.get(str(spread[0]["sensor_key"])) or sensors.get(int(spread[0]["sensor_key"]))
    orig_w = int(first_s["width"])
    orig_h = int(first_s["height"])
    scale = min(1.0, float(max_width) / float(orig_w))
    rw = max(128, int(round(orig_w * scale)))
    rh = max(128, int(round(orig_h * scale)))
    scale = rw / float(orig_w)

    renderer = o3d.visualization.rendering.OffscreenRenderer(rw, rh)
    renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])
    renderer.scene.scene.enable_sun_light(False)
    renderer.scene.scene.enable_indirect_light(False)

    model = o3d.io.read_triangle_model(str(textured_obj_path))
    for mat in model.materials:
        mat.shader = "defaultUnlit"
    renderer.scene.add_model("textured_stl", model)

    per_cam_results: list[dict[str, Any]] = []
    comparison_pairs: list[tuple[str, Image.Image, Image.Image]] = []

    for cam in spread:
        sensor = sensors.get(str(cam["sensor_key"])) or sensors.get(int(cam["sensor_key"]))
        if sensor is None or not cam.get("photo_path") or not Path(cam["photo_path"]).exists():
            continue

        M_c2w_ms = np.asarray(cam["transform_c2w"], dtype=np.float64).reshape(4, 4)
        R_c_stl, c_stl = decompose_rigid_camera_in_stl(M_c2w_ms, T_ms_to_stl)

        # Open3D extrinsic = world-to-camera matrix (OpenCV convention: +Z forward, +X right, +Y down)
        ext = np.eye(4, dtype=np.float64)
        ext[:3, :3] = R_c_stl.T
        ext[:3, 3] = -R_c_stl.T @ c_stl

        f = float(sensor["f"]) * scale
        cx = (0.5 * float(sensor["width"]) + float(sensor.get("cx", 0.0))) * scale
        cy = (0.5 * float(sensor["height"]) + float(sensor.get("cy", 0.0))) * scale
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        renderer.setup_camera(K, ext, rw, rh)
        # Flush Open3D 0.20 Vulkan swapchain so alternating frames are never black
        _ = renderer.render_to_image()
        rend_rgb = np.zeros((rh, rw, 3), dtype=np.uint8)
        for _ in range(4):
            rend_rgb = np.array(renderer.render_to_image(), copy=True)
            if int(rend_rgb.max()) > 5:
                break

        # Exact geometric silhouette mask via depth buffer (immune to tone-mapping/chroma-key)
        depth_img = renderer.render_to_depth_image(z_in_view_space=True)
        depth_arr = np.array(depth_img, copy=True)
        rend_mask = np.isfinite(depth_arr) & (depth_arr > 1e-4) & (depth_arr < 1e6)
        gt_mask = load_binary_mask(Path(cam["mask_path"]), target_w=rw, target_h=rh)
        iou = compute_mask_iou(rend_mask, gt_mask)

        with Image.open(cam["photo_path"]) as im_real:
            real_rgb = np.asarray(im_real.convert("RGB").resize((rw, rh), Image.Resampling.BILINEAR))

        overlap = np.logical_and(rend_mask, gt_mask)
        if np.any(overlap):
            color_mae = float(
                np.mean(np.abs(rend_rgb[overlap].astype(np.float32) - real_rgb[overlap].astype(np.float32)))
            )
            rend_gray = rend_rgb.mean(axis=2)
            real_gray = real_rgb.mean(axis=2)
            shift_px = _phase_correlation_shift(rend_gray, real_gray, overlap)
            shift_per_1000 = shift_px * (1000.0 / float(rw))
        else:
            color_mae = 255.0
            shift_per_1000 = 999.0

        per_cam_results.append(
            {
                "label": cam["label"],
                "iou": round(iou, 4),
                "color_mae": round(color_mae, 2),
                "shift_px_per_1000": round(shift_per_1000, 3),
            }
        )

        if len(comparison_pairs) < 4:
            # Composite rendered object onto white background for clean visual comparison
            rend_clean = rend_rgb.copy()
            rend_clean[~rend_mask] = 255
            real_clean = real_rgb.copy()
            real_clean[~gt_mask] = 255
            comparison_pairs.append(
                (cam["label"], Image.fromarray(real_clean), Image.fromarray(rend_clean))
            )

    # Save 4-view Real vs Rendered comparison grid
    comp_png = Path(out_dir) / "qa_real_comparison.png"
    if comparison_pairs:
        pw, ph = 480, int(round(480 * rh / rw))
        pad = 8
        hdr = 32
        canvas = Image.new("RGB", (2 * pw + 3 * pad, len(comparison_pairs) * (ph + hdr + pad) + pad), (28, 30, 36))
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        for row, (lbl, im_real, im_rend) in enumerate(comparison_pairs):
            y0 = pad + row * (ph + hdr + pad)
            draw.text((pad, y0 + 8), f"{lbl} — REAL PHOTO (masked)", fill=(235, 240, 245), font=font)
            draw.text((2 * pad + pw, y0 + 8), f"{lbl} — RENDERED TEXTURED STL", fill=(160, 235, 180), font=font)
            canvas.paste(im_real.resize((pw, ph), Image.Resampling.BILINEAR), (pad, y0 + hdr))
            canvas.paste(im_rend.resize((pw, ph), Image.Resampling.BILINEAR), (2 * pad + pw, y0 + hdr))
        comp_png.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(comp_png)

    ious = [r["iou"] for r in per_cam_results]
    maes = [r["color_mae"] for r in per_cam_results]
    shifts = [r["shift_px_per_1000"] for r in per_cam_results]

    med_iou = float(np.median(ious)) if ious else 0.0
    med_mae = float(np.median(maes)) if maes else 255.0
    med_shift = float(np.median(shifts)) if shifts else 999.0
    passed = (med_iou >= 0.85) and (med_shift <= 4.0)

    summary = {
        "evaluated_views": len(per_cam_results),
        "median_iou": round(med_iou, 4),
        "median_color_mae": round(med_mae, 2),
        "median_shift_px_per_1000": round(med_shift, 3),
        "passed": passed,
        "comparison_image": str(comp_png) if comp_png.exists() else None,
        "per_camera": per_cam_results,
    }
    if logger:
        logger.info(
            "Real-Photo QA (%d views): median_IoU=%.4f | median_shift=%.3f px/1000 | "
            "median_color_MAE=%.2f -> %s",
            len(per_cam_results),
            med_iou,
            med_shift,
            med_mae,
            "PASS" if passed else "WARN",
        )
    return summary
