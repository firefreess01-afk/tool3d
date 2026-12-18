"""One normalized view of every quality number an output folder already records.

``get_metrics(output_dir)`` reads ``report.json`` (all 6 artifact modes, both engines),
``qa_agent_review.json`` and, optionally, cheap statistics of the master texture, and
returns a stable, flat-ish dict plus a list of pass/warn/fail ``checks``.

``compare_metrics(before, after)`` tells whether a post-processing step improved or
regressed the artifact - the basis for keep-or-rollback decisions.

CLI::

    python -m core.metrics <output_dir> [--no-texture-stats]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Thresholds (kept in one place; mirror the values used across the pipeline).
THRESHOLDS = {
    "min_silhouette_iou": 0.85,  # real_qa pass bar / registration audit
    "warn_silhouette_iou": 0.90,
    "max_shift_px_per_1000": 4.0,  # real_qa pass bar
    "min_aligned_ratio": 0.90,
    "min_painted_ratio": 0.95,
    "max_texture_dark_pct": 8.0,  # % of opaque texels with luminance < 40 (shadows / table bleed)
}

# Allowed drift for "same artifact, different version" comparisons.
REGRESSION_TOLERANCE = {
    "silhouette_iou": 0.01,
    "painted_ratio": 0.005,
    "texture_dark_pct": 0.5,
    "texture_mean_sat": 0.03,  # hue/saturation must stay put (colour fidelity rule)
}


def _f(x: Any) -> float | None:
    try:
        if x is None:
            return None
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _load_json(p: Path) -> dict[str, Any]:
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}


def _master_files(output_dir: Path) -> dict[str, Path | None]:
    objs = sorted(output_dir.glob("*.obj"))
    masters = [p for p in objs if not p.stem.lower().endswith(("_view", "_watertight"))]
    master = masters[0] if masters else None
    tex: Path | None = None
    if master is not None:
        mtl = master.with_suffix(".mtl")
        if mtl.is_file():
            for line in mtl.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if s.startswith("map_Kd "):
                    cand = output_dir / s[len("map_Kd ") :].strip()
                    if cand.is_file():
                        tex = cand
                        break
        if tex is None and master.with_suffix(".png").is_file():
            tex = master.with_suffix(".png")
    glbs = sorted(output_dir.glob("*.glb"))
    return {"master_obj": master, "texture": tex, "glb": glbs[0] if glbs else None}


def texture_stats(tex_path: Path, max_side: int = 2048) -> dict[str, Any]:
    """Cheap colour statistics of a texture (downsampled), ignoring transparent / pure-black gutter texels."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(tex_path) as im:
        im.draft("RGB", (max_side, max_side))  # fast path for JPEG
        has_alpha = "A" in im.getbands()
        im = im.convert("RGBA") if has_alpha else im.convert("RGB")
        im.thumbnail((max_side, max_side))
        arr = np.asarray(im, dtype=np.float32)
    rgb = arr[:, :, :3]
    valid = rgb.sum(axis=2) > 6.0  # skip empty UV gutter
    if arr.shape[2] == 4:
        valid &= arr[:, :, 3] > 8
    px = rgb[valid]
    if px.size == 0:
        return {"coverage_pct": 0.0}
    lum = 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]
    mx = px.max(axis=1)
    mn = px.min(axis=1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    return {
        "coverage_pct": round(100.0 * float(valid.mean()), 2),
        "mean_rgb": [round(float(v), 1) for v in px.mean(axis=0)],
        "mean_lum": round(float(lum.mean()), 2),
        "p05_lum": round(float(np.percentile(lum, 5)), 2),
        "p95_lum": round(float(np.percentile(lum, 95)), 2),
        "dark_pct": round(100.0 * float((lum < 40.0).mean()), 3),
        "clipped_pct": round(100.0 * float((mx >= 254.0).mean()), 3),
        "mean_sat": round(float(sat.mean()), 4),
    }


def _registration_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    poses = report.get("poses_alignment_and_registration")
    if isinstance(poses, list) and poses:
        for i, p in enumerate(poses):
            if not isinstance(p, dict):
                continue
            al = p.get("align", {}) or {}
            rg = p.get("registration", {}) or {}
            sil = rg.get("silhouette_audit", {}) if isinstance(rg.get("silhouette_audit"), dict) else {}
            rows.append(
                {
                    "pose": p.get("pose_id") or f"pose_{i + 1}",
                    "aligned_ratio": _f(al.get("aligned_ratio")),
                    "aligned_cameras": al.get("aligned_cameras"),
                    "total_photos": al.get("total_photos"),
                    "disabled_blurry": al.get("disabled_blurry"),
                    "mean_image_quality": _f(al.get("mean_image_quality")),
                    "tie_points": al.get("tie_points_count"),
                    # `silhouette_audit` holds the post-warp audit for soft-deformable poses
                    # (multiface_orchestrator moves the rigid one to `silhouette_audit_pre_warp`);
                    # `global_silhouette_iou` is always the rigid pre-warp value.
                    "silhouette_iou": _f(sil.get("median_iou")) or _f(rg.get("global_silhouette_iou")),
                    "silhouette_iou_min": _f(sil.get("min_iou")),
                    "post_warp": isinstance(rg.get("silhouette_audit_pre_warp"), dict),
                    "median_error_mm": _f(rg.get("median_error_mm")),
                    "inlier_rmse_mm": _f(rg.get("inlier_rmse_mm")),
                    "fitness": _f(rg.get("fitness")),
                }
            )
        return rows
    # Single-pose `rigid` layout
    al = report.get("stage2_metashape_align", {}) or {}
    rg = report.get("stage3_registration", {}) or {}
    if al or rg:
        sil = rg.get("silhouette_audit", {}) if isinstance(rg.get("silhouette_audit"), dict) else {}
        rows.append(
            {
                "pose": "pose_1",
                "aligned_ratio": _f(al.get("aligned_ratio")),
                "aligned_cameras": al.get("aligned_cameras"),
                "total_photos": al.get("total_photos"),
                "disabled_blurry": al.get("disabled_blurry"),
                "mean_image_quality": _f(al.get("mean_image_quality")),
                "tie_points": al.get("tie_points_count"),
                "silhouette_iou": _f(sil.get("median_iou")) or _f(rg.get("global_silhouette_iou")),
                "silhouette_iou_min": _f(sil.get("min_iou")),
                "median_error_mm": _f(rg.get("median_error_mm")),
                "inlier_rmse_mm": _f(rg.get("inlier_rmse_mm")),
                "fitness": _f(rg.get("fitness")),
            }
        )
    return rows


def _check(checks: list[dict[str, Any]], key: str, status: str, value: Any, detail: str) -> None:
    checks.append({"key": key, "status": status, "value": value, "detail": detail})


def get_metrics(output_dir: Path, include_texture_stats: bool = True) -> dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    report = _load_json(output_dir / "report.json")
    review = _load_json(output_dir / "qa_agent_review.json")
    files = _master_files(output_dir)

    verif_root = report.get("stage5_verification", {}) or {}
    verif = verif_root.get("verification", {}) if isinstance(verif_root.get("verification"), dict) else {}
    real_qa = verif_root.get("real_photo_qa") if isinstance(verif_root.get("real_photo_qa"), dict) else {}
    tex_proj = report.get("stage4_texture_projection", {}) or {}
    blend = (tex_proj.get("uv_blend_reports") or [{}])[0] if isinstance(tex_proj.get("uv_blend_reports"), list) else {}
    fill_stats = tex_proj.get("dominant_fill_stats") if isinstance(tex_proj.get("dominant_fill_stats"), list) else []
    web = tex_proj.get("web_glb_info", {}) or {}
    stl_free = report.get("stage2_stl_free_merge", {}) or {}
    ortho = stl_free.get("ortho_match", {}) if isinstance(stl_free.get("ortho_match"), dict) else {}

    m: dict[str, Any] = {
        "output_dir": str(output_dir),
        "has_report": bool(report),
        "artifact_type": report.get("artifact_type", "unknown") if report else "unknown",
        "engine": report.get("photogrammetry_engine"),
        "pipeline_status": report.get("status"),
        "files": {
            k: ({"path": str(v), "mb": round(v.stat().st_size / 1048576, 2)} if v is not None else None)
            for k, v in files.items()
        },
        "geometry": {
            "verification_passed": verif.get("passed"),
            "max_bbox_size_error_mm": _f(verif.get("max_bbox_size_error_mm")),
            "centroid_error_mm": _f(verif.get("centroid_error_mm")),
            "bbox_center_error_mm": _f(verif.get("bbox_center_error_mm")),
            "tolerance_bbox_mm": _f(verif.get("tolerance_bbox_mm")),
            "face_count": verif_root.get("face_count"),
            "restored_bbox_size": verif_root.get("restored_bbox_size"),
        },
        "registration": _registration_rows(report),
        "texture": {
            "painted_ratio": _f(blend.get("painted_ratio")) if isinstance(blend, dict) else None,
            "max_empty_ratio": max((_f(s.get("empty_ratio")) or 0.0 for s in fill_stats if isinstance(s, dict)), default=None),
            "texture_size": web.get("texture_size"),
        },
        "real_photo_qa": {
            k: real_qa.get(k)
            for k in ("evaluated_views", "median_iou", "median_color_mae", "median_shift_px_per_1000", "passed")
        }
        if real_qa
        else None,
        "stl_free": {
            "silhouette_iou": _f(ortho.get("silhouette_iou")),
            "embroidery_ncc": _f(ortho.get("embroidery_ncc")),
            "ransac_rms_px": _f(ortho.get("ransac_rms_px")),
            "is_watertight": stl_free.get("is_watertight"),
        }
        if stl_free
        else None,
        "web_glb": {k: web.get(k) for k in ("faces", "texture_size", "size_mb")} if web else None,
        "qa_review": {
            k: review.get(k) for k in ("status", "score", "cap_applied", "recommended_action", "reviewed_at")
        }
        if review
        else None,
        "texture_stats": None,
    }
    if include_texture_stats and files["texture"] is not None:
        try:
            m["texture_stats"] = texture_stats(files["texture"])
        except Exception as exc:  # corrupted / unsupported image must not break the metrics call
            m["texture_stats"] = {"error": str(exc)}

    # ---------------- checks ----------------
    checks: list[dict[str, Any]] = []
    T = THRESHOLDS
    if not report:
        _check(checks, "report", "fail", None, "Không có report.json")
    else:
        if report.get("status") not in (None, "SUCCESS", "DONE"):
            _check(checks, "pipeline_status", "fail", report.get("status"), "Pipeline không kết thúc SUCCESS")
    gp = m["geometry"]["verification_passed"]
    if gp is not None:
        _check(
            checks,
            "geometry_vs_stl",
            "pass" if gp else "fail",
            m["geometry"]["max_bbox_size_error_mm"],
            f"Sai số bbox so với STL (dung sai {m['geometry']['tolerance_bbox_mm']} mm)",
        )
    for r in m["registration"]:
        iou = r["silhouette_iou"]
        if iou is not None:
            st = "fail" if iou < T["min_silhouette_iou"] else "warn" if iou < T["warn_silhouette_iou"] else "pass"
            _check(checks, f"silhouette_iou:{r['pose']}", st, round(iou, 4), "Silhouette IoU sau khi khớp")
        ar = r["aligned_ratio"]
        if ar is not None:
            _check(
                checks,
                f"aligned_ratio:{r['pose']}",
                "pass" if ar >= T["min_aligned_ratio"] else "warn",
                round(ar, 4),
                "Tỷ lệ camera align được",
            )
    pr = m["texture"]["painted_ratio"]
    if pr is not None:
        _check(checks, "painted_ratio", "pass" if pr >= T["min_painted_ratio"] else "warn", pr, "Tỷ lệ UV được phủ màu")
    if m["real_photo_qa"]:
        rq = m["real_photo_qa"]
        _check(
            checks,
            "real_photo_qa",
            "pass" if rq.get("passed") else "warn",
            {"iou": rq.get("median_iou"), "shift": rq.get("median_shift_px_per_1000")},
            "So khớp với ảnh chụp thật",
        )
    ts = m["texture_stats"] or {}
    if ts.get("dark_pct") is not None:
        _check(
            checks,
            "texture_dark_pct",
            "pass" if ts["dark_pct"] <= T["max_texture_dark_pct"] else "warn",
            ts["dark_pct"],
            "Tỷ lệ texel quá tối (bóng đổ / lem nền bàn)",
        )
    if files["master_obj"] is None:
        _check(checks, "master_obj", "fail", None, "Không tìm thấy Master OBJ")
    if files["glb"] is None:
        _check(checks, "web_glb", "warn", None, "Chưa có Web GLB")

    m["checks"] = checks
    m["overall"] = (
        "fail"
        if any(c["status"] == "fail" for c in checks)
        else "warn"
        if any(c["status"] == "warn" for c in checks)
        else "pass"
    )
    return m


def compare_metrics(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Return deltas and whether ``after`` regressed relative to ``before``."""
    tol = REGRESSION_TOLERANCE
    deltas: dict[str, Any] = {}
    regressions: list[str] = []
    improvements: list[str] = []

    def _cmp(name: str, a: float | None, b: float | None, higher_is_better: bool, t: float) -> None:
        if a is None or b is None:
            return
        d = round(b - a, 5)
        deltas[name] = {"before": a, "after": b, "delta": d}
        worse = (d < -t) if higher_is_better else (d > t)
        better = (d > t) if higher_is_better else (d < -t)
        if worse:
            regressions.append(name)
        elif better:
            improvements.append(name)

    rb = {r["pose"]: r for r in before.get("registration", [])}
    for r in after.get("registration", []):
        if r["pose"] in rb:
            _cmp(f"silhouette_iou:{r['pose']}", rb[r["pose"]]["silhouette_iou"], r["silhouette_iou"], True, tol["silhouette_iou"])
    _cmp(
        "painted_ratio",
        (before.get("texture") or {}).get("painted_ratio"),
        (after.get("texture") or {}).get("painted_ratio"),
        True,
        tol["painted_ratio"],
    )
    tb, ta = before.get("texture_stats") or {}, after.get("texture_stats") or {}
    _cmp("texture_dark_pct", tb.get("dark_pct"), ta.get("dark_pct"), False, tol["texture_dark_pct"])
    if tb.get("mean_sat") is not None and ta.get("mean_sat") is not None:
        d = round(ta["mean_sat"] - tb["mean_sat"], 5)
        deltas["texture_mean_sat"] = {"before": tb["mean_sat"], "after": ta["mean_sat"], "delta": d}
        if abs(d) > tol["texture_mean_sat"]:
            regressions.append("texture_mean_sat")  # colour fidelity: saturation must not drift either way
    gb, ga = (before.get("geometry") or {}).get("verification_passed"), (after.get("geometry") or {}).get("verification_passed")
    if gb is True and ga is False:
        regressions.append("geometry_vs_stl")
    sev = {"pass": 0, "warn": 1, "fail": 2}
    if sev.get(after.get("overall", "pass"), 0) > sev.get(before.get("overall", "pass"), 0):
        regressions.append("overall")

    return {
        "deltas": deltas,
        "regressions": sorted(set(regressions)),
        "improvements": sorted(set(improvements)),
        "regressed": bool(regressions),
    }


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m core.metrics")
    ap.add_argument("output_dir")
    ap.add_argument("--no-texture-stats", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(get_metrics(Path(a.output_dir), include_texture_stats=not a.no_texture_stats), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
