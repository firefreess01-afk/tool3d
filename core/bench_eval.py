"""Evaluate the rigid-multiface improvements on virtual-bench cases (see core/synthetic_bench.py).

Per case and pose:
  1. current Stage 3 (``register_stl_to_tie_points``) on tie points made more realistic
     (extra noise + smooth SfM "bowl" warp) -> T_reg, error vs ground truth
  2. P1a silhouette refinement from T_reg with clean masks and with degraded masks
Then per case: P0 metrics (M1/M2/M3) on T_reg vs refined T, and P3a exposure harmonisation
(estimated gains vs injected ones, M3 before/after).

    python -m core.bench_eval <bench_root> [--cases ...] [--cloudcompare EXE]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from core.multipose_consistency import evaluate_multipose, load_stl, load_views, stl_raycaster, write_report
from core.pose_exposure import harmonize_pose_photos, solve_pose_gains
from core.silhouette_refine import refine_pose_by_silhouette
from core.synthetic_bench import apply_T, pose_error


def realistic_tie_points(src_ply: Path, dst_ply: Path, T_gt: np.ndarray, diag: float, noise_mm: float, warp_mm: float, seed: int) -> None:
    import open3d as o3d

    rng = np.random.default_rng(seed)
    pts = np.asarray(o3d.io.read_point_cloud(str(src_ply)).points, dtype=np.float64)
    p = apply_T(T_gt, pts)
    L = 2.0 * diag
    ph = rng.uniform(0, 2 * math.pi, size=3)
    warp = np.stack([np.sin(2 * math.pi * p[:, (k + 1) % 3] / L + ph[k]) for k in range(3)], axis=1) * warp_mm
    p = p + warp + rng.normal(scale=noise_mm, size=p.shape)
    q = apply_T(np.linalg.inv(T_gt), p)
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(q)
    dst_ply.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(dst_ply), pc)


def degrade_masks(cameras_json: Path, out_dir: Path, seed: int, n_bitten: int = 2) -> Path:
    """Copies of a pose's masks with realistic segmentation errors; returns a new cameras.json."""
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    data = json.loads(cameras_json.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cams = data["cameras"]
    bitten = set(rng.choice(len(cams), size=min(n_bitten, len(cams)), replace=False).tolist())
    for i, cam in enumerate(cams):
        with Image.open(cam["mask_path"]) as im:
            m = np.asarray(im.convert("L")) > 127
        # per-camera bias: grow/shrink 0-1 px, then wobbly boundary (+-1 px, smooth)
        b = int(rng.integers(-1, 2))
        if b > 0:
            m = ndimage.binary_dilation(m, iterations=b)
        elif b < 0:
            m = ndimage.binary_erosion(m, iterations=-b)
        sd = ndimage.distance_transform_edt(m) - ndimage.distance_transform_edt(~m)
        wob = ndimage.gaussian_filter(rng.normal(size=m.shape), 6.0)
        wob = wob / (wob.std() + 1e-9) * 0.8
        m = (sd + wob) > 0
        if i in bitten:  # a chunk of the object missing from the mask (bad segmentation)
            ys, xs = np.nonzero(m)
            if len(ys):
                y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
                hh, ww = max(2, (y1 - y0) // 3), max(2, (x1 - x0) // 3)
                yy = int(rng.integers(y0, max(y0 + 1, y1 - hh)))
                xx = int(rng.integers(x0, max(x0 + 1, x1 - ww)))
                m[yy : yy + hh, xx : xx + ww] = False
        dst = out_dir / Path(cam["mask_path"]).name
        Image.fromarray((m * 255).astype(np.uint8)).save(dst)
        cam["mask_path"] = str(dst.resolve())
    out_json = out_dir.parent / "cameras_noisy_masks.json"
    out_json.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return out_json


def _err(T: np.ndarray, T_gt: np.ndarray, V: np.ndarray) -> dict[str, float]:
    return {k: round(float(v), 4) for k, v in pose_error(T, T_gt, V).items()}


def evaluate_case(case: Path, config: dict[str, Any], tie_noise_mm: float, tie_warp_mm: float, logger: logging.Logger) -> dict[str, Any]:
    from core.multiface_orchestrator import cap_bulk_camera_disable
    from core.registration import register_stl_to_tie_points

    truth = json.loads((case / "truth.json").read_text(encoding="utf-8"))
    stl = Path(truth["stl_path"])
    V, F = load_stl(stl)
    rc = stl_raycaster(V, F)
    lo, hi = V.min(axis=0), V.max(axis=0)
    centre, radius = 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo))
    ev = case / "_eval"
    out: dict[str, Any] = {"case": truth["name"], "diag_mm": 2 * radius, "poses": {}}
    T_reg, T_ref, excl_reg, excl_ref = {}, {}, {}, {}
    for i, p in enumerate(truth["poses"]):
        pid = p["pose_id"]
        pdir = Path(p["dir"])
        T_gt = np.array(p["T_ms_to_stl_gt"])
        tie = ev / pid / "tie_points_realistic.ply"
        realistic_tie_points(pdir / "tie_points.ply", tie, T_gt, 2 * radius, tie_noise_mm, tie_warp_mm, seed=100 + i)
        t0 = time.time()
        try:
            m = register_stl_to_tie_points(stl, tie, pdir / "cameras.json", ev / pid / "reg", config, logger=logger)
            T_reg[pid] = np.load(m["T_ms_to_stl_path"])
            audit = m.get("silhouette_audit", {})
            reg_bad = audit.get("bad_cameras", [])
            excl_reg[pid] = cap_bulk_camera_disable(reg_bad, audit.get("audited_cameras"), pid)
            reg_info = {"error": _err(T_reg[pid], T_gt, V), "sec": round(time.time() - t0, 1), "iou_median": audit.get("median_iou"),
                        "iou_flagged": len(reg_bad), "iou_flagged_true_bad": len(set(reg_bad) & set(p["bad_cameras"]))}
        except Exception as exc:  # registration failure is itself a result
            logger.warning("registration failed on %s/%s: %s", truth["name"], pid, exc)
            out["poses"][pid] = {"registration_failed": str(exc)}
            continue
        views = load_views(pdir / "cameras.json")
        t0 = time.time()
        ref = refine_pose_by_silhouette(rc, views, T_reg[pid], centre, radius)
        T_ref[pid] = ref["T"]
        excl_ref[pid] = sorted(ref["rejected_cameras"])
        noisy_json = degrade_masks(pdir / "cameras.json", ev / pid / "masks_noisy", seed=200 + i)
        ref_n = refine_pose_by_silhouette(rc, load_views(noisy_json), T_reg[pid], centre, radius)
        out["poses"][pid] = {
            "registration": reg_info,
            "p1a_clean": {"error": _err(ref["T"], T_gt, V), "applied": ref["applied"], "sec": round(time.time() - t0, 1),
                          "m1_before_px": ref["before"].get("median_px"), "m1_after_px": ref["after"].get("median_px"),
                          "rejected": excl_ref[pid], "true_bad": p["bad_cameras"]},
            "p1a_noisy_masks": {"error": _err(ref_n["T"], T_gt, V), "applied": ref_n["applied"],
                                "m1_before_px": ref_n["before"].get("median_px"), "m1_after_px": ref_n["after"].get("median_px"),
                                "rejected": sorted(ref_n["rejected_cameras"])},
        }
        logger.info("%s %s: reg %.3f mm -> P1a %.3f mm (noisy masks %.3f mm)", truth["name"], pid,
                    out["poses"][pid]["registration"]["error"]["surface_mean_mm"],
                    out["poses"][pid]["p1a_clean"]["error"]["surface_mean_mm"],
                    out["poses"][pid]["p1a_noisy_masks"]["error"]["surface_mean_mm"])

    pids = [p["pose_id"] for p in truth["poses"] if p["pose_id"] in T_reg]
    if len(pids) >= 2:
        cj = {p["pose_id"]: Path(p["dir"]) / "cameras.json" for p in truth["poses"]}
        before = evaluate_multipose(stl, [(k, cj[k], T_reg[k]) for k in pids], exclude=excl_reg, logger=logger)
        after = evaluate_multipose(stl, [(k, cj[k], T_ref[k]) for k in pids], exclude=excl_ref, logger=logger)
        write_report(before, ev / "metrics_before.json")
        write_report(after, ev / "metrics_after_p1a.json")
        out["metrics_before"] = before["summary"]
        out["metrics_after_p1a"] = after["summary"]
        # P3a: gains from the refined poses' shared colours.
        stats = {k: v["m3_colour"] for k, v in after["pairs"].items()}
        sol = solve_pose_gains(pids, stats)
        gt_gain = {p["pose_id"]: p["exposure_gain"] for p in truth["poses"]}
        resid_before = float(np.std([math.log(gt_gain[k]) for k in pids]))
        resid_after = float(np.std([math.log(gt_gain[k] * sol["gains"][k]) for k in pids]))
        harm = []
        for k in pids:
            hj = ev / k / "cameras_harmonized.json"
            harmonize_pose_photos(cj[k], sol["gains"][k], sol["wb_rgb"][k], ev / k / "photos_harmonized", hj)
            harm.append((k, hj, T_ref[k]))
        m3h = evaluate_multipose(stl, harm, exclude=excl_ref, do_m1=False, do_m2=False, logger=logger)
        out["p3a"] = {
            "gains": sol["gains"],
            "wb_rgb": sol["wb_rgb"],
            "injected_gain": {k: gt_gain[k] for k in pids},
            "exposure_spread_log_before": resid_before,
            "exposure_spread_log_after": resid_after,
            "m3_delta_e_before": after["summary"]["m3_delta_e"],
            "m3_delta_e_after": m3h["summary"]["m3_delta_e"],
        }
    (ev / "result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def summary_table(results: list[dict[str, Any]]) -> str:
    lines = [
        "| Vật | ĐK hiện tại (mm, TB/max tư thế) | + P1a mask sạch (mm) | + P1a mask nhiễu (mm) | M1 trước→sau (px) | M2 trước→sau (mm) | ΔE trước→sau P3a |",
        "|---|---|---|---|---|---|---|",
    ]

    def agg(r: dict[str, Any], key: str) -> str:
        vals = [p[key]["error"]["surface_mean_mm"] for p in r["poses"].values() if key in p]
        return f"{np.mean(vals):.3f} / {np.max(vals):.3f}" if vals else "n/a"

    def fmt(x: Any, nd: int = 2) -> str:
        return "n/a" if x is None else f"{x:.{nd}f}"

    for r in results:
        mb, ma, p3 = r.get("metrics_before", {}), r.get("metrics_after_p1a", {}), r.get("p3a", {})
        lines.append(
            f"| {r['case'][:34]} | {agg(r, 'registration')} | {agg(r, 'p1a_clean')} | {agg(r, 'p1a_noisy_masks')} | "
            f"{fmt(mb.get('m1_median_px'))}→{fmt(ma.get('m1_median_px'))} | {fmt(mb.get('m2_median_mm'))}→{fmt(ma.get('m2_median_mm'))} | "
            f"{fmt(p3.get('m3_delta_e_before'), 1)}→{fmt(p3.get('m3_delta_e_after'), 1)} |"
        )
    return "\n".join(lines)


def _cli(argv: list[str] | None = None) -> int:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench_root", type=Path)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "config.yaml")
    ap.add_argument("--cloudcompare", type=str, default="")
    ap.add_argument("--tie-noise-mm", type=float, default=0.35)
    ap.add_argument("--tie-warp-mm", type=float, default=0.8)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log = logging.getLogger("bench_eval")
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    if a.cloudcompare:
        cfg.setdefault("cloudcompare", {})["executable"] = a.cloudcompare
    cases = a.cases or sorted(p.parent.name for p in a.bench_root.glob("*/truth.json"))
    results = []
    for name in cases:
        t0 = time.time()
        results.append(evaluate_case(a.bench_root / name, cfg, a.tie_noise_mm, a.tie_warp_mm, log))
        log.info("case %s done in %.0fs", name, time.time() - t0)
    table = summary_table(results)
    (a.bench_root / "_summary.md").write_text(table + "\n", encoding="utf-8")
    (a.bench_root / "_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
