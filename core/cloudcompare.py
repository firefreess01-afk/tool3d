"""CloudCompare 2.14+ CLI & GUI integration for the Agisoft + CloudCompare AI Agent 3D workflow.

Provides:
  1. `find_cloudcompare(config)`: Auto-detects `CloudCompare.exe` on Windows.
  2. `run_cloudcompare_icp(...)`: Headless `-SILENT -ICP -ADJUST_SCALE` Cloud-to-Mesh
     registration against the exact standard STL surface, parsing `*_REGISTRATION_MATRIX*.txt`
     and CloudCompare's official RMS/inlier metrics from `-LOG_FILE`.
  3. `run_cloudcompare_hitl(...)`: Optional interactive fallback launching CloudCompare GUI
     pre-loaded with the STL & Tie Points so an operator can use CloudCompare's native
     Point-Pair Picking / ICP tool and hand the aligned result straight back to the pipeline.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

from core.system_info import find_cloudcompare_info


DEFAULT_CC_PATHS = [
    Path(r"C:\Program Files\CloudCompare\CloudCompare.exe"),
    Path(r"C:\Program Files (x86)\CloudCompare\CloudCompare.exe"),
    Path(r"C:\Program Files\CloudCompareStereo\CloudCompare.exe"),
]


def find_cloudcompare(config: dict[str, Any]) -> Path | None:
    exe, _ = find_cloudcompare_info(config)
    if exe is not None:
        return exe
    for cand in DEFAULT_CC_PATHS:
        if cand.exists():
            return cand
    return None


def _parse_cc_matrix_txt(txt_path: Path) -> np.ndarray:
    rows: list[list[float]] = []
    for line in txt_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) == 4:
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
        if len(rows) == 4:
            break
    if len(rows) != 4:
        raise ValueError(f"Could not parse 4x4 matrix from CloudCompare file: {txt_path}")
    return np.asarray(rows, dtype=np.float64)


def _parse_cc_icp_log(log_path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {}
    if not log_path.exists():
        return info
    text = log_path.read_text(encoding="utf-8", errors="replace")
    m_rms = re.search(r"RMS:\s*([0-9.eE+-]+)", text)
    if m_rms:
        info["cc_rms_mm"] = float(m_rms.group(1))
    m_pts = re.search(r"Number of points used for final step:\s*(\d+)", text)
    if m_pts:
        info["cc_final_points"] = int(m_pts.group(1))
    m_sec = re.search(r"Registration done in\s*([0-9.]+)\s*sec", text)
    if m_sec:
        info["cc_icp_seconds"] = float(m_sec.group(1))
    return info


def run_cloudcompare_icp(
    tie_points_ply: Path,
    stl_path: Path,
    T_ms_to_stl_init: np.ndarray,
    work_dir: Path,
    config: dict[str, Any],
    logger: logging.Logger | None = None,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Run CloudCompare CLI `-ICP -ADJUST_SCALE` on pre-aligned Tie Points -> STL mesh.

    Note: In CloudCompare 2.13/2.14 CLI, `-MIN_ERROR_DIFF` and `-ITER` are mutually
    exclusive; we use `-MIN_ERROR_DIFF` so ICP stops cleanly upon convergence.
    """
    cc_cfg = config.get("cloudcompare", {})
    backend = str(cc_cfg.get("icp_backend", "auto")).lower()
    if backend == "python":
        return None

    cc_exe = find_cloudcompare(config)
    if cc_exe is None:
        if backend == "cloudcompare":
            raise FileNotFoundError(
                "cloudcompare.icp_backend='cloudcompare' requested, but CloudCompare.exe was not found."
            )
        if logger:
            logger.info(
                "CloudCompare.exe not installed on this machine; using built-in Python Cloud-to-Mesh ICP."
            )
        return None

    cc_dir = Path(work_dir) / "cc_icp_tmp"
    if cc_dir.exists():
        shutil.rmtree(cc_dir, ignore_errors=True)
    cc_dir.mkdir(parents=True, exist_ok=True)

    # Pre-transform tie points by T_ms_to_stl_init into approximate STL mm space
    pcd = o3d.io.read_point_cloud(str(tie_points_ply))
    pts = np.asarray(pcd.points, dtype=np.float64)
    pts_init = (T_ms_to_stl_init[:3, :3] @ pts.T).T + T_ms_to_stl_init[:3, 3]
    pcd_init = o3d.geometry.PointCloud()
    pcd_init.points = o3d.utility.Vector3dVector(pts_init)

    src_ply = cc_dir / "tp_init.ply"
    log_path = cc_dir / "cloudcompare_icp.log"
    o3d.io.write_point_cloud(str(src_ply), pcd_init, write_ascii=False)

    overlap = int(cc_cfg.get("icp_overlap_percent", 90))
    min_err_diff = str(cc_cfg.get("icp_min_error_diff", "1e-5"))
    sample_limit = int(cc_cfg.get("icp_random_sampling_limit", 25000))
    timeout_s = int(cc_cfg.get("timeout_seconds", 300))

    cmd = [
        str(cc_exe),
        "-SILENT",
        "-LOG_FILE", str(log_path),
        "-NO_TIMESTAMP",
        "-AUTO_SAVE", "OFF",
        "-O", str(src_ply),
        "-O", str(stl_path),
        "-ICP",
        "-ADJUST_SCALE",
        "-OVERLAP", str(overlap),
        "-MIN_ERROR_DIFF", min_err_diff,
        "-RANDOM_SAMPLING_LIMIT", str(sample_limit),
        "-C_EXPORT_FMT", "PLY",
        "-SAVE_CLOUDS",
    ]
    if logger:
        logger.info(
            "Running CloudCompare CLI ICP (overlap=%d%%, min_err=%s, samples=%d)...",
            overlap,
            min_err_diff,
            sample_limit,
        )

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cc_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        if logger:
            logger.warning(
                "CloudCompare CLI ICP timed out after %ds; falling back gracefully to Python Cloud-to-Mesh ICP.",
                timeout_s,
            )
        return None
    cc_stats = _parse_cc_icp_log(log_path)
    cc_stats["cc_log_path"] = str(log_path)

    if proc.returncode != 0:
        if logger:
            logger.warning(
                "CloudCompare CLI exited with code %d; falling back to Python ICP. Check %s",
                proc.returncode,
                log_path,
            )
        return None

    # Parse CloudCompare's exact saved 4x4 transformation matrix file
    mat_files = sorted(cc_dir.glob("*REGISTRATION_MATRIX*.txt"))
    if mat_files:
        T_delta = _parse_cc_matrix_txt(mat_files[-1])
        T_refined = T_delta @ T_ms_to_stl_init
        cc_stats["cc_matrix_file"] = str(mat_files[-1])
        if logger:
            logger.info(
                "CloudCompare CLI ICP succeeded in %.2fs | RMS=%.4f mm | pts=%s",
                float(cc_stats.get("cc_icp_seconds", 0.0)),
                float(cc_stats.get("cc_rms_mm", -1.0)),
                cc_stats.get("cc_final_points", "n/a"),
            )
        return T_refined, cc_stats

    # Fallback: recover exact transform from CloudCompare's saved registered PLY
    reg_plys = [p for p in sorted(cc_dir.glob("tp_init*.ply")) if p.name != src_ply.name]
    if reg_plys:
        from core.hitl_picker import umeyama_similarity

        pcd_out = o3d.io.read_point_cloud(str(reg_plys[-1]))
        pts_out = np.asarray(pcd_out.points, dtype=np.float64)
        if len(pts_out) == len(pts_init):
            step = max(1, len(pts_init) // 5000)
            T_delta = umeyama_similarity(pts_init[::step], pts_out[::step])
            T_refined = T_delta @ T_ms_to_stl_init
            if logger:
                logger.info("CloudCompare CLI ICP succeeded (recovered from %s).", reg_plys[-1].name)
            return T_refined, cc_stats

    if logger:
        logger.warning("CloudCompare CLI produced no registration output; falling back to Python ICP.")
    return None


def run_cloudcompare_hitl(
    stl_path: Path,
    tie_points_ply: Path,
    work_dir: Path,
    config: dict[str, Any],
    logger: logging.Logger | None = None,
) -> np.ndarray:
    """Launch CloudCompare GUI for interactive Point-Pair Picking + ICP HITL fallback.

    Opens both `tie_points_ply` (to align) and `stl_path` (reference). The user aligns
    the cloud onto the STL in CloudCompare, saves the aligned cloud as
    `<work_dir>/cc_hitl_aligned.ply` (or saves the 4x4 matrix as `cc_hitl_matrix.txt`),
    and closes CloudCompare; this function recovers exact `T_ms_to_stl`.
    """
    cc_exe = find_cloudcompare(config)
    if cc_exe is None:
        raise FileNotFoundError("CloudCompare.exe not found for CloudCompare HITL mode.")

    work_dir = Path(work_dir)
    out_ply = work_dir / "cc_hitl_aligned.ply"
    out_mat = work_dir / "cc_hitl_matrix.txt"
    for p in (out_ply, out_mat):
        if p.exists():
            p.unlink()

    banner = (
        "\n======================================================================\n"
        "  CLOUDCOMPARE GUI HITL ALIGNMENT\n"
        f"  1) CloudCompare is opening with:\n"
        f"       - Reference (fixed): {stl_path.name}\n"
        f"       - To align (moving): {tie_points_ply.name}\n"
        "  2) Use Tools -> Registration -> Align (point pairs picking) + Fine ICP (Adjust scale).\n"
        f"  3) Save the aligned cloud to:\n"
        f"       {out_ply}\n"
        f"     (OR copy the 4x4 matrix from Console into: {out_mat})\n"
        "  4) Close CloudCompare to resume the pipeline automatically.\n"
        "======================================================================\n"
    )
    print(banner, flush=True)
    if logger:
        logger.info("Launching CloudCompare GUI for HITL registration...")

    subprocess.run([str(cc_exe), str(stl_path), str(tie_points_ply)], check=False)

    if out_mat.exists():
        T_mat = _parse_cc_matrix_txt(out_mat)
        if logger:
            logger.info("Loaded manual CloudCompare 4x4 matrix from %s", out_mat)
        return T_mat

    if out_ply.exists():
        from core.hitl_picker import umeyama_similarity

        pcd_orig = o3d.io.read_point_cloud(str(tie_points_ply))
        pcd_aligned = o3d.io.read_point_cloud(str(out_ply))
        pts_a = np.asarray(pcd_orig.points, dtype=np.float64)
        pts_b = np.asarray(pcd_aligned.points, dtype=np.float64)
        if len(pts_a) != len(pts_b):
            raise RuntimeError(
                f"Point count mismatch between {tie_points_ply.name} ({len(pts_a)}) "
                f"and {out_ply.name} ({len(pts_b)}). Save without subsampling."
            )
        step = max(1, len(pts_a) // 5000)
        T_mat = umeyama_similarity(pts_a[::step], pts_b[::step])
        if logger:
            logger.info("Recovered exact T_ms_to_stl from CloudCompare GUI output %s", out_ply)
        return T_mat

    raise RuntimeError(
        f"CloudCompare closed without saving {out_ply.name} or {out_mat.name}. "
        "Re-run with --resume --force-hitl."
    )
