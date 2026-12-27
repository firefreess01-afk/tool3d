"""Smart Automated Project Backup / Export for Cloud PC -> Google Drive Desktop & Web.

Automatically scans `output_*` directories, groups multi-version runs of the same
artifact (defaulting to the latest valid version), strips 85-90% of duplicate /
regeneratable scratch files (`jpg/`, `_agisoft_backup/`, `model/`, huge intermediate
OBJs in `work/`), and exports ONLY the files required to:
  - Review & deliver (GLB, View OBJ, 6-view QA, report, config)
  - Hand-edit texture in Blender (`*_polish.blend` + `work/polish/` + re-export `.bat`)
  - Hand-edit in Agisoft Metashape (`*.psx` + `*.files/`)
  - Let Agent / Panel `--resume` fix or re-blend in minutes without re-aligning
    (`work/state.json`, `work/poses_manifest.json`, `work/pose_k/project.psx` +
     `project.files/`, `cameras.json`, `T_ms_to_stl.npy`, `T_total.npy`,
     `camera_iou.json`, `tie_points.ply`, `tex_pose_*.png`, `ortho_*`, `thin_*`).

Supports two zero-CPU-bottleneck export modes:
  - `folder`: Incremental folder sync (skips unchanged files by size+mtime) — ideal
    for Google Drive Desktop mounted drives or external SSD/NAS.
  - `zip_store`: One uncompressed `.zip` (`ZIP_STORED`) per artifact at disk speed
    (300-600 MB/s) — ideal for drag-and-drop upload to Google Drive Web.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import sys
import threading
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from core.backup_final import FINAL_PRESET, final_rank, plan_final, psx_missing_photos, read_final_versions
from core.source_pack import MANIFEST as SOURCE_MANIFEST
from core.source_pack import link_manifest

# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

BACKUP_PRESETS: dict[str, dict[str, str]] = {
    "post_edit": {
        "id": "post_edit",
        "label": "Hậu kỳ sẵn sàng — Chuyển máy làm tiếp Blender & Panel (khuyên dùng)",
        "description": (
            "Đủ trọn bộ để tải sang máy mới làm hậu kỳ ngay mà KHÔNG cần input gốc hay Agisoft: "
            "GLB, View OBJ, QA 6 góc, Master OBJ/MTL/PNG 8K (cho Tab Hậu kỳ & xuất lại bước 4), "
            "Blender Polish (.blend + 8K edit + texture Clone từng mặt + .bat tự động đường dẫn tương đối). "
            "Tự nén nhanh file .obj text, bỏ jpg/, input/, model/ và dự án .psx."
        ),
    },
    "cloud_edit": {
        "id": "cloud_edit",
        "label": "Cloud PC siêu gọn — Nhẹ nhất (~5 GB, giữ align Agent & Blender)",
        "description": (
            "Tiết kiệm ~95%! Giữ GLB, View OBJ, QA 6 góc, Blender Polish (.blend + 8K edit), "
            "và dữ liệu align/khớp 3D từng tư thế (work/pose_k/project.psx + T_ms_to_stl.npy + texture từng mặt). "
            "Lưu ý: không gồm Master *_textured.obj nên sang máy mới không chạy trực tiếp Tab Hậu kỳ / bước 4."
        ),
    },
    "review_edit": {
        "id": "review_edit",
        "label": "Kèm sẵn dự án Agisoft .psx (mở sửa tay ngay trong Metashape)",
        "description": (
            "Toàn bộ gói Cloud siêu gọn + thêm dự án Agisoft gộp (*.psx + *.files) để mở thẳng trong Metashape. "
            "Vẫn tự động bỏ jpg/, input/, _agisoft_backup/, model/ và các file OBJ trung gian."
        ),
    },
    "final_edit": {
        "id": "final_edit",
        "label": "Bản cuối, sửa được — kèm ảnh gốc (lưu trữ lâu dài)",
        "description": (
            "Đủ để sửa tiếp trên máy khác mà không cần gì thêm: file giao, Master 8K, dự án Agisoft .psx kèm ảnh chụp và mask "
            "(tô lại texture được), Blender Polish, dữ liệu nguồn work/nguon + work/cach_dung*. Nặng nhất (khoảng 2-6 GB/món, phần lớn là ảnh). "
            "Chỉ bỏ bản sao và file trung gian dựng lại được. Khôi phục: python -m core.source_pack --restore <file.zip>."
        ),
    },
    "deliver_only": {
        "id": "deliver_only",
        "label": "Chỉ thành phẩm Web & QA (siêu nhẹ ~20-60 MB/món)",
        "description": (
            "Chỉ giữ GLB, View OBJ, ảnh QA 6 góc, STL dựng lại (nếu có), report.json và cấu hình (~1 GB cho cả 20 món)."
        ),
    },
}

DEFAULT_BACKUP_PRESET = "post_edit"

# Text-heavy extensions compressed quickly (compresslevel=1) in zip_store mode;
# binary/already-compressed formats (.png, .jpg, .glb, .blend, .zip) stay ZIP_STORED.
_FAST_COMPRESS_EXTS = {
    ".obj",
    ".mtl",
    ".ply",
    ".stl",
    ".json",
    ".yaml",
    ".yml",
    ".log",
    ".bat",
    ".py",
    ".txt",
}

# Exact top-level directory names that are always redundant / regeneratable
_ALWAYS_SKIP_TOP_DIRS = {
    "jpg",
    "input",
    "_agisoft_backup",
    "_versions",
    "model",
    "__pycache__",
}

# Sub-directories inside work/ that are huge scratch caches (regeneratable in minutes)
_SKIP_WORK_SUBDIR_NAMES = {
    "masks_eroded",
    "cc_icp_tmp",
    "project_multiface.files",
    "project_shared_uv_tex.files",
    "master_uv.files",
    "__pycache__",
}

# Filename patterns inside work/ to always exclude (multi-hundred-MB scratch meshes/projects)
_SKIP_WORK_FILE_PATTERNS = (
    "master_with_uv.obj",
    "master_with_uv.mtl",
    "thin_warped*.obj",
    "thin_warped*.mtl",
    "warped_pose_*.obj",
    "warped_pose_*.mtl",
    "tex_pose_*.obj",
    "tex_pose_*.mtl",
    "tie_points_aligned_to_stl.ply",
    "project_multiface.psx",
    "project_shared_uv_tex.psx",
    "master_uv.psx",
    "*.blend1",
    "*.tmp",
    "lock",
)

# Small/essential files inside work/pose_k/ or work/ kept for Agent/Panel fast resume
_KEEP_WORK_PATTERNS = (
    "state.json",
    "poses_manifest.json",
    "multipose_consistency.json",
    "agisoft_export_manifest.json",
    "agisoft_export_metrics.json",
    "agisoft_export_stamp.json",
    "ms_*_metrics.json",
    "cameras.json",
    "camera_iou.json",
    "T_ms_to_stl.npy",
    "T_total.npy",
    "tie_points.ply",
    "project.psx",
    "tex_pose_*.png",
    "blended_page_*.png",
    "ortho_*",
    "thin_*",
    "*.json",
    "*.npy",
    "*.yaml",
    "*.yml",
)

# Folder name parser: output_<artifact_id>_<engine>_r<rev>_<YYYYMMDD> (p<rev> = trial run of the same artifact)
_OUT_RE = re.compile(
    r"^output_(?P<aid>.+?)_(?P<engine>metashape|realityscan|rs|ms)_[rp](?P<rev>\d+)(?:_(?P<date>\d{8}))?$",
    re.IGNORECASE,
)
_OUT_V_RE = re.compile(
    r"^output_(?P<aid>.+?)_v(?P<rev>\d+)(?:_(?P<date>\d{8}))?$",
    re.IGNORECASE,
)


def parse_output_folder_name(folder_name: str) -> dict[str, Any]:
    """Extract canonical artifact_id, engine, revision number, and date from an output_* folder name."""
    m = _OUT_RE.match(folder_name)
    if m:
        return {
            "artifact_id": m.group("aid"),
            "engine": m.group("engine").lower(),
            "rev": int(m.group("rev")),
            "date": m.group("date") or "",
        }
    m2 = _OUT_V_RE.match(folder_name)
    if m2:
        return {
            "artifact_id": m2.group("aid"),
            "engine": "custom",
            "rev": int(m2.group("rev")),
            "date": m2.group("date") or "",
        }
    aid = folder_name[7:] if folder_name.lower().startswith("output_") else folder_name
    return {
        "artifact_id": aid,
        "engine": "custom",
        "rev": 0,
        "date": "",
    }


def _matches_any(name: str, patterns: tuple[str, ...]) -> bool:
    low = name.lower()
    return any(fnmatch.fnmatch(low, p.lower()) for p in patterns)


def _is_master_obj_file(rel_parts: tuple[str, ...]) -> bool:
    """True if this top-level file is the heavy full-res Master OBJ / MTL / 8K PNG (not _view)."""
    if len(rel_parts) != 1:
        return False
    name = rel_parts[0].lower()
    if "_textured_view." in name:
        return False
    if name.endswith("_textured.obj") or name.endswith("_textured.mtl"):
        return True
    if re.search(r"_textured\d*\.png$", name):
        return True
    return False


def _is_deliver_only_file(rel_parts: tuple[str, ...]) -> bool:
    """True for lightweight review/web deliverables."""
    if len(rel_parts) != 1:
        return False
    name = rel_parts[0].lower()
    if name.endswith("_textured.glb"):
        return True
    if "_textured_view." in name and name.endswith((".obj", ".mtl", ".jpg", ".jpeg", ".png")):
        return True
    if name.startswith("qa_") and name.endswith((".png", ".jpg", ".jpeg")):
        return True
    if name.endswith("_reconstructed.stl"):
        return True
    if name in {"report.json", "ui_run_config.yaml"}:
        return True
    return False


def should_include_relpath(
    rel_parts: tuple[str, ...],
    file_size: int,
    preset: str = DEFAULT_BACKUP_PRESET,
    has_polish_dir: bool = False,
) -> bool:
    """Decide whether a file (given relative path parts inside an output_* folder) belongs in backup."""
    if not rel_parts:
        return False
    top = rel_parts[0]
    top_l = top.lower()
    fname = rel_parts[-1]
    fname_l = fname.lower()

    # Never keep Blender auto-backups or lock/temp files
    if fname_l.endswith(".blend1") or fname_l.endswith(".tmp") or fname_l == "lock":
        return False

    # Always skip giant duplicate / backup top-level dirs
    if len(rel_parts) > 1 and top_l in _ALWAYS_SKIP_TOP_DIRS:
        return False

    if preset == "deliver_only":
        return _is_deliver_only_file(rel_parts)

    include_master_obj = preset == "post_edit"
    include_merged_psx = preset == "review_edit"

    # Top-level files
    if len(rel_parts) == 1:
        if _is_deliver_only_file(rel_parts):
            return True
        if _is_master_obj_file(rel_parts):
            return include_master_obj
        if fname_l.endswith(".psx"):
            return include_merged_psx
        # Blender polish + 1-click reexport + config/metadata + logs
        if fname_l.endswith((".blend", ".bat", ".yaml", ".yml", ".json", ".stl")):
            return True
        if fname_l.endswith(".log") and file_size <= 5 * 1024 * 1024:
            return True
        return False

    # Top-level Agisoft deliverable folder: <artifact_id>.files/
    if top_l.endswith(".files"):
        return include_merged_psx

    # Custom helper scripts or small comparison folders (e.g. lan_quat_script/, so_sanh_r1_r2/)
    if top_l != "work":
        # Keep small helper scripts/images, skip huge accidental raw dumps (> 80 MB single file)
        return file_size <= 80 * 1024 * 1024

    # Inside work/
    sub_parts = rel_parts[1:]
    if any(p.lower() in _SKIP_WORK_SUBDIR_NAMES for p in sub_parts[:-1]):
        return False
    if _matches_any(fname, _SKIP_WORK_FILE_PATTERNS):
        return False

    # Keep Blender polish 8K edit texture & slots (work/polish/**)
    if sub_parts[0].lower() == "polish":
        return True

    # For post_edit: only keep Blender polish workspace + per-pose Clone Brush textures + lightweight metadata
    if preset == "post_edit":
        if len(sub_parts) == 2 and sub_parts[0].lower().startswith("pose_") and fnmatch.fnmatch(fname_l, "tex_pose_*.png"):
            return True
        if len(sub_parts) == 1 and fname_l in {"state.json", "poses_manifest.json"}:
            return True
        return False

    # In cloud_edit, avoid keeping duplicate work/blended_page_*.png when work/polish already stores the 8K edit PNG
    if preset == "cloud_edit" and has_polish_dir and len(sub_parts) == 1 and fname_l.startswith("blended_page_") and fname_l.endswith(".png"):
        return False

    # Keep per-pose aligned Metashape project (work/pose_k/project.files/**)
    if len(sub_parts) >= 3 and sub_parts[0].lower().startswith("pose_") and sub_parts[1].lower() == "project.files":
        # In cloud_edit, skip huge per-pose dense point clouds / rough models inside pose_k/project.files if any (> 80 MB)
        if preset == "cloud_edit" and file_size > 80 * 1024 * 1024:
            return False
        return True

    # Keep cloth_bag / thin / ortho intermediate metadata & textures (skip huge OBJs > 50 MB)
    if sub_parts[0].lower() in {"cloth_bag", "thin_sync", "ortho"}:
        if fname_l.endswith(".obj") and file_size > 50 * 1024 * 1024:
            return False
        return True

    # Keep key alignment/registration/texture files inside work/ and work/pose_k/
    if _matches_any(fname, _KEEP_WORK_PATTERNS):
        # Guard against unexpectedly huge non-texture files (> 120 MB)
        if not fname_l.endswith(".png") and file_size > 120 * 1024 * 1024:
            return False
        return True

    return False


def collect_project_files(
    out_dir: Path,
    preset: str = DEFAULT_BACKUP_PRESET,
) -> tuple[list[tuple[Path, str, int]], int, int]:
    """Walk `out_dir` once, returning (included_files[(abs_path, rel_posix, size)], total_raw_bytes, kept_bytes)."""
    if preset == FINAL_PRESET:
        plan = plan_final(out_dir)
        files = [(out_dir / rel, rel, (out_dir / rel).stat().st_size) for rel in plan["stored"]]
        kept = sum(sz for _, _, sz in files)
        dropped = sum((out_dir / rel).stat().st_size for rel in plan["excluded"])
        return sorted(files, key=lambda f: f[1]), kept + dropped + plan["size_linked"], kept

    included: list[tuple[Path, str, int]] = []
    raw_bytes = 0
    kept_bytes = 0
    has_polish_dir = (out_dir / "work" / "polish").is_dir() and any((out_dir / "work" / "polish").glob("*.png"))

    for dirpath, dirnames, filenames in os.walk(out_dir):
        rel_dir = Path(dirpath).relative_to(out_dir)
        rel_dir_parts = rel_dir.parts

        for fn in filenames:
            fp = Path(dirpath) / fn
            try:
                st = fp.stat()
                sz = int(st.st_size)
            except OSError:
                continue
            raw_bytes += sz
            rel_parts = rel_dir_parts + (fn,)
            if should_include_relpath(rel_parts, sz, preset=preset, has_polish_dir=has_polish_dir):
                rel_posix = "/".join(rel_parts)
                included.append((fp, rel_posix, sz))
                kept_bytes += sz

    included.sort(key=lambda item: item[1])
    return included, raw_bytes, kept_bytes


def _read_report_meta(out_dir: Path) -> dict[str, Any]:
    rep = out_dir / "report.json"
    if not rep.is_file():
        return {}
    try:
        data = json.loads(rep.read_text(encoding="utf-8"))
        return {
            "status": str(data.get("status", "")),
            "artifact_type": str(data.get("artifact_type", "")),
            "completed_at": str(data.get("completed_at") or ""),
            "total_elapsed_sec": data.get("total_elapsed_sec"),
            "inputs": data.get("inputs", {}),
        }
    except Exception:
        return {}


def project_made_info(out_dir: Path, rep_meta: dict[str, Any]) -> dict[str, Any]:
    """When the model was built (this machine's local time) and how long the run took.

    `report.json` is the source, since it survives copying the folder to another machine. Without it the
    date falls back to the newest `*_textured.*` file and `made_source` is "file".
    `made_resumed`: the duration only covers the last run (earlier stages were reused by --resume).
    """
    made: datetime | None = None
    source = "report"
    try:
        made = datetime.fromisoformat(str(rep_meta.get("completed_at") or "").replace("Z", "+00:00")).astimezone()
    except (ValueError, OSError, OverflowError):
        source = "file"
        mtimes = []
        for fp in [*out_dir.glob("*_textured.glb"), *out_dir.glob("*_textured.obj")] or [out_dir]:
            try:
                mtimes.append(fp.stat().st_mtime)
            except OSError:
                pass
        if mtimes:
            made = datetime.fromtimestamp(max(mtimes)).astimezone()

    try:
        elapsed = round(float(rep_meta.get("total_elapsed_sec")), 1)
    except (TypeError, ValueError):
        elapsed = None
    try:
        state = json.loads((out_dir / "work" / "state.json").read_text(encoding="utf-8"))
        resumed = int(state.get("resumed_count") or 0) > 0
    except (OSError, ValueError, TypeError, AttributeError):
        resumed = False
    return {
        "made_at": made.isoformat(timespec="seconds") if made else "",
        "made_at_str": made.strftime("%d/%m/%Y %H:%M") if made else "",
        "made_source": source,
        "made_elapsed_sec": elapsed,
        "made_resumed": resumed,
    }


def get_disk_free_gb(path: Path) -> float | None:
    """Return free disk space in GB for `path` (walking up to the nearest existing ancestor)."""
    cur = path
    try:
        while not cur.exists():
            parent = cur.parent
            if parent == cur:
                break
            cur = parent
        if cur.exists():
            return round(shutil.disk_usage(cur).free / (1024**3), 2)
    except OSError:
        return None
    return None


def validate_dest_dir(harness_root: Path, dest_dir: Path | str) -> tuple[bool, str]:
    """Validate backup destination directory to avoid accidental recursion or bad drive paths."""
    raw = str(dest_dir).strip() if isinstance(dest_dir, str) else str(dest_dir).strip()
    if not raw or (isinstance(dest_dir, str) and not dest_dir.strip()):
        return False, "Chưa nhập thư mục đích sao lưu."
    try:
        resolved = Path(raw).expanduser().resolve()
    except OSError as exc:
        return False, f"Đường dẫn đích không hợp lệ: {exc}"

    # Verify drive/root exists (important on Windows when G:\ is unmounted)
    if resolved.anchor and not Path(resolved.anchor).exists():
        return False, f"Ổ đĩa đích `{resolved.anchor}` hiện không tồn tại (chưa gắn hoặc chưa mở Google Drive Desktop)."

    # Prevent exporting directly into harness root (would collide with output_*) or inside any output_* folder
    root_res = harness_root.resolve()
    if resolved == root_res:
        return False, "Không được chọn chính thư mục gốc `stl-tex-harness` làm đích sao lưu (sẽ trùng thư mục `output_*`)."
    try:
        rel = resolved.relative_to(root_res)
        if rel.parts and rel.parts[0].lower().startswith("output_"):
            return False, "Không được đặt thư mục sao lưu nằm bên trong một thư mục `output_*`."
    except ValueError:
        pass

    if resolved.exists() and not resolved.is_dir():
        return False, f"Đường dẫn đích `{resolved}` là một file, không phải thư mục."

    return True, ""


def detect_default_backup_dirs(harness_root: Path) -> list[dict[str, Any]]:
    """Detect Google Drive Desktop mounts and practical local staging folders."""
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(label: str, path: Path, recommended_mode: str) -> None:
        key = str(path).lower()
        if key in seen:
            return
        seen.add(key)
        candidates.append({
            "label": label,
            "path": str(path),
            "exists": path.exists(),
            "free_gb": get_disk_free_gb(path),
            "recommended_mode": recommended_mode,
        })

    # Check common Google Drive Desktop drive letters (G:, H:, I:, ...)
    for drv in ("G", "H", "I", "F", "E"):
        for sub in ("My Drive", "Drive của tôi"):
            p = Path(f"{drv}:\\{sub}")
            if p.exists():
                _add(f"Google Drive Desktop ({drv}:\\{sub}\\3D_Backup)", p / "3D_Backup", "folder")

    # User profile Google Drive folder (older/custom Drive Desktop installs)
    home = Path.home()
    for sub in ("Google Drive", "My Drive"):
        p = home / sub
        if p.exists():
            _add(f"Google Drive ({p.name}\\3D_Backup)", p / "3D_Backup", "folder")

    # Local ready-to-upload staging folder (great for dragging .zip into Google Drive Web!)
    staging = harness_root.parent / "backup_3d_ready"
    _add("Thư mục chờ tải lên Drive Web (backup_3d_ready)", staging, "zip_store")

    return candidates


def discover_backup_projects(
    harness_root: Path,
    preset: str = DEFAULT_BACKUP_PRESET,
) -> dict[str, Any]:
    """Scan all `output_*` directories, group versions per artifact, and compute exact backup sizes."""
    if preset not in BACKUP_PRESETS:
        preset = DEFAULT_BACKUP_PRESET

    finals = read_final_versions(harness_root)
    raw_items: list[dict[str, Any]] = []
    for d in sorted(harness_root.iterdir()):
        if not d.is_dir() or not d.name.lower().startswith("output_"):
            continue
        parsed = parse_output_folder_name(d.name)
        included, raw_bytes, kept_bytes = collect_project_files(d, preset=preset)
        if not included and raw_bytes == 0:
            continue

        rep_meta = _read_report_meta(d)
        rel_set = {rel.lower() for _, rel, _ in included}
        has_glb = any(r.endswith("_textured.glb") for r in rel_set)
        has_blender = any(r.endswith("_polish.blend") for r in rel_set)
        has_psx = any(r.endswith(".psx") and "/" not in r for r in rel_set)
        has_agent_work = any(r.startswith("work/pose_") and r.endswith("t_ms_to_stl.npy") for r in rel_set) or any(
            r == "work/state.json" for r in rel_set
        )
        has_master_obj = any(r.endswith("_textured.obj") and "_textured_view." not in r and "/" not in r for r in rel_set)
        has_post_ready = has_master_obj and has_blender

        try:
            mtime = d.stat().st_mtime
        except OSError:
            mtime = 0.0

        # Pick newest file mtime among deliverables for accurate recency sorting
        deliv_mtimes = [mtime]
        for fp, rel, _ in included:
            if "/" not in rel and rel.lower().endswith((".glb", ".obj", ".psx", ".json")):
                try:
                    deliv_mtimes.append(fp.stat().st_mtime)
                except OSError:
                    pass
        latest_mtime = max(deliv_mtimes)
        rank = final_rank(d.name, parsed["artifact_id"], finals)

        raw_items.append({
            "folder_name": d.name,
            "path": str(d),
            "artifact_id": parsed["artifact_id"],
            "engine": parsed["engine"],
            "rev": parsed["rev"],
            "date": parsed["date"],
            "artifact_type": rep_meta.get("artifact_type", ""),
            "status": rep_meta.get("status", "UNKNOWN"),
            "completed_at": rep_meta.get("completed_at", ""),
            **project_made_info(d, rep_meta),
            "mtime": latest_mtime,
            "mtime_str": datetime.fromtimestamp(latest_mtime).strftime("%Y-%m-%d %H:%M"),
            "raw_bytes": raw_bytes,
            "backup_bytes": kept_bytes,
            "raw_mb": round(raw_bytes / (1024 * 1024), 1),
            "backup_mb": round(kept_bytes / (1024 * 1024), 1),
            "saved_pct": round((1.0 - kept_bytes / raw_bytes) * 100.0, 1) if raw_bytes > 0 else 0.0,
            "file_count": len(included),
            "capabilities": {
                "glb": has_glb,
                "master_obj": has_master_obj,
                "blender": has_blender,
                "post_ready": has_post_ready,
                "agisoft": has_psx,
                "agent_resume": has_agent_work,
            },
            "is_final": rank > 0,
            "final_rank": rank,
            "is_latest": False,
            "version_count": 1,
        })

    # Group by canonical lowercase artifact_id to flag latest version vs older duplicates
    groups: dict[str, list[dict[str, Any]]] = {}
    for it in raw_items:
        key = it["artifact_id"].strip().lower()
        groups.setdefault(key, []).append(it)

    for key, vers in groups.items():
        # Version picked in BAN_CHOT.md first, then newest/best: (has_glb or status==SUCCESS, date, rev, mtime)
        vers.sort(
            key=lambda x: (
                -x["final_rank"] if x["is_final"] else -10**6,
                1 if (x["capabilities"]["glb"] or x["status"] == "SUCCESS") else 0,
                x["date"],
                x["rev"],
                x["mtime"],
            ),
            reverse=True,
        )
        for idx, v in enumerate(vers):
            v["is_latest"] = idx == 0 or v["is_final"]  # every version kept in BAN_CHOT.md is selected
            v["version_count"] = len(vers)
            v["version_rank"] = idx + 1

    # Sort final list: latest versions first (newest mtime first), then older versions grouped right below or at end
    raw_items.sort(key=lambda x: (x["artifact_id"].lower(), 0 if x["is_latest"] else 1, -x["rev"], -x["mtime"]))

    latest_items = [x for x in raw_items if x["is_latest"]]
    total_raw_all = sum(x["raw_bytes"] for x in raw_items)
    total_backup_all = sum(x["backup_bytes"] for x in raw_items)
    total_raw_latest = sum(x["raw_bytes"] for x in latest_items)
    total_backup_latest = sum(x["backup_bytes"] for x in latest_items)

    return {
        "preset": preset,
        "presets": list(BACKUP_PRESETS.values()),
        "suggested_dests": detect_default_backup_dirs(harness_root),
        "projects": raw_items,
        "summary": {
            "total_folders": len(raw_items),
            "unique_artifacts": len(groups),
            "older_version_folders": len(raw_items) - len(latest_items),
            "all_raw_gb": round(total_raw_all / (1024**3), 2),
            "all_backup_gb": round(total_backup_all / (1024**3), 2),
            "latest_raw_gb": round(total_raw_latest / (1024**3), 2),
            "latest_backup_gb": round(total_backup_latest / (1024**3), 2),
            "latest_saved_pct": round((1.0 - total_backup_latest / total_raw_all) * 100.0, 1) if total_raw_all > 0 else 0.0,
        },
    }


def _build_manifest(
    out_dir: Path,
    preset: str,
    mode: str,
    included: list[tuple[Path, str, int]],
    raw_bytes: int,
    kept_bytes: int,
) -> dict[str, Any]:
    rep_meta = _read_report_meta(out_dir)
    parsed = parse_output_folder_name(out_dir.name)
    return {
        "schema": "stl-tex-harness-backup-v1",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "folder_name": out_dir.name,
        "artifact_id": parsed["artifact_id"],
        "rev": parsed["rev"],
        "date": parsed["date"],
        **project_made_info(out_dir, rep_meta),
        "preset": preset,
        "mode": mode,
        "original_inputs": rep_meta.get("inputs", {}),
        "raw_bytes": raw_bytes,
        "backup_bytes": kept_bytes,
        "saved_pct": round((1.0 - kept_bytes / raw_bytes) * 100.0, 1) if raw_bytes > 0 else 0.0,
        "file_count": len(included),
        "restore_notes": {
            "move_to_new_machine": (
                "Giải nén thư mục output_* này vào thẳng thư mục gốc stl-tex-harness/ trên máy mới -> "
                "mở Control Panel (3.render_dung_3d.bat) dùng ngay Tab Hậu kỳ, hoặc mở *_polish.blend trong Blender "
                "và bấm 4.render_xuat_lai_sau_blender.bat (hoặc *_reexport_after_polish.bat bên trong thư mục)."
            ),
            "blender_missing_tex_tip": (
                "Nếu file *_polish.blend cũ mở trên máy khác bị màu hồng (lưu đường dẫn tuyệt đối cũ), "
                "trong Blender chọn File -> External Data -> Find Missing Files -> trỏ vào thư mục work/."
            ),
            "agisoft_hand_edit": "Mở *.psx trong Metashape -> nếu hỏi đường dẫn ảnh, chọn Change Path trỏ về thư mục jpg cạnh file .psx (gói final_edit có sẵn ảnh), hoặc jpg gốc.",
            "agent_resume": "Chép thư mục này về gốc stl-tex-harness/ (cùng dữ liệu nguồn file3d) để Agent sửa tiếp không cần align lại ảnh.",
        },
        "files": [{"rel": rel, "bytes": sz} for _, rel, sz in included],
    }


def _portable_reexport_bat_bytes(fp: Path, rel: str) -> bytes | None:
    """If `rel` is a top-level `*_reexport_after_polish.bat`, return portable `%~dp0` content bytes."""
    if "/" in rel:
        return None
    name = fp.name
    low = name.lower()
    suffix = "_reexport_after_polish.bat"
    if not low.endswith(suffix):
        return None
    art_id = name[: -len(suffix)] or "artifact"
    from core.blender_polish import render_portable_reexport_bat

    return render_portable_reexport_bat(art_id).replace("\n", "\r\n").encode("utf-8")  # goto labels need CRLF


def _same_file_stat(src: Path, dst: Path) -> bool:
    if not dst.is_file():
        return False
    try:
        s1 = src.stat()
        s2 = dst.stat()
        return s1.st_size == s2.st_size and abs(s1.st_mtime - s2.st_mtime) <= 2.0
    except OSError:
        return False


def export_single_project(
    out_dir: Path,
    dest_root: Path,
    preset: str = DEFAULT_BACKUP_PRESET,
    mode: str = "folder",
    progress_cb: Callable[[int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Export one `output_*` project in `folder` (incremental) or `zip_store` (smart-fast ZIP) mode."""
    t0 = time.perf_counter()
    dest_root.mkdir(parents=True, exist_ok=True)
    included, raw_bytes, kept_bytes = collect_project_files(out_dir, preset=preset)
    manifest = _build_manifest(out_dir, preset, mode, included, raw_bytes, kept_bytes)
    manifest_bytes = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")
    source_manifest: bytes | None = None
    warning = ""
    if preset == FINAL_PRESET:
        source_manifest = json.dumps(
            link_manifest(out_dir.resolve(), plan_final(out_dir)), ensure_ascii=False, indent=1
        ).encode("utf-8")
        missing = psx_missing_photos(out_dir)
        if missing:
            warning = (
                f"Project Metashape dùng {len(missing)} ảnh nằm ngoài thư mục output nên gói không có ảnh đó. "
                f"Chạy: python -m core.agisoft_export {out_dir.name} rồi sao lưu lại."
            )

    copied_files = 0
    skipped_files = 0
    bytes_written = 0

    def _is_cancelled() -> bool:
        return bool(cancel_event is not None and cancel_event.is_set())

    if mode == "zip_store":
        zip_name = f"{out_dir.name}__{preset}.zip"
        zip_path = dest_root / zip_name
        sidecar = dest_root / f".{zip_name}.sig.json"

        # Fast incremental check for zip_store: skip if identical file list + sizes + mtimes already archived
        sig = {
            "schema": 2,
            "preset": preset,
            "files": [
                [rel, sz, int(fp.stat().st_mtime)]
                for fp, rel, sz in included
            ],
        }
        if zip_path.is_file() and sidecar.is_file():
            try:
                old_sig = json.loads(sidecar.read_text(encoding="utf-8"))
                if old_sig == sig:
                    skipped_files = len(included)
                    if progress_cb:
                        progress_cb(kept_bytes, f"Đã có sẵn (bỏ qua): {zip_name}")
                    return {
                        "folder_name": out_dir.name,
                        "dest_path": str(zip_path),
                        "mode": mode,
                        "preset": preset,
                        "warning": warning,
                        "status": "skipped_up_to_date",
                        "copied_files": 0,
                        "skipped_files": skipped_files,
                        "backup_mb": round(zip_path.stat().st_size / (1024 * 1024), 1),
                        "raw_mb": round(raw_bytes / (1024 * 1024), 1),
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                    }
            except Exception:
                pass

        tmp_zip = dest_root / f"{zip_name}.part"
        cancelled = False
        try:
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
                zf.writestr(
                    f"{out_dir.name}/BACKUP_MANIFEST.json",
                    manifest_bytes,
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=1,
                )
                if source_manifest is not None:
                    zf.writestr(f"{out_dir.name}/{SOURCE_MANIFEST}", source_manifest, compress_type=zipfile.ZIP_DEFLATED)
                for fp, rel, sz in included:
                    if _is_cancelled():
                        cancelled = True
                        break
                    ext = fp.suffix.lower()
                    ct = zipfile.ZIP_DEFLATED if ext in _FAST_COMPRESS_EXTS else zipfile.ZIP_STORED
                    clvl = 1 if ct == zipfile.ZIP_DEFLATED else None
                    bat_override = _portable_reexport_bat_bytes(fp, rel)
                    if bat_override is not None:
                        zf.writestr(f"{out_dir.name}/{rel}", bat_override, compress_type=ct, compresslevel=clvl)
                    else:
                        zf.write(fp, arcname=f"{out_dir.name}/{rel}", compress_type=ct, compresslevel=clvl)
                    copied_files += 1
                    bytes_written += sz
                    if progress_cb:
                        progress_cb(sz, rel)
            if not cancelled:
                os.replace(tmp_zip, zip_path)
                sidecar.write_text(json.dumps(sig), encoding="utf-8")
        finally:
            if tmp_zip.exists():
                try:
                    tmp_zip.unlink()
                except OSError:
                    pass

        if cancelled:
            return {
                "folder_name": out_dir.name,
                "dest_path": str(zip_path),
                "mode": mode,
                "preset": preset,
                "status": "cancelled",
                "copied_files": copied_files,
                "skipped_files": skipped_files,
                "backup_mb": round(bytes_written / (1024 * 1024), 1),
                "raw_mb": round(raw_bytes / (1024 * 1024), 1),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }

        return {
            "folder_name": out_dir.name,
            "dest_path": str(zip_path),
            "mode": mode,
            "preset": preset,
            "warning": warning,
            "status": "exported",
            "copied_files": copied_files,
            "skipped_files": skipped_files,
            "backup_mb": round(zip_path.stat().st_size / (1024 * 1024), 1),
            "raw_mb": round(raw_bytes / (1024 * 1024), 1),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    # Mode: `folder` (incremental sync directly to Google Drive Desktop / external disk)
    proj_dest = dest_root / out_dir.name
    proj_dest.mkdir(parents=True, exist_ok=True)
    for fp, rel, sz in included:
        if _is_cancelled():
            return {
                "folder_name": out_dir.name,
                "dest_path": str(proj_dest),
                "mode": mode,
                "preset": preset,
                "status": "cancelled",
                "copied_files": copied_files,
                "skipped_files": skipped_files,
                "backup_mb": round(bytes_written / (1024 * 1024), 1),
                "raw_mb": round(raw_bytes / (1024 * 1024), 1),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
        dst = proj_dest / Path(rel)
        bat_override = _portable_reexport_bat_bytes(fp, rel)
        if bat_override is not None:
            if dst.is_file() and dst.read_bytes() == bat_override:
                skipped_files += 1
                if progress_cb:
                    progress_cb(sz, f"[skip] {rel}")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(bat_override)
            copied_files += 1
            bytes_written += len(bat_override)
            if progress_cb:
                progress_cb(sz, rel)
            continue
        if _same_file_stat(fp, dst):
            skipped_files += 1
            if progress_cb:
                progress_cb(sz, f"[skip] {rel}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fp, dst)
        copied_files += 1
        bytes_written += sz
        if progress_cb:
            progress_cb(sz, rel)

    (proj_dest / "BACKUP_MANIFEST.json").write_bytes(manifest_bytes)
    if source_manifest is not None:
        (proj_dest / SOURCE_MANIFEST).write_bytes(source_manifest)

    return {
        "folder_name": out_dir.name,
        "dest_path": str(proj_dest),
        "mode": mode,
        "preset": preset,
        "warning": warning,
        "status": "skipped_up_to_date" if copied_files == 0 else "exported",
        "copied_files": copied_files,
        "skipped_files": skipped_files,
        "backup_mb": round(kept_bytes / (1024 * 1024), 1),
        "raw_mb": round(raw_bytes / (1024 * 1024), 1),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_backup_batch(
    harness_root: Path,
    dest_dir: Path,
    preset: str = DEFAULT_BACKUP_PRESET,
    mode: str = "folder",
    selected_folders: list[str] | None = None,
    latest_only: bool = True,  # versions kept in BAN_CHOT.md, else the newest one
    on_update: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Export multiple projects with live progress callback and optional cancellation."""
    t0 = time.perf_counter()
    scan = discover_backup_projects(harness_root, preset=preset)
    projects = scan["projects"]

    if selected_folders:
        wanted = {s.strip() for s in selected_folders if s.strip()}
        targets = [p for p in projects if p["folder_name"] in wanted or p["path"] in wanted]
    else:
        targets = [p for p in projects if (p["is_latest"] if latest_only else True)]

    total_bytes = sum(p["backup_bytes"] for p in targets)
    bytes_done = 0
    results: list[dict[str, Any]] = []
    cancelled = False

    def _emit(cur_name: str, cur_file: str, idx: int) -> None:
        if on_update:
            elapsed_now = max(0.01, time.perf_counter() - t0)
            pct = round((bytes_done / total_bytes) * 100.0, 1) if total_bytes > 0 else 100.0
            speed_mb_s = round((bytes_done / (1024 * 1024)) / elapsed_now, 1)
            on_update({
                "running": True,
                "status": "running",
                "dest_dir": str(dest_dir),
                "preset": preset,
                "mode": mode,
                "current_project": cur_name,
                "current_file": cur_file,
                "done_count": idx,
                "total_count": len(targets),
                "bytes_done": bytes_done,
                "bytes_total": total_bytes,
                "pct": min(100.0, pct),
                "elapsed_sec": round(elapsed_now, 1),
                "speed_mb_s": speed_mb_s,
                "results": list(results),
            })

    for idx, proj in enumerate(targets):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        out_dir = Path(proj["path"])
        _emit(proj["folder_name"], "Đang chuẩn bị...", idx)

        def _pcb(sz: int, rel: str) -> None:
            nonlocal bytes_done
            bytes_done += sz
            _emit(proj["folder_name"], rel, idx)

        res = export_single_project(
            out_dir=out_dir,
            dest_root=dest_dir,
            preset=preset,
            mode=mode,
            progress_cb=_pcb,
            cancel_event=cancel_event,
        )
        res.update({k: proj[k] for k in ("made_at", "made_at_str", "made_elapsed_sec")})
        results.append(res)
        if res.get("status") == "cancelled":
            cancelled = True
            break
        _emit(proj["folder_name"], "Xong", idx + 1)

    # Write top-level index manifest in dest_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    completed_results = [r for r in results if r.get("status") != "cancelled"]
    index_data = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "preset": preset,
        "mode": mode,
        "latest_only": latest_only,
        "cancelled": cancelled,
        "total_projects": len(completed_results),
        "total_backup_gb": round(sum(r["backup_mb"] for r in completed_results) / 1024.0, 2),
        "total_raw_gb": round(sum(r["raw_mb"] for r in completed_results) / 1024.0, 2),
        "projects": results,
    }
    (dest_dir / "BACKUP_INDEX.json").write_text(
        json.dumps(index_data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    elapsed = round(time.perf_counter() - t0, 2)
    final_status = "cancelled" if cancelled else "done"
    final = {
        "running": False,
        "status": final_status,
        "dest_dir": str(dest_dir),
        "preset": preset,
        "mode": mode,
        "current_project": "",
        "current_file": "Đã dừng theo yêu cầu" if cancelled else "Hoàn tất",
        "done_count": len(completed_results),
        "total_count": len(targets),
        "bytes_done": bytes_done if cancelled else total_bytes,
        "bytes_total": total_bytes,
        "pct": round((bytes_done / total_bytes) * 100.0, 1) if (cancelled and total_bytes > 0) else 100.0,
        "elapsed_sec": elapsed,
        "speed_mb_s": round((bytes_done / (1024 * 1024)) / max(0.01, elapsed), 1),
        "total_backup_gb": index_data["total_backup_gb"],
        "total_raw_gb": index_data["total_raw_gb"],
        "results": results,
    }
    if on_update:
        on_update(final)
    return final


class BackupJobManager:
    """Thread-safe background backup runner for Web Control Panel (independent of GPU JobManager)."""

    def __init__(self, harness_root: Path) -> None:
        self.harness_root = harness_root.resolve()
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._state: dict[str, Any] = {
            "running": False,
            "status": "idle",  # idle | running | done | cancelled | failed
            "dest_dir": "",
            "preset": DEFAULT_BACKUP_PRESET,
            "mode": "zip_store",
            "current_project": "",
            "current_file": "",
            "done_count": 0,
            "total_count": 0,
            "bytes_done": 0,
            "bytes_total": 0,
            "pct": 0.0,
            "elapsed_sec": 0.0,
            "speed_mb_s": 0.0,
            "total_backup_gb": 0.0,
            "total_raw_gb": 0.0,
            "error": "",
            "results": [],
        }
        self._allowed_open_dirs: set[str] = set()

    def is_allowed_open_dir(self, target: Path) -> bool:
        try:
            key = str(target.resolve()).lower()
        except OSError:
            return False
        with self._lock:
            if key in self._allowed_open_dirs:
                return True
            if self._state.get("dest_dir"):
                try:
                    if key == str(Path(self._state["dest_dir"]).resolve()).lower():
                        return True
                except OSError:
                    pass
        for cand in detect_default_backup_dirs(self.harness_root):
            try:
                if key == str(Path(cand["path"]).resolve()).lower():
                    return True
            except OSError:
                pass
        return False

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._state,
                "results": list(self._state.get("results", [])),
            }

    def stop(self) -> bool:
        with self._lock:
            if not self._state.get("running"):
                return False
            self._cancel_event.set()
            return True

    def start(
        self,
        dest_dir: str,
        preset: str = DEFAULT_BACKUP_PRESET,
        mode: str = "zip_store",
        selected_folders: list[str] | None = None,
        latest_only: bool = True,
    ) -> tuple[bool, str]:
        if preset not in BACKUP_PRESETS:
            return False, f"Preset không hợp lệ: {preset}"
        if mode not in {"folder", "zip_store"}:
            return False, f"Mode không hợp lệ: {mode}"

        ok, err = validate_dest_dir(self.harness_root, dest_dir)
        if not ok:
            return False, err
        dest_path = Path(dest_dir.strip()).expanduser()

        # Check target list & free disk space before launching background thread
        scan = discover_backup_projects(self.harness_root, preset=preset)
        projects = scan["projects"]
        if selected_folders:
            wanted = {s.strip() for s in selected_folders if s.strip()}
            targets = [p for p in projects if p["folder_name"] in wanted or p["path"] in wanted]
        else:
            targets = [p for p in projects if (p["is_latest"] if latest_only else True)]
        if not targets:
            return False, "Không có thư mục output nào phù hợp để sao lưu."

        needed_gb = sum(p["backup_bytes"] for p in targets) / (1024**3)
        free_gb = get_disk_free_gb(dest_path)
        if free_gb is not None and needed_gb > 0 and free_gb < needed_gb + 0.1:
            return (
                False,
                f"Ổ đĩa đích chỉ còn {free_gb:.2f} GB trống, cần ít nhất ~{needed_gb + 0.1:.2f} GB cho {len(targets)} hiện vật.",
            )

        with self._lock:
            if self._state.get("running"):
                return False, "Đang có tiến trình sao lưu khác chạy."
            self._cancel_event.clear()
            dest_resolved = dest_path.resolve()
            self._allowed_open_dirs.add(str(dest_resolved).lower())
            self._state = {
                "running": True,
                "status": "running",
                "dest_dir": str(dest_resolved),
                "preset": preset,
                "mode": mode,
                "current_project": "",
                "current_file": "Đang khởi tạo...",
                "done_count": 0,
                "total_count": len(targets),
                "bytes_done": 0,
                "bytes_total": sum(p["backup_bytes"] for p in targets),
                "pct": 0.0,
                "elapsed_sec": 0.0,
                "speed_mb_s": 0.0,
                "total_backup_gb": 0.0,
                "total_raw_gb": 0.0,
                "error": "",
                "results": [],
            }

        def _on_update(st: dict[str, Any]) -> None:
            with self._lock:
                self._state.update(st)
                self._state["error"] = ""

        def _worker() -> None:
            try:
                run_backup_batch(
                    harness_root=self.harness_root,
                    dest_dir=dest_resolved,
                    preset=preset,
                    mode=mode,
                    selected_folders=selected_folders,
                    latest_only=latest_only,
                    on_update=_on_update,
                    cancel_event=self._cancel_event,
                )
            except Exception as exc:
                with self._lock:
                    self._state["running"] = False
                    self._state["status"] = "failed"
                    self._state["error"] = str(exc)

        threading.Thread(target=_worker, name="backup-export-worker", daemon=True).start()
        return True, ""


def _cli(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Smart automated backup exporter for stl-tex-harness outputs.")
    parser.add_argument("--root", default=".", help="Workspace root containing output_* folders.")
    parser.add_argument("--dest", default="", help="Destination backup directory (Drive Desktop or staging dir).")
    parser.add_argument("--preset", choices=list(BACKUP_PRESETS.keys()), default=DEFAULT_BACKUP_PRESET)
    parser.add_argument("--mode", choices=["folder", "zip_store"], default="zip_store")
    parser.add_argument("--only", nargs="*", default=None, help="Chỉ sao lưu các thư mục output này.")
    parser.add_argument("--all-versions", action="store_true", help="Include older versions instead of latest only.")
    parser.add_argument("--dry-run", action="store_true", help="Only print scan summary without copying.")
    parser.add_argument("--interactive", action="store_true", help="Interactive menu for 5.sao_luu_du_an.bat.")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()

    if args.interactive:
        print("=" * 72)
        print("  STL-TEX-HARNESS | SAO LUU TU DONG DU AN 3D (CLOUD -> GOOGLE DRIVE)")
        print("=" * 72)
        scan = discover_backup_projects(root, preset=DEFAULT_BACKUP_PRESET)
        s = scan["summary"]
        print(
            f"Tim thay: {s['total_folders']} thu muc output ({s['unique_artifacts']} hien vat duy nhat, "
            f"{s['older_version_folders']} ban cu trung lap)."
        )
        print(
            f"Tong dung luong goc: {s['all_raw_gb']:.2f} GB  -->  "
            f"Goi Hau ky san sang (truoc nen .obj): {s['latest_backup_gb']:.2f} GB "
            f"(tiet kiem {s['latest_saved_pct']:.1f}%!)"
        )
        print("\nChon goi sao luu:")
        print("  [1] Hau ky san sang - Chuyen may lam tiep Blender & Panel [KHUYEN DUNG]")
        print("  [2] Cloud PC sieu gon - Nhe nhat (~5 GB, giu align Agent & Blender)")
        print("  [3] Kem san du an Agisoft .psx (mo sua ngay trong Metashape)")
        print("  [4] Ban cuoi, sua duoc - kem anh goc, Agisoft .psx, Blender (luu tru lau dai, 2-6 GB/mon)")
        print("  [5] Chi thanh pham Web & QA (sieu nhe ~20-60 MB/mon)")
        p_in = input("Nhap 1/2/3/4/5 (mac dinh 1): ").strip()
        preset = {
            "2": "cloud_edit",
            "3": "review_edit",
            "4": FINAL_PRESET,
            "5": "deliver_only",
        }.get(p_in, "post_edit")

        print("\nChon hinh thuc xuat cho Google Drive:")
        print("  [1] 1 file .zip / hien vat (nen nhanh .obj text, anh giu nguyen - toi uu Drive Web)")
        print("  [2] Thu muc dong bo tang dan (cho Google Drive Desktop / o cung ngoai)")
        m_in = input("Nhap 1/2 (mac dinh 1): ").strip()
        mode = "folder" if m_in == "2" else "zip_store"

        v_in = input("\nChi lay BAN CHOT / moi nhat cua moi hien vat? [Y/n] (mac dinh Y): ").strip().lower()
        latest_only = v_in != "n"

        sugg = scan["suggested_dests"]
        default_dest = sugg[0]["path"] if sugg else str(root.parent / "backup_3d_ready")
        if mode == "zip_store":
            for sg in sugg:
                if sg["recommended_mode"] == "zip_store":
                    default_dest = sg["path"]
                    break
        print(f"\nThu muc dich mac dinh: {default_dest}")
        d_in = input("Nhan Enter de dung mac dinh, hoac dan duong dan thu muc (vd G:\\My Drive\\3D_Backup): ").strip().strip('"')
        dest_dir = Path(d_in) if d_in else Path(default_dest)

        print(f"\nBat dau xuat [{preset}] ({mode}) -> {dest_dir} ...")
        last_proj = [""]

        def _cb(st: dict[str, Any]) -> None:
            if st.get("running") and st.get("current_project") != last_proj[0]:
                last_proj[0] = st["current_project"]
                print(
                    f"  [{st['done_count'] + 1}/{st['total_count']}] {st['current_project']} "
                    f"({st['pct']:.0f}% | {st['elapsed_sec']:.1f}s)",
                    flush=True,
                )

        res = run_backup_batch(root, dest_dir, preset=preset, mode=mode, latest_only=latest_only, on_update=_cb)
        print("\n" + "=" * 72)
        print(
            f"HOAN TAT! Da xuat {res['done_count']} du an: "
            f"{res['total_raw_gb']:.2f} GB -> {res['total_backup_gb']:.2f} GB trong {res['elapsed_sec']:.1f}s!"
        )
        print(f"Thu muc sao luu: {res['dest_dir']}")
        for item in res["results"]:
            if item.get("warning"):
                print(f"[CAN XEM] {item['folder_name']}: {item['warning']}")
        print("=" * 72)
        if os.name == "nt":
            try:
                os.startfile(str(dest_dir))  # type: ignore[attr-defined]
            except Exception:
                pass
        return 0

    scan = discover_backup_projects(root, preset=args.preset)
    s = scan["summary"]
    print(
        f"Scan [{args.preset}]: {s['total_folders']} folders ({s['unique_artifacts']} unique, "
        f"{s['older_version_folders']} older) | raw={s['all_raw_gb']} GB -> "
        f"latest_backup={s['latest_backup_gb']} GB (save {s['latest_saved_pct']}%)"
    )
    if args.dry_run:
        for p in scan["projects"]:
            tag = "CHOT" if p["is_final"] else "LATEST" if p["is_latest"] else f"OLD-r{p['rev']}"
            print(f"  [{tag:6s}] {p['folder_name']:44s} {p['raw_mb']:7.1f} MB -> {p['backup_mb']:6.1f} MB ({p['file_count']} files) | {p['made_at_str']}")
        return 0

    dest_dir = Path(args.dest) if args.dest else (root.parent / "backup_3d_ready")
    res = run_backup_batch(
        root,
        dest_dir,
        preset=args.preset,
        mode=args.mode,
        selected_folders=args.only,
        latest_only=not args.all_versions,
    )
    print(
        f"Exported {res['done_count']} projects ({res['total_raw_gb']} GB -> {res['total_backup_gb']} GB) "
        f"to {res['dest_dir']} in {res['elapsed_sec']}s"
    )
    for item in res["results"]:
        if item.get("warning"):
            print(f"[CẦN XEM] {item['folder_name']}: {item['warning']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
