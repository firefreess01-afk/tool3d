"""Multi-Face / 2-Sided Pipeline Orchestrator for 1 Standard STL + K Flipped Photo Poses.

Supports 3 material/geometry modes (never modifying or re-merging the standard STL):
  - `rigid-multiface`: Hard 2+ sided artifacts (flipped bottom/sides). Aligns each pose
    independently -> maps each pose onto the single STL -> merges all cameras into ONE
    unified Metashape Chunk in exact STL mm space -> BuildTexture once + Web PBR GLB.
  - `thin-2sided`: Ultra-thin 2-sided artifacts (embroidery, cards, documents). Aligns
    front & back poses -> refines each pose via 2D Silhouette/Chamfer contour optimization
    -> builds ONE fixed Shared UV on the STL -> projects front & back textures separately
    -> blends via Normal-Gated UV Blending (0.0% bleed-through!).
  - `soft-deformable`: Soft artifacts that deform when flipped (pillows, stuffed bags with
    straps). Aligns each pose + builds rough_mesh_k -> builds ONE fixed Shared UV on the
    master STL -> warps a copy via 3D Thin-Plate Spline onto rough_mesh_k (preserving 100%
    Shared UV) -> projects each pose's sharp texture -> blends via 5-level Laplacian
    Multi-Band Pyramid UV Blending weighted by viewing angle & inverse deformation ->
    restores onto 100% undeformed original STL mm geometry!
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from core.multiface_registration import (
    build_local_midplane_mirrored_obj,
    enforce_pose_side_hint,
    ensure_opposite_hemisphere_registration,
    extract_camera_centers_ms,
    refine_thin_pose_by_silhouette_chamfer,
    register_thin_plane_to_tie_points,
)
from core.nonrigid_warp import warp_mesh_nonrigid_tps
from core.obj_transform import verify_direct_obj_against_stl
from core.outline_register import register_rigid_pose
from core.view_orient import finalize_view_outputs
from core.orchestrator import MS_SCRIPTS_DIR, _run_metashape_script
from core.engine_shared import (
    compute_pose_visibility_weights_for_rigid,
    export_web_pbr_glb_universal,
    filter_tie_points_by_masks,
)
from core.realityscan import (  # RealityScan engine (frozen, see DECISIONS.md)
    rs_align_and_rough,
    rs_build_master_uv,
    rs_project_shared_uv,
)
from core.real_qa import erode_masks_directory, fill_unseen_texture_pages, normalize_masks_for_metashape
from core.system_info import find_metashape_info, resolve_photogrammetry_engine
from core.registration import (
    _sample_mesh_to_pcd,
    choose_joint_two_pose_orientation,
    decompose_similarity,
    register_stl_to_rough,
    register_stl_to_tie_points,
)
from core.state import PipelineState, setup_logger, utc_now_iso
from core.stl_inspector import inspect_stl
from core.uv_blender import (
    blend_soft_multipose_uv_textures,
    blend_thin_2sided_uv_textures,
    detect_thin_normal_axis,
)


def _read_photo_exif_timestamp(photo_path: Path) -> float | None:
    """Extract EXIF DateTimeOriginal/DateTime as UNIX timestamp (seconds), or None if unavailable."""
    from datetime import datetime
    from PIL import Image

    try:
        with Image.open(photo_path) as im:
            ex = im.getexif()
            if not ex:
                return None
            dt_str = ""
            try:
                ifd = ex.get_ifd(0x8769)
                if ifd and 36867 in ifd:
                    dt_str = str(ifd[36867])
            except Exception:
                pass
            if not dt_str:
                dt_str = str(ex.get(36867) or ex.get(306) or "")
            dt_str = dt_str.strip()
            if not dt_str:
                return None
            return datetime.strptime(dt_str[:19], "%Y:%m:%d %H:%M:%S").timestamp()
    except Exception:
        return None


_PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".dng"}


def _read_photo_exif_focal(photo_path: Path) -> float | None:
    """EXIF FocalLength in mm (rounded to 0.1), or None."""
    from PIL import Image

    try:
        with Image.open(photo_path) as im:
            ex = im.getexif()
            val = None
            try:
                ifd = ex.get_ifd(0x8769)
                val = ifd.get(37386) if ifd else None
            except Exception:
                val = None
            if val is None:
                val = ex.get(37386)
            if val is None:
                return None
            f = float(val)
            return round(f, 1) if f > 0 else None
    except Exception:
        return None


def distinct_focal_lengths(photo_dirs: list[Path | str | None]) -> list[float]:
    """Sorted distinct EXIF focal lengths (mm) over all photos in the given folders."""
    found: set[float] = set()
    for d in photo_dirs:
        if not d or not Path(d).is_dir():
            continue
        for p in Path(d).iterdir():
            if p.is_file() and p.suffix.lower() in _PHOTO_EXTS:
                f = _read_photo_exif_focal(p)
                if f is not None:
                    found.add(f)
    return sorted(found)


def split_by_focal_runs(
    ordered: list[Path],
    ts_list: list[float | None],
    focals: list[float | None],
    min_group_size: int = 12,
    stray_gap_sec: float = 15.0,
    max_stray_ratio: float = 0.25,
) -> tuple[list[list[Path]], list[Path]] | None:
    """Split a chronologically ordered zoom shoot into poses by focal-length runs.

    Operators typically re-zoom after flipping the object, so each run of consecutive photos at
    one focal length is one pose. Short bursts at the edges of a run (separated by a pause) and
    whole runs shorter than `min_group_size` are reference / beauty shots (other backdrop, other
    lighting) and are excluded. Returns `(groups, strays)` or None when this rule does not apply.
    """
    if len(ordered) != len(focals) or any(f is None for f in focals):
        return None
    if len(set(focals)) < 2:
        return None

    runs: list[list[int]] = []
    for i, f in enumerate(focals):
        if runs and focals[runs[-1][-1]] == f:
            runs[-1].append(i)
        else:
            runs.append([i])

    def _blocks(run: list[int]) -> list[list[int]]:
        out = [[run[0]]]
        for a, b in zip(run, run[1:]):
            ta, tb = ts_list[a], ts_list[b]
            if ta is not None and tb is not None and (tb - ta) >= stray_gap_sec:
                out.append([b])
            else:
                out[-1].append(b)
        return out

    groups: list[list[Path]] = []
    strays: list[Path] = []
    for run in runs:
        if len(run) < min_group_size:
            strays.extend(ordered[i] for i in run)
            continue
        blocks = _blocks(run)
        while len(blocks) > 1 and len(blocks[0]) < min_group_size:
            strays.extend(ordered[i] for i in blocks.pop(0))
        while len(blocks) > 1 and len(blocks[-1]) < min_group_size:
            strays.extend(ordered[i] for i in blocks.pop())
        kept = [i for b in blocks for i in b]
        if len(kept) >= min_group_size:
            groups.append([ordered[i] for i in kept])
        else:
            strays.extend(ordered[i] for i in kept)

    if len(groups) < 2 or len(strays) > max_stray_ratio * len(ordered):
        return None
    strays.sort(key=lambda p: ordered.index(p))
    return groups, strays


def detect_flat_folder_pose_split(
    photos_dir: Path,
    min_group_size: int = 12,
    primary_gap_sec: float = 180.0,
    fallback_gap_sec: float = 60.0,
) -> dict[str, Any]:
    """Pose split of one flat folder: `{groups, gaps, excluded, method}`.

    Focal-length runs win when the shoot used several zoom settings (strays excluded); otherwise
    falls back to EXIF capture-pause splitting.
    """
    imgs = sorted([p for p in Path(photos_dir).iterdir() if p.is_file() and p.suffix.lower() in _PHOTO_EXTS])
    if len(imgs) >= min_group_size * 2:
        stamped = [(p, _read_photo_exif_timestamp(p)) for p in imgs]
        if sum(1 for _, ts in stamped if ts is not None) >= int(0.8 * len(imgs)):
            stamped.sort(key=lambda x: (x[1] if x[1] is not None else 0.0, x[0].name.lower()))
            ordered = [p for p, _ in stamped]
            ts_list = [ts for _, ts in stamped]
            res = split_by_focal_runs(ordered, ts_list, [_read_photo_exif_focal(p) for p in ordered], min_group_size)
            if res is not None:
                groups, strays = res
                ts_of = dict(zip(ordered, ts_list))
                gaps = []
                for a, b in zip(groups, groups[1:]):
                    ta, tb = ts_of.get(a[-1]), ts_of.get(b[0])
                    gaps.append(round(tb - ta, 1) if ta is not None and tb is not None else 0.0)
                return {"groups": groups, "gaps": gaps, "excluded": strays, "method": "focal_runs"}
    groups, gaps = _detect_groups_by_pause(photos_dir, min_group_size, primary_gap_sec, fallback_gap_sec)
    return {"groups": groups, "gaps": gaps, "excluded": [], "method": "time_gaps"}


def detect_flat_folder_pose_groups(
    photos_dir: Path,
    min_group_size: int = 12,
    primary_gap_sec: float = 180.0,
    fallback_gap_sec: float = 60.0,
) -> tuple[list[list[Path]], list[float]]:
    """Backward-compatible `(groups, gaps)` view of `detect_flat_folder_pose_split`."""
    res = detect_flat_folder_pose_split(photos_dir, min_group_size, primary_gap_sec, fallback_gap_sec)
    return res["groups"], res["gaps"]


def _detect_groups_by_pause(
    photos_dir: Path,
    min_group_size: int = 12,
    primary_gap_sec: float = 180.0,
    fallback_gap_sec: float = 60.0,
) -> tuple[list[list[Path]], list[float]]:
    """Detect natural multi-pose flip breaks in a single flat photo folder via EXIF capture gaps.

    Returns `(groups, break_gaps_sec)` where `len(groups) >= 2` when distinct turntable/flip
    sessions are detected, or `[all_photos], []` if photos form one continuous single-pose shoot.
    """
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".dng"}
    imgs = sorted([p for p in Path(photos_dir).iterdir() if p.is_file() and p.suffix.lower() in exts])
    if len(imgs) < min_group_size * 2:
        return ([imgs] if imgs else []), []

    stamped: list[tuple[Path, float | None]] = [(p, _read_photo_exif_timestamp(p)) for p in imgs]
    valid_ts = sum(1 for _, ts in stamped if ts is not None)
    if valid_ts < int(0.8 * len(imgs)):
        return [imgs], []

    # Sort chronologically by EXIF capture time (tie-break by filename)
    stamped.sort(key=lambda x: (x[1] if x[1] is not None else 0.0, x[0].name.lower()))
    ordered = [p for p, _ in stamped]
    ts_list = [ts for _, ts in stamped]

    # Collect consecutive time gaps
    all_gaps: list[tuple[int, float]] = []
    for i in range(1, len(ordered)):
        t0, t1 = ts_list[i - 1], ts_list[i]
        if t0 is not None and t1 is not None:
            dt = t1 - t0
            if dt >= fallback_gap_sec:
                all_gaps.append((i, dt))

    if not all_gaps:
        return [ordered], []

    def _split_at_indices(idxs: list[int]) -> list[list[Path]]:
        pts = [0] + sorted(idxs) + [len(ordered)]
        return [ordered[pts[k] : pts[k + 1]] for k in range(len(pts) - 1)]

    # 1. Prefer clear operator flip pauses (>= primary_gap_sec, e.g. 3+ minutes)
    major = [(i, dt) for i, dt in all_gaps if dt >= primary_gap_sec]
    chosen_idxs: list[int] = []
    chosen_gaps: list[float] = []
    for i, dt in sorted(major, key=lambda x: x[0]):
        prev_start = chosen_idxs[-1] if chosen_idxs else 0
        if (i - prev_start) >= min_group_size and (len(ordered) - i) >= min_group_size:
            chosen_idxs.append(i)
            chosen_gaps.append(round(dt, 1))

    if chosen_idxs:
        return _split_at_indices(chosen_idxs), chosen_gaps

    # 2. Fallback: pick the single largest pause >= fallback_gap_sec that splits into 2 valid poses
    for i, dt in sorted(all_gaps, key=lambda x: x[1], reverse=True):
        if i >= min_group_size and (len(ordered) - i) >= min_group_size:
            return _split_at_indices([i]), [round(dt, 1)]

    return [ordered], []


def auto_split_flat_pose_folder(
    photos_dir: Path,
    masks_dir: Path | None,
    work_dir: Path,
) -> list[dict[str, Any]]:
    """Non-destructively hardlink a flat multi-pose photo folder into `work/auto_poses/pose_k/`.

    Never mutates the user's original `photos_dir` or `masks_dir`. Returns `[]` if no multi-pose
    flip breaks are detected (indicating a single continuous pose).
    """
    import os
    import shutil

    split = detect_flat_folder_pose_split(photos_dir)
    groups, gaps, excluded = split["groups"], split["gaps"], split["excluded"]
    if len(groups) < 2:
        return []

    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    mask_by_stem: dict[str, Path] = {}
    if masks_dir is not None and Path(masks_dir).is_dir():
        for mp in Path(masks_dir).iterdir():
            if mp.is_file() and mp.suffix.lower() in exts:
                mask_by_stem[mp.stem.lower()] = mp.resolve()

    auto_root = Path(work_dir).resolve() / "auto_poses"
    if auto_root.exists():
        shutil.rmtree(auto_root, ignore_errors=True)
    auto_root.mkdir(parents=True, exist_ok=True)

    result: list[dict[str, Any]] = []
    for idx, grp in enumerate(groups, start=1):
        p_dir = auto_root / f"pose_{idx}" / "jpg"
        m_dir = auto_root / f"pose_{idx}" / "mask"
        p_dir.mkdir(parents=True, exist_ok=True)
        matched_masks = 0
        for pp in grp:
            dst_p = p_dir / pp.name
            try:
                os.link(pp, dst_p)
            except OSError:
                shutil.copy2(pp, dst_p)
            if mask_by_stem:
                sl = pp.stem.lower()
                mp = mask_by_stem.get(f"{sl}_mask") or mask_by_stem.get(f"{sl}-mask") or mask_by_stem.get(sl)
                if mp is not None:
                    m_dir.mkdir(parents=True, exist_ok=True)
                    dst_m = m_dir / mp.name
                    try:
                        os.link(mp, dst_m)
                    except OSError:
                        shutil.copy2(mp, dst_m)
                    matched_masks += 1
        result.append(
            {
                "pose_id": f"pose_{idx}",
                "photos_dir": p_dir,
                "masks_dir": m_dir if matched_masks > 0 else None,
            }
        )

    counts_str = " / ".join(str(len(g)) for g in groups)
    gaps_str = ", ".join(f"{int(g)}s" for g in gaps)
    focal_str = ""
    if split["method"] == "focal_runs":
        focal_str = " | tiêu cự " + " / ".join(
            f"{(_read_photo_exif_focal(g[0]) or 0):g}mm" for g in groups
        )
    (auto_root / "split_info.json").write_text(
        json.dumps(
            {
                "method": split["method"],
                "poses": [
                    {
                        "pose_id": f"pose_{i}",
                        "count": len(g),
                        "first": g[0].name,
                        "last": g[-1].name,
                        "focal_mm": _read_photo_exif_focal(g[0]),
                    }
                    for i, g in enumerate(groups, start=1)
                ],
                "gaps_sec": gaps,
                "excluded": [p.name for p in excluded],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    excl_str = f" | bỏ {len(excluded)} ảnh lẻ/ảnh mẫu ({', '.join(p.stem for p in excluded[:12])})" if excluded else ""
    print(
        f"[Auto-Split] Thư mục phẳng ({sum(len(g) for g in groups)} ảnh) -> {len(groups)} tư thế "
        f"({counts_str} ảnh; cách chia: {split['method']}; khoảng dừng {gaps_str}){focal_str}{excl_str} tại {auto_root}",
        flush=True,
    )
    return result


def cap_bulk_camera_disable(
    bad_cameras: list[str], audited: int | None, pose_id: str = "", logger: Any = None, max_fraction: float = 0.5
) -> list[str]:
    """Same guard as the single-chunk path of ms_multiface_texture: never drop more than half of a
    pose's cameras on the silhouette-IoU audit alone. The point-raster IoU is biased low (~1 px
    dilation) on small/thin objects in frame, which can flag every camera of a correct pose and
    would remove that whole flip from the texture."""
    bad = list(bad_cameras or [])
    n = int(audited or 0)
    if n > 0 and len(bad) > max_fraction * n:
        if logger:
            logger.warning(
                "Pose %s: IoU audit flagged %d/%d cameras - skipping bulk disable to keep this flip in the texture",
                pose_id,
                len(bad),
                n,
            )
        return []
    return bad


def prepare_joint_rigid_pose(poses_spec: list[dict[str, Any]], work_dir: Path) -> dict[str, Any] | None:
    """Hardlink every pose's photos + masks into one `work/joint_input/` folder.

    A rigid object shot in several flipped poses is one rigid scene once the (moving) backdrop is
    masked out, so all photos can be aligned together in ONE Metashape chunk (as an operator does
    by hand). Returns a pose spec `{pose_id: "pose_joint", joint: True, members: {...}}` or None when
    any pose lacks masks (the backdrop would then tie the poses together wrongly).
    """
    import os

    if len(poses_spec) < 2 or any(not p.get("masks_dir") or not Path(p["masks_dir"]).is_dir() for p in poses_spec):
        return None
    root = Path(work_dir).resolve() / "joint_input"
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    p_dir, m_dir = root / "jpg", root / "mask"
    p_dir.mkdir(parents=True, exist_ok=True)
    m_dir.mkdir(parents=True, exist_ok=True)

    members: dict[str, str] = {}
    for p in poses_spec:
        masks = {mp.stem.lower(): mp for mp in Path(p["masks_dir"]).iterdir() if mp.is_file()}
        for ph in sorted(Path(p["photos_dir"]).iterdir()):
            if not (ph.is_file() and ph.suffix.lower() in _PHOTO_EXTS):
                continue
            stem = ph.stem
            if stem.lower() in {s.lower() for s in members}:
                stem = f"{p['pose_id']}_{ph.stem}"
            sl = ph.stem.lower()
            mp = masks.get(f"{sl}_mask") or masks.get(f"{sl}-mask") or masks.get(sl)
            if mp is None:
                continue
            for src, dst in ((ph, p_dir / f"{stem}{ph.suffix}"), (mp, m_dir / f"{stem}_mask{mp.suffix}")):
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
            members[stem] = p["pose_id"]
    if len(members) < 6:
        return None
    (root / "members.json").write_text(json.dumps(members, indent=1), encoding="utf-8")
    return {"pose_id": "pose_joint", "photos_dir": p_dir, "masks_dir": m_dir, "joint": True, "members": members}


def joint_alignment_quality(
    joint_spec: dict[str, Any],
    cameras_json: Path,
    reg_metrics: dict[str, Any],
    min_pose_aligned_ratio: float = 0.6,
    min_median_iou: float = 0.65,
) -> tuple[bool, str]:
    """Accept the joint chunk only if every original pose is connected and silhouettes agree."""
    try:
        cams = json.loads(Path(cameras_json).read_text(encoding="utf-8")).get("cameras", [])
    except Exception as exc:
        return False, f"cameras.json unreadable ({exc})"
    members: dict[str, str] = joint_spec.get("members", {})
    total: dict[str, int] = {}
    aligned: dict[str, int] = {}
    # photos switched off as blurry before alignment say nothing about whether the pose connected
    off = {str(c.get("label", "")) for c in cams if c.get("enabled") is False and not c.get("aligned")}
    for stem, pid in members.items():
        total[pid] = total.get(pid, 0) + (stem not in off)
    for c in cams:
        pid = members.get(str(c.get("label", "")))
        if pid and c.get("aligned") and c.get("transform_c2w"):
            aligned[pid] = aligned.get(pid, 0) + 1
    ratios = {pid: aligned.get(pid, 0) / max(1, n) for pid, n in total.items()}
    audit = reg_metrics.get("silhouette_audit") or {}
    med_iou = float(audit.get("median_iou") or 0.0)
    detail = ", ".join(f"{pid} {aligned.get(pid, 0)}/{total[pid]}" for pid in sorted(total)) + (f" ({len(off)} blurry photos off)" if off else "") + f" | median IoU {med_iou:.3f}"
    weak = [pid for pid, r in ratios.items() if r < min_pose_aligned_ratio]
    if weak:
        return False, f"poses not connected ({', '.join(weak)}): {detail}"
    if med_iou < min_median_iou:
        return False, f"silhouette IoU too low: {detail}"
    return True, detail


def discover_pose_dirs(
    poses: list[Path] | None,
    pose_masks: list[Path] | None,
    photos_parent: Path | None = None,
    allow_single_pose: bool = False,
    single_masks: Path | None = None,
    auto_split_work_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Resolve list of `{pose_id, photos_dir, masks_dir}` from explicit `--poses` or parent folder.

    When a multi-face mode receives ONE flat photo folder (e.g. `83-kl17/jpg/` containing multiple
    flipped turntable turns) and `auto_split_work_dir` is provided, automatically splits it into
    zero-copy hardlinked `pose_1/`, `pose_2/`, ... folders by EXIF flip pauses!
    """
    result: list[dict[str, Any]] = []
    if poses:
        masks_list = list(pose_masks) if pose_masks else []
        for idx, p in enumerate(poses):
            p = Path(p).resolve()
            if (p / "jpg").is_dir():
                photo_d = p / "jpg"
                auto_mask = (p / "mask") if (p / "mask").is_dir() else ((p / "masks") if (p / "masks").is_dir() else None)
            else:
                photo_d = p
                auto_mask = None
            mask_d = Path(masks_list[idx]).resolve() if idx < len(masks_list) and masks_list[idx] else auto_mask
            result.append(
                {
                    "pose_id": f"pose_{idx + 1}",
                    "photos_dir": photo_d,
                    "masks_dir": mask_d,
                }
            )
        if allow_single_pose or len(result) >= 2:
            return result

    if photos_parent is not None:
        parent = Path(photos_parent).resolve()
        from core.batch_manager import POSE_SORT_PRIORITY
        sub_dirs = [
            d
            for d in parent.iterdir()
            if d.is_dir() and (d.name.lower().startswith("pose") or d.name.lower() in POSE_SORT_PRIORITY)
        ]
        sub_dirs.sort(key=lambda d: (POSE_SORT_PRIORITY.get(d.name.lower(), 50), d.name.lower()))
        for idx, sub in enumerate(sub_dirs):
            photo_d = (sub / "jpg") if (sub / "jpg").is_dir() else sub
            mask_d = (sub / "mask") if (sub / "mask").is_dir() else None
            result.append({"pose_id": sub.name, "photos_dir": photo_d, "masks_dir": mask_d})
        if not result:
            mask_d = Path(single_masks).resolve() if single_masks else ((parent.parent / "mask") if (parent.parent / "mask").is_dir() else None)
            if allow_single_pose:
                result.append({"pose_id": "pose_1", "photos_dir": parent, "masks_dir": mask_d})
            elif auto_split_work_dir is not None:
                result.append({"pose_id": "pose_1", "photos_dir": parent, "masks_dir": mask_d})

    # If a single flat folder was passed to a multi-face mode, attempt non-destructive EXIF pose auto-split!
    if len(result) == 1 and not allow_single_pose and auto_split_work_dir is not None:
        split_poses = auto_split_flat_pose_folder(
            photos_dir=Path(result[0]["photos_dir"]),
            masks_dir=Path(result[0]["masks_dir"]) if result[0].get("masks_dir") else None,
            work_dir=auto_split_work_dir,
        )
        if len(split_poses) >= 2:
            return split_poses

    min_req = 1 if allow_single_pose else 2
    if len(result) < min_req:
        raise ValueError(
            "Multi-face modes require at least 2 pose photo folders via `--poses pose1 pose2` "
            "(or a `--photos` directory containing `pose_1/`, `pose_2/` subfolders)."
        )
    return result


def _obj_has_uv_coords(obj_path: Path) -> bool:
    """Quickly verify that an OBJ file actually contains `vt ` UV coordinates before resuming."""
    if not obj_path.is_file():
        return False
    try:
        with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if ln.startswith("vt "):
                    return True
                if ln.startswith("f "):
                    return "/" in ln and "//" not in ln.split()[1]
    except Exception:
        return False
    return False


def _write_final_master_obj_and_mtl(
    master_uv_obj: Path,
    blended_tex_paths: list[Path],
    out_obj_path: Path,
) -> tuple[Path, list[Path]]:
    """Copy master_with_uv.obj (100% original STL mm geometry + Shared UV) and attach blended textures."""
    out_obj_path = Path(out_obj_path)
    out_dir = out_obj_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    mtl_name = f"{out_obj_path.stem}.mtl"
    mtl_path = out_dir / mtl_name

    # Collect existing usemtl names from master_uv_obj (or default to material_0)
    lines = master_uv_obj.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    mat_names: list[str] = []
    for line in lines:
        if line.startswith("usemtl "):
            m = line[len("usemtl ") :].strip()
            if m not in mat_names:
                mat_names.append(m)
    if not mat_names:
        mat_names = ["material_0"]

    final_tex_paths: list[Path] = []
    mtl_blocks: list[str] = []
    for idx, tex_src in enumerate(blended_tex_paths):
        suffix = "" if idx == 0 else str(idx)
        dst_tex = out_dir / f"{out_obj_path.stem}{suffix}.png"
        if Path(tex_src).resolve() != dst_tex.resolve():
            shutil.copy2(tex_src, dst_tex)
        final_tex_paths.append(dst_tex)
        m_name = mat_names[idx] if idx < len(mat_names) else f"material_{idx}"
        mtl_blocks.append(
            f"newmtl {m_name}\n"
            f"Ka 1.000000 1.000000 1.000000\n"
            f"Kd 1.000000 1.000000 1.000000\n"
            f"Ks 0.000000 0.000000 0.000000\n"
            f"Ns 0.000000\n"
            f"d 1.000000\n"
            f"illum 1\n"
            f"map_Kd {dst_tex.name}\n\n"
        )

    mtl_path.write_text("".join(mtl_blocks), encoding="utf-8")

    # Place `mtllib` + `o <stem>` at top, and place `usemtl` immediately before `f ` faces
    # (standard Wavefront OBJ compliance while keeping v/vt/vn/f 100% verbatim!)
    out_lines: list[str] = [f"mtllib {mtl_name}\n", f"o {out_obj_path.stem}\n"]
    has_usemtl_before_faces = False
    first_face_seen = False
    for line in lines:
        if line.startswith(("mtllib ", "o ")):
            continue
        if line.startswith("usemtl "):
            if not first_face_seen:
                # Defer leading usemtl until right before the first `f ` block
                continue
            out_lines.append(line)
            continue
        if (not first_face_seen) and line.startswith("f "):
            first_face_seen = True
            if not has_usemtl_before_faces:
                out_lines.append(f"usemtl {mat_names[0]}\n")
                out_lines.append("s 1\n")
                has_usemtl_before_faces = True
        out_lines.append(line)

    out_obj_path.write_text("".join(out_lines), encoding="utf-8")
    return mtl_path, final_tex_paths


def run_multiface_pipeline(
    artifact_type: str,
    stl_path: Path,
    poses_spec: list[dict[str, Any]],
    out_dir: Path,
    config: dict[str, Any],
    work_dir: Path | None = None,
    out_name: str | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute the complete multi-face / 2-sided pipeline for `rigid-multiface`, `thin-2sided`, or `soft-deformable`."""
    if artifact_type not in {"rigid-multiface", "thin-2sided", "soft-deformable"}:
        raise ValueError(f"Unsupported multiface artifact_type: {artifact_type}")

    stl_path = Path(stl_path).resolve()
    out_dir = Path(out_dir).resolve()
    work_dir = Path(work_dir).resolve() if work_dir else (out_dir / "work")
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(work_dir)
    t_pipeline_start = time.perf_counter()
    stage_timings: dict[str, float] = {}
    state = PipelineState.load_or_create(
        work_dir=work_dir,
        stl_path=stl_path,
        photos_dir=poses_spec[0]["photos_dir"],
        out_dir=out_dir,
        masks_dir=poses_spec[0].get("masks_dir"),
        resume=resume,
    )

    ms_cfg = config.get("metashape", {})
    mf_cfg = config.get("multiface", {})
    restore_cfg = config.get("restore", {})

    engine, engine_exe = resolve_photogrammetry_engine(config)
    metashape_exe = engine_exe
    ms_timeout = int(
        config.get("realityscan", {}).get("timeout_seconds", ms_cfg.get("timeout_seconds", 7200))
        if engine == "realityscan"
        else ms_cfg.get("timeout_seconds", 7200)
    )
    erode_px = int(ms_cfg.get("mask_erode_px", 20))
    tex_size = int(ms_cfg.get("texture_size", 8192))
    # Shared-UV blending modes default to 1 high-res page (or config page_count)
    use_shared_uv_blend = (artifact_type != "rigid-multiface") or (engine == "realityscan")
    page_count = int(mf_cfg.get("shared_uv_pages", 1)) if use_shared_uv_blend else int(ms_cfg.get("page_count", 2))

    logger.info("======================================================================")
    logger.info(
        "stl-tex-harness MULTIFACE | engine=%s | type=%s | poses=%d | resume=%s",
        engine.upper(),
        artifact_type,
        len(poses_spec),
        resume,
    )
    logger.info("STL:    %s", stl_path)
    for p in poses_spec:
        logger.info("  %s -> photos=%s | masks=%s", p["pose_id"], p["photos_dir"], p.get("masks_dir"))
    logger.info("======================================================================")

    # -------------------------------------------------------------------------
    # STAGE 1: Read-only STL inspection (single standard STL, never modified)
    # -------------------------------------------------------------------------
    stage1 = "stage1_inspect_stl"
    t0 = time.perf_counter()
    if resume and state.is_stage_done(stage1) and state.get_stage_metrics(stage1):
        orig_metrics = state.get_stage_metrics(stage1)
    else:
        state.mark_stage_started(stage1)
        orig_metrics = inspect_stl(stl_path, logger=logger)
        state.mark_stage_done(stage1, orig_metrics)
    stage_timings[stage1] = round(time.perf_counter() - t0, 2)

    # Sample STL surface points once for thin-axis detection & 2D contour optimization
    stl_pcd = _sample_mesh_to_pcd(stl_path, num_samples=50000, seed=42)
    stl_pts = np.asarray(stl_pcd.points, dtype=np.float64)
    thin_axis = detect_thin_normal_axis(stl_pts) if artifact_type == "thin-2sided" else None

    # -------------------------------------------------------------------------
    # STAGE 1B (Metashape): Build ONE Fixed Shared-UV Master OBJ before poses
    # (For RealityScan, built right after Pose 1 aligns so an active component exists.)
    # -------------------------------------------------------------------------
    master_uv_obj = work_dir / "master_with_uv.obj"
    if engine == "metashape" and artifact_type in {"thin-2sided", "soft-deformable"}:
        uv_stage = "stage1b_build_master_uv"
        t0 = time.perf_counter()
        if resume and state.is_stage_done(uv_stage) and _obj_has_uv_coords(master_uv_obj):
            logger.info("[RESUME] Skipping %s (master_with_uv.obj exists with valid UVs).", uv_stage)
        else:
            state.mark_stage_started(uv_stage)
            uv_metrics_path = work_dir / "master_uv_metrics.json"
            _run_metashape_script(
                metashape_exe=metashape_exe,
                script_path=MS_SCRIPTS_DIR / "ms_multiface_texture.py",
                script_args=[
                    "--mode", "build-master-uv",
                    "--project", str(work_dir / "master_uv.psx"),
                    "--stl", str(stl_path),
                    "--out-obj", str(master_uv_obj),
                    "--metrics-out", str(uv_metrics_path),
                    "--texture-size", str(tex_size),
                    "--page-count", str(page_count),
                    "--mapping-mode", str(ms_cfg.get("uv_mapping_mode", "GenericMapping")),
                ],
                timeout_seconds=ms_timeout,
                logger=logger,
            )
            state.mark_stage_done(uv_stage, json.loads(uv_metrics_path.read_text(encoding="utf-8")))
        stage_timings[uv_stage] = round(time.perf_counter() - t0, 2)

    # -------------------------------------------------------------------------
    # STAGE 2 & 3 (Per-Pose): Align -> Register (Rigid / Thin 2D Contour / Soft Non-Rigid TPS)
    # -------------------------------------------------------------------------
    pose_results: list[dict[str, Any]] = []
    need_rough_mesh = artifact_type == "soft-deformable"

    # Adaptive camera model fitting: a zoom shoot (several focal lengths across the session) is
    # calibrated per focal group with few photos each -> let Metashape choose the lens terms.
    adaptive_mode = str(ms_cfg.get("adaptive_fitting", "auto")).strip().lower()
    if adaptive_mode in ("true", "1", "yes"):
        adaptive_mode = "on"
    elif adaptive_mode in ("false", "0", "no"):
        adaptive_mode = "off"
    if adaptive_mode not in ("auto", "on", "off"):
        adaptive_mode = "auto"
    session_focals = distinct_focal_lengths([p["photos_dir"] for p in poses_spec])
    if adaptive_mode == "auto" and len(session_focals) > 1:
        adaptive_mode = "on"
    if engine != "realityscan":
        logger.info(
            "Session focal lengths: %s mm -> adaptive camera model fitting = %s",
            ", ".join(f"{f:g}" for f in session_focals) or "n/a",
            adaptive_mode,
        )

    # Rigid multi-pose + masks: align all photos in ONE chunk (strict masks) first; per-pose
    # alignment of a single turntable ring is weak (few tie points, degenerate ICP) and each pose
    # then needs its own ambiguous STL registration. Falls back to per-pose if the joint chunk
    # leaves a pose unconnected or its silhouettes disagree.
    run_list: list[dict[str, Any]] = list(poses_spec)
    joint_fallback: list[dict[str, Any]] = []
    joint_info: dict[str, Any] | None = None
    if (
        artifact_type == "rigid-multiface"
        and engine == "metashape"
        and bool(mf_cfg.get("rigid_joint_align", True))
        and str(mf_cfg.get("rigid_outline_register") or "off").lower() != "always"
        and len(poses_spec) >= 2
    ):
        joint_spec = prepare_joint_rigid_pose(poses_spec, work_dir)
        if joint_spec is not None:
            logger.info(
                "Joint rigid alignment: %d photos from %d poses in one chunk (strict masks).",
                len(joint_spec["members"]),
                len(poses_spec),
            )
            joint_fallback = list(poses_spec)
            poses_spec = [joint_spec]
            run_list = [joint_spec]
        else:
            logger.info("Joint rigid alignment skipped (a pose has no masks) -> per-pose alignment.")

    def _pose_cam_dir_in_stl(t_path: Path, cams_json: Path) -> np.ndarray | None:
        """Mean camera position of a registered pose minus the STL centroid (STL frame)."""
        cams = extract_camera_centers_ms(cams_json)
        if len(cams) == 0:
            return None
        T_p = np.load(str(t_path))
        return ((T_p[:3, :3] @ cams.T).T + T_p[:3, 3]).mean(axis=0) - stl_pts.mean(axis=0)

    def _soft_register(
        p_work: Path, opposite_dir: np.ndarray | None, forced_T: np.ndarray | None = None
    ) -> dict[str, Any]:
        """Soft pose: rigid/similarity registration of the STL to rough_mesh_k."""
        import open3d as o3d

        p_rough = p_work / "rough_mesh.obj"
        p_cams = p_work / "cameras.json"
        t_ms_to_stl_path = p_work / "T_ms_to_stl.npy"

        # Sample dense surface points from rough_mesh_k so registration benefits from:
        #   1. Complete dense surface (even on plain/untextured cloth backs),
        #   2. Silhouette IoU Anti-Flip Selection (never confuses top/bottom or 180-deg flip),
        #   3. CloudCompare 2.14 CLI scale-aware ICP + per-camera Silhouette IoU audit!
        rough_pcd = _sample_mesh_to_pcd(p_rough, num_samples=60000, seed=43)
        rough_cloud_ply = p_work / "rough_cloud.ply"
        o3d.io.write_point_cloud(str(rough_cloud_ply), rough_pcd, write_ascii=False)

        reg_m = register_stl_to_tie_points(
            stl_path=stl_path,
            tie_points_ply=rough_cloud_ply,
            cameras_json_path=p_cams,
            work_dir=p_work,
            config=config,
            strategy="default",
            logger=logger,
            opposite_of_cam_dir=opposite_dir,
            forced_init_T_ms_to_stl=forced_T,
        )
        # Safety net if global candidates still missed opposite hemisphere
        if opposite_dir is not None and forced_T is None:
            _, flip_info = ensure_opposite_hemisphere_registration(
                T_ms_to_stl=np.load(str(t_ms_to_stl_path)),
                pose1_cam_dir=opposite_dir,
                tie_points_ply=rough_cloud_ply,
                stl_path=stl_path,
                stl_pts=stl_pts,
                cameras_json_path=p_cams,
                work_dir=p_work,
                config=config,
                logger=logger,
            )
            if flip_info is not None:
                reg_m["opposite_hemisphere_fix"] = flip_info
                reg_m["fitness"] = flip_info["fitness"]
                reg_m["inlier_rmse_mm"] = flip_info["inlier_rmse_mm"]
                reg_m["median_error_mm"] = flip_info["median_error_mm"]
                reg_m["silhouette_audit"] = flip_info["silhouette_audit"]
        return reg_m

    def _soft_warp(pid: str, p_work: Path, masks_dir: Any, reg_m: dict[str, Any]) -> dict[str, Any]:
        """Soft pose: TPS-warp the master UV copy onto rough_mesh_k, then re-audit IoU."""
        p_rough = p_work / "rough_mesh.obj"
        p_cams = p_work / "cameras.json"
        t_ms_to_stl_path = p_work / "T_ms_to_stl.npy"
        warped_uv_obj = p_work / "warped_with_uv.obj"
        T_stl_to_ms = np.load(reg_m["T_total_path"])

        cam_centers_ms = extract_camera_centers_ms(p_cams)
        warp_m = warp_mesh_nonrigid_tps(
            master_uv_obj_path=master_uv_obj,
            target_rough_mesh_path=p_rough,
            T_stl_to_ms=T_stl_to_ms,
            out_warped_obj_path=warped_uv_obj,
            camera_centers_ms=cam_centers_ms,
            num_anchors=int(mf_cfg.get("tps_anchors", 300)),
            max_displacement_ratio=float(mf_cfg.get("tps_max_displacement_ratio", 0.16)),
            smoothing_ratio=float(mf_cfg.get("tps_smoothing_ratio", 0.015)),
            iterations=int(mf_cfg.get("tps_iterations", 3)),
            cameras_json_path=p_cams,
            eroded_masks_dir=(p_work / "masks_eroded" if (p_work / "masks_eroded").is_dir() else masks_dir),
            logger=logger,
            occlusion_visibility=bool(mf_cfg.get("soft_flip_bend", False)),
        )
        reg_m["nonrigid_warp"] = warp_m
        # Re-audit per-camera Silhouette IoU directly on the WARPED mesh in pose MS space
        # so deformed poses (e.g. flipped ruffled pillows) get accurate post-warp IoU
        # instead of falsely flagging all cameras from their pre-warp rigid silhouette!
        if warp_m.get("error_reduction_pct", 0.0) > 5.0 and warped_uv_obj.is_file():
            try:
                from core.nonrigid_warp import read_obj_vertices_and_lines
                from core.silhouette_qa import audit_all_cameras_iou

                w_verts, _, _ = read_obj_vertices_and_lines(warped_uv_obj)
                rng_w = np.random.default_rng(13)
                sub_w = w_verts[rng_w.choice(len(w_verts), min(25000, len(w_verts)), replace=False)]
                min_cam_iou = float(config.get("registration", {}).get("min_camera_iou", 0.80))
                post_iou = audit_all_cameras_iou(
                    stl_pts=sub_w,
                    cameras_json_path=p_cams,
                    T_ms_to_stl=np.eye(4, dtype=np.float64),
                    min_camera_iou=min_cam_iou,
                    logger=logger,
                )
                cam_iou_p = p_work / "camera_iou.json"
                # On flat soft-deformable objects (e.g. pillows, tall_ratio <= 0.65) where a
                # flipped pose required significant non-rigid warping (median_deform_mm > 4.0),
                # low grazing horizon cameras (< 30 deg) look edge-on across thin 2mm ruffle rims
                # and stretch tiny Z residuals 5-10x inward. Filter them automatically when
                # >= 16 overhead/mid cameras remain!
                bbox_sz = np.asarray(orig_metrics["orig_bbox_size"], dtype=np.float64)
                flat_ratio = float(bbox_sz.min() / max(bbox_sz.max(), 1e-6))
                if float(warp_m.get("median_deform_mm", 0.0)) > 4.0 and flat_ratio <= 0.45:
                    try:
                        cd_p = json.loads(p_cams.read_text(encoding="utf-8"))
                        T_p_to_stl = np.load(str(t_ms_to_stl_path))
                        c_stl = np.asarray(orig_metrics["orig_bbox_center"], dtype=np.float64)
                        thin_idx = int(np.argmin(bbox_sz))
                        cam_pos_list = []
                        for cc in cd_p.get("cameras", []):
                            if cc.get("aligned") and cc.get("enabled") and cc.get("transform_c2w"):
                                M_c = np.asarray(cc["transform_c2w"], dtype=np.float64).reshape(4, 4)
                                pos_s = T_p_to_stl[:3, :3] @ M_c[:3, 3] + T_p_to_stl[:3, 3]
                                cam_pos_list.append((cc["label"], pos_s))
                        if len(cam_pos_list) >= 24:
                            mean_dir = np.mean([p - c_stl for _, p in cam_pos_list], axis=0)
                            ax_sign = 1.0 if mean_dir[thin_idx] >= 0.0 else -1.0
                            grazing_lbls = []
                            kept_cnt = 0
                            for lbl_c, pos_s in cam_pos_list:
                                dv = pos_s - c_stl
                                h_comp = ax_sign * dv[thin_idx]
                                p_comp = float(np.sqrt(max(0.0, float(np.dot(dv, dv)) - dv[thin_idx] ** 2)))
                                elev_deg = float(np.degrees(np.arctan2(h_comp, max(p_comp, 1e-6))))
                                if elev_deg < 30.0:
                                    grazing_lbls.append(lbl_c)
                                else:
                                    kept_cnt += 1
                            if grazing_lbls and kept_cnt >= 16:
                                merged_bad = sorted(set(post_iou.get("bad_cameras", [])) | set(grazing_lbls))
                                post_iou["grazing_filtered_cameras"] = grazing_lbls
                                post_iou["bad_cameras"] = merged_bad
                                logger.info(
                                    "Deformed flat pose (%s): filtered %d grazing cameras (<30 deg), keeping %d overhead/mid cams.",
                                    pid,
                                    len(grazing_lbls),
                                    kept_cnt,
                                )
                    except Exception as exc_gr:
                        logger.warning("Grazing camera elevation filter skipped on %s: %s", pid, exc_gr)

                cam_iou_p.write_text(json.dumps(post_iou, indent=2), encoding="utf-8")
                reg_m["silhouette_audit_pre_warp"] = reg_m.get("silhouette_audit")
                reg_m["silhouette_audit"] = post_iou
                logger.info(
                    "Post-warp silhouette audit (%s): med_iou=%.4f (flagged=%d)",
                    pid,
                    float(post_iou.get("median_iou") or 0.0),
                    len(post_iou.get("bad_cameras", [])),
                )
            except Exception as exc_pw:
                logger.warning("Post-warp silhouette re-audit skipped on %s: %s", pid, exc_pw)
        return reg_m

    for _run_i, pspec in enumerate(run_list):
        idx = len(pose_results)
        pid = pspec["pose_id"]
        p_work = work_dir / pid
        p_work.mkdir(parents=True, exist_ok=True)
        p_psx = p_work / ("project.rsproj" if engine == "realityscan" else "project.psx")
        p_tp = p_work / "tie_points.ply"
        p_cams = p_work / "cameras.json"
        p_rough = p_work / "rough_mesh.obj"
        p_align_metrics_path = p_work / "ms_align_metrics.json"

        # Auto-normalize masks for any EXIF orientation / resolution mismatch before Stage 2!
        if pspec.get("masks_dir"):
            pspec["masks_dir"] = normalize_masks_for_metashape(
                photos_dir=pspec["photos_dir"],
                masks_dir=pspec["masks_dir"],
                out_dir=p_work / "masks_aligned_raw",
                logger=logger,
            )

        # --- Stage 2k: Photogrammetry Align ---
        s2_name = f"stage2_align_{pid}"
        t0 = time.perf_counter()
        s2_ok = p_psx.exists() and p_tp.exists() and p_cams.exists() and ((not need_rough_mesh) or p_rough.exists())
        if resume and state.is_stage_done(s2_name) and s2_ok:
            align_m = state.get_stage_metrics(s2_name)
            logger.info("[RESUME] Skipping %s", s2_name)
        else:
            state.mark_stage_started(s2_name)
            if engine == "realityscan":
                align_m = rs_align_and_rough(
                    rs_exe=engine_exe,
                    photos_dir=pspec["photos_dir"],
                    project_out=p_psx,
                    tie_points_out=p_tp,
                    cameras_out=p_cams,
                    metrics_out=p_align_metrics_path,
                    config=config,
                    masks_dir=pspec.get("masks_dir"),
                    build_rough_mesh=need_rough_mesh,
                    rough_out=p_rough if need_rough_mesh else None,
                    logger=logger,
                )
            else:
                args = [
                    "--photos", str(pspec["photos_dir"]),
                    "--project", str(p_psx),
                    "--tie-points-out", str(p_tp),
                    "--cameras-out", str(p_cams),
                    "--metrics-out", str(p_align_metrics_path),
                    "--min-quality", str(ms_cfg.get("min_image_quality", 0.5)),
                    "--match-downscale", str(ms_cfg.get("match_downscale", 0)),
                    "--keypoint-limit", str(ms_cfg.get("keypoint_limit", 60000)),
                    "--tiepoint-limit", str(ms_cfg.get("tiepoint_limit", 4000)),
                    "--reproj-filter", str(ms_cfg.get("gradual_selection_reproj_px", 0.6)),
                    "--adaptive-fitting", adaptive_mode,
                ]
                if pspec.get("masks_dir"):
                    args.extend(["--masks", str(pspec["masks_dir"])])
                    if pspec.get("joint") or not bool(ms_cfg.get("mask_tiepoints_only", True)):
                        args.append("--filter-mask-strict")
                if need_rough_mesh:
                    args.extend(
                        [
                            "--build-rough-mesh",
                            "--rough-out", str(p_rough),
                            "--depth-downscale", str(ms_cfg.get("depth_downscale", 4)),
                            "--face-count", str(ms_cfg.get("rough_face_count", "medium")),
                        ]
                    )
                _run_metashape_script(
                    metashape_exe=metashape_exe,
                    script_path=MS_SCRIPTS_DIR / "ms_align_and_rough.py",
                    script_args=args,
                    timeout_seconds=ms_timeout,
                    logger=logger,
                )
                align_m = json.loads(p_align_metrics_path.read_text(encoding="utf-8"))
                # Purge any residual turntable/background tie points that leaked past Metashape's
                # `mask_tiepoints=True` (prevents ICP scale collapse on white turntables with markers!)
                if pspec.get("masks_dir") and p_tp.is_file() and p_cams.is_file():
                    try:
                        tp_kept, tp_rem = filter_tie_points_by_masks(
                            tie_points_ply=p_tp,
                            cameras_data=json.loads(p_cams.read_text(encoding="utf-8")),
                            max_views=20,
                            render_scale=0.25,
                            min_fg_ratio=0.65,
                            logger=logger,
                        )
                        align_m["tie_points_count_filtered"] = tp_kept
                        align_m["removed_bg_tie_points_mask_proj"] = tp_rem
                    except Exception as exc_f:
                        logger.warning("Mask projection tie-point filter skipped on %s: %s", pid, exc_f)
            state.mark_stage_done(s2_name, align_m)
        stage_timings[s2_name] = round(time.perf_counter() - t0, 2)

        # Under RealityScan, build Master Shared-UV right after Pose 1 aligns (anchor component ready!)
        if engine == "realityscan" and idx == 0 and use_shared_uv_blend:
            uv_stage = "stage1b_build_master_uv"
            t_uv = time.perf_counter()
            if resume and state.is_stage_done(uv_stage) and _obj_has_uv_coords(master_uv_obj):
                logger.info("[RESUME] Skipping %s (master_with_uv.obj exists with valid UVs).", uv_stage)
            else:
                state.mark_stage_started(uv_stage)
                uv_metrics_path = work_dir / "master_uv_metrics.json"
                uv_m = rs_build_master_uv(
                    rs_exe=engine_exe,
                    anchor_project_rsproj=p_psx,
                    stl_path=stl_path,
                    out_uv_obj=master_uv_obj,
                    metrics_out=uv_metrics_path,
                    config=config,
                    texture_size=tex_size,
                    page_count=page_count,
                    logger=logger,
                )
                state.mark_stage_done(uv_stage, uv_m)
            stage_timings[uv_stage] = round(time.perf_counter() - t_uv, 2)

        # --- Stage 3k: Registration (+ Thin 2D Contour OR Soft Non-Rigid TPS Warp) ---
        s3_name = f"stage3_register_{pid}"
        t0 = time.perf_counter()
        t_ms_to_stl_path = p_work / "T_ms_to_stl.npy"
        warped_uv_obj = p_work / "warped_with_uv.obj"
        s3_ok = (
            t_ms_to_stl_path.exists()
            and ((artifact_type != "soft-deformable") or _obj_has_uv_coords(warped_uv_obj))
        )

        if resume and state.is_stage_done(s3_name) and s3_ok:
            reg_m = state.get_stage_metrics(s3_name)
            logger.info("[RESUME] Skipping %s", s3_name)
        else:
            state.mark_stage_started(s3_name)
            if artifact_type == "soft-deformable":
                p1_dir_hint = None
                if len(poses_spec) == 2 and idx == 1 and pose_results:
                    p1_dir_hint = _pose_cam_dir_in_stl(pose_results[0]["T_ms_to_stl_path"], pose_results[0]["cameras_json"])

                reg_m = _soft_register(p_work, p1_dir_hint)

                if p1_dir_hint is not None:
                    p0 = pose_results[0]
                    p0_work = Path(p0["work_dir"])
                    p0_changed = False
                    # (a) Joint 2-pose orientation: if Pose 2 alone clearly prefers the hemisphere
                    # the Pose 1 lock forbade, and the best Pose 1 candidate opposite it scores a
                    # higher summed silhouette IoU, redo BOTH (Pose 1 was upside down).
                    if bool(mf_cfg.get("soft_joint_orientation", True)):
                        joint = choose_joint_two_pose_orientation(
                            p0["reg_metrics"],
                            reg_m,
                            min_gain=float(mf_cfg.get("soft_joint_orientation_min_gain", 0.02)),
                        )
                        if joint is not None:
                            logger.info(
                                "Joint 2-pose orientation: summed IoU %.4f -> %.4f with %s (%s) + %s (%s); re-registering both poses.",
                                joint["score_current"],
                                joint["score_joint"],
                                p0["pose_id"],
                                joint["pose1_candidate"],
                                pid,
                                joint["pose2_candidate"],
                            )
                            new_p0 = _soft_register(p0_work, np.asarray(joint["pose2_cam_dir"], dtype=np.float64))
                            new_p0["joint_orientation"] = joint
                            p0["reg_metrics"] = new_p0
                            p0_changed = True
                            reg_m = _soft_register(p_work, _pose_cam_dir_in_stl(p0["T_ms_to_stl_path"], p0["cameras_json"]))
                            reg_m["joint_orientation"] = joint
                    # (b) 180-deg yaw: a box-like body fits equally well rotated about the viewing
                    # axis. Check the geometrically weaker pose against the other one by fabric
                    # detail (stencils, seams) on the side band both poses see.
                    if bool(mf_cfg.get("soft_photo_yaw_check", True)):
                        try:
                            from core.photo_consistency import check_yaw180_by_photo_consistency

                            weak_is_p0 = float(p0["reg_metrics"].get("fitness", 0.0)) <= float(reg_m.get("fitness", 0.0))
                            w_work, r_work = (p0_work, p_work) if weak_is_p0 else (p_work, p0_work)
                            w_dir = _pose_cam_dir_in_stl(w_work / "T_ms_to_stl.npy", w_work / "cameras.json")
                            yaw = check_yaw180_by_photo_consistency(
                                stl_path=stl_path,
                                weak_cameras_json=w_work / "cameras.json",
                                T_weak=np.load(str(w_work / "T_ms_to_stl.npy")),
                                ref_cameras_json=r_work / "cameras.json",
                                T_ref=np.load(str(r_work / "T_ms_to_stl.npy")),
                                weak_cam_dir=w_dir,
                                min_gain=float(mf_cfg.get("soft_photo_yaw_min_gain", 0.10)),
                                logger=logger,
                            )
                            yaw_info = {
                                "weak_pose": w_work.name,
                                "current": yaw["current"],
                                "yaw180": yaw["yaw180"],
                                "applied": yaw["apply"],
                            }
                            if yaw["apply"]:
                                ref_dir = _pose_cam_dir_in_stl(r_work / "T_ms_to_stl.npy", r_work / "cameras.json")
                                new_w = _soft_register(w_work, ref_dir, forced_T=yaw["T_yaw"])
                                new_w["photo_yaw_check"] = yaw_info
                                if weak_is_p0:
                                    p0["reg_metrics"] = new_w
                                    p0_changed = True
                                else:
                                    reg_m = new_w
                            else:
                                (p0["reg_metrics"] if weak_is_p0 else reg_m)["photo_yaw_check"] = yaw_info
                                if weak_is_p0:
                                    state.mark_stage_done(f"stage3_register_{p0['pose_id']}", p0["reg_metrics"])
                        except Exception as exc_yaw:
                            logger.warning("Photo yaw check skipped: %s", exc_yaw)
                    if p0_changed:
                        p0_spec = next((s for s in poses_spec if s["pose_id"] == p0["pose_id"]), {})
                        p0["reg_metrics"] = _soft_warp(p0["pose_id"], p0_work, p0_spec.get("masks_dir"), p0["reg_metrics"])
                        state.mark_stage_done(f"stage3_register_{p0['pose_id']}", p0["reg_metrics"])

                bent = None
                if p1_dir_hint is not None and bool(mf_cfg.get("soft_flip_bend", False)) and engine == "metashape":
                    from core.soft_flip_register import register_flipped_pose

                    p0 = pose_results[0]
                    p0_spec = next((s for s in poses_spec if s["pose_id"] == p0["pose_id"]), {})
                    bent = register_flipped_pose(
                        {**p0_spec, "work_dir": p0["work_dir"]}, {**pspec, "work_dir": p_work}, work_dir, master_uv_obj, reg_m,
                        lambda a: _run_metashape_script(metashape_exe=metashape_exe, script_path=MS_SCRIPTS_DIR / "ms_background_align.py",
                                                        script_args=a, timeout_seconds=ms_timeout, logger=logger),
                        min_camera_iou=float(config.get("registration", {}).get("min_camera_iou", 0.80)),
                        logger=logger,
                    )
                reg_m = bent or _soft_warp(pid, p_work, pspec.get("masks_dir"), reg_m)
            elif artifact_type == "thin-2sided":
                side_sign = 1 if idx == 0 else -1
                _, reg_m = register_thin_plane_to_tie_points(
                    stl_path=stl_path,
                    stl_pts=stl_pts,
                    tie_points_ply=p_tp,
                    cameras_json_path=p_cams,
                    work_dir=p_work,
                    config=config,
                    thin_axis=thin_axis,
                    side_sign=side_sign,
                    num_inplane_angles=int(mf_cfg.get("thin_sweep_angles", 24)),
                    logger=logger,
                )
                if idx == 1 and pose_results and bool(mf_cfg.get("thin_pattern_orientation_check", True)):
                    try:
                        from core.silhouette_qa import audit_all_cameras_iou
                        from core.thin_pattern_sync import verify_thin_back_orientation_by_pattern

                        T1 = np.load(str(pose_results[0]["T_ms_to_stl_path"]))
                        T2 = np.load(str(t_ms_to_stl_path))
                        T2_checked, ori_info = verify_thin_back_orientation_by_pattern(
                            stl_pts=stl_pts,
                            cameras_a=pose_results[0]["cameras_json"],
                            T_a=T1,
                            cameras_b=p_cams,
                            T_b=T2,
                            thin_axis=thin_axis,
                            min_ncc_gain=float(mf_cfg.get("thin_pattern_orientation_min_gain", 0.06)),
                            logger=logger,
                        )
                        reg_m["thin_pattern_orientation"] = ori_info
                        if ori_info.get("applied"):
                            from core.thin_pattern_sync import turn_front_instead

                            p0 = pose_results[0]
                            T1_turned, which = turn_front_instead(
                                stl_pts, p0["cameras_json"], T1, p_cams, T2, T2_checked, thin_axis, ori_info["chosen_deg"]
                            )
                            ori_info.update(which, turned_pose="pose_2" if T1_turned is None else p0["pose_id"])
                            logger.info("Outline fit picks the turned face: %s (%s)", ori_info["turned_pose"], which)
                            t_dir, t_cams, T_new, t_reg = (
                                (p_work, p_cams, T2_checked, reg_m) if T1_turned is None
                                else (Path(p0["work_dir"]), p0["cameras_json"], T1_turned, p0["reg_metrics"])
                            )
                            np.save(str(t_dir / "T_ms_to_stl.npy"), T_new)
                            np.save(str(t_dir / "T_total.npy"), np.linalg.inv(T_new))
                            audit_new = audit_all_cameras_iou(
                                stl_pts=stl_pts,
                                cameras_json_path=t_cams,
                                T_ms_to_stl=T_new,
                                min_camera_iou=float(config.get("registration", {}).get("min_camera_iou", 0.76)),
                                render_scale=0.15,
                                logger=logger,
                            )
                            (t_dir / "camera_iou.json").write_text(
                                json.dumps(audit_new, indent=2, ensure_ascii=False), encoding="utf-8"
                            )
                            t_reg["silhouette_audit"] = audit_new
                            if T1_turned is not None:
                                state.mark_stage_done(f"stage3_register_{p0['pose_id']}", p0["reg_metrics"])
                    except Exception as exc_ori:
                        logger.warning("Thin-2sided pattern orientation check skipped: %s", exc_ori)
            else:
                reg_m = register_rigid_pose(pspec, stl_path, p_tp, p_cams, p_work, config, logger)
                if artifact_type == "rigid-multiface" and len(poses_spec) == 2 and idx == 1 and pose_results and reg_m["mode"] != "outline":
                    p1_T = np.load(str(pose_results[0]["T_ms_to_stl_path"]))
                    p1_cams = extract_camera_centers_ms(pose_results[0]["cameras_json"])
                    if len(p1_cams) > 0:
                        p1_dir = ((p1_T[:3, :3] @ p1_cams.T).T + p1_T[:3, 3]).mean(axis=0) - stl_pts.mean(axis=0)
                        _, flip_info = ensure_opposite_hemisphere_registration(
                            T_ms_to_stl=np.load(str(t_ms_to_stl_path)),
                            pose1_cam_dir=p1_dir,
                            tie_points_ply=p_tp,
                            stl_path=stl_path,
                            stl_pts=stl_pts,
                            cameras_json_path=p_cams,
                            work_dir=p_work,
                            config=config,
                            logger=logger,
                        )
                        if flip_info is not None:
                            reg_m["opposite_hemisphere_fix"] = flip_info
                            reg_m["fitness"] = flip_info["fitness"]
                            reg_m["inlier_rmse_mm"] = flip_info["inlier_rmse_mm"]
                            reg_m["median_error_mm"] = flip_info["median_error_mm"]
                            reg_m["silhouette_audit"] = flip_info["silhouette_audit"]

            state.mark_stage_done(s3_name, reg_m)
        stage_timings[s3_name] = round(time.perf_counter() - t0, 2)

        # Erode masks for this pose
        eroded_dir = None
        if pspec.get("masks_dir") and erode_px > 0:
            eroded_dir = p_work / "masks_eroded"
            if not eroded_dir.exists() or not any(eroded_dir.glob("*")):
                erode_masks_directory(pspec["masks_dir"], eroded_dir, erode_px=erode_px, logger=logger)

        pose_results.append(
            {
                "pose_id": pid,
                "work_dir": p_work,
                "project_psx": p_psx,
                "cameras_json": p_cams,
                "T_ms_to_stl_path": t_ms_to_stl_path,
                "camera_iou_json": p_work / "camera_iou.json",
                "eroded_masks_dir": eroded_dir,
                "warped_uv_obj": warped_uv_obj,
                "align_metrics": align_m,
                "reg_metrics": reg_m,
            }
        )

        if pspec.get("joint") and joint_fallback:
            ok_j, why_j = joint_alignment_quality(
                pspec,
                p_cams,
                reg_m,
                min_median_iou=float(mf_cfg.get("rigid_joint_min_iou", 0.65)),
            )
            joint_info = {"accepted": ok_j, "detail": why_j, "photos": len(pspec.get("members", {}))}
            if ok_j:
                logger.info("Joint rigid alignment ACCEPTED | %s", why_j)
            else:
                logger.warning("Joint rigid alignment rejected (%s) -> falling back to per-pose alignment.", why_j)
                pose_results.clear()
                poses_spec = joint_fallback
                run_list.extend(joint_fallback)
            joint_fallback = []

    # P0/P1a/P3a (PLAN_RIGID_MULTIFACE.md): sub-pixel silhouette pose refine, exposure harmonisation,
    # multi-pose consistency report. Each behind a multiface.rigid_* flag; never raises.
    rigid_mp_info: dict[str, Any] = {}
    if artifact_type == "rigid-multiface" and engine == "metashape":
        from core.rigid_multipose import run_rigid_multipose_steps

        rigid_mp_info = run_rigid_multipose_steps(pose_results, stl_path, work_dir, config, logger=logger)

    # -------------------------------------------------------------------------
    # STAGE 4: Texture Projection & Multi-Pose Blending
    # -------------------------------------------------------------------------
    final_obj_filename = out_name if out_name else f"{stl_path.stem}_textured.obj"
    if not final_obj_filename.lower().endswith(".obj"):
        final_obj_filename += ".obj"
    final_obj_path = out_dir / final_obj_filename
    final_glb_path = out_dir / f"{Path(final_obj_filename).stem}.glb"

    stage4 = "stage4_multiface_texture"
    t0 = time.perf_counter()
    state.mark_stage_started(stage4)
    tex_metrics: dict[str, Any] = {"artifact_type": artifact_type}
    if rigid_mp_info:
        tex_metrics["rigid_multipose"] = rigid_mp_info

    def _metashape_web_glb() -> dict[str, Any] | None:
        """GLB baked by Metashape from the finished master OBJ."""
        glb_m_out = work_dir / "web_glb_metrics.json"
        _run_metashape_script(
            metashape_exe=metashape_exe,
            script_path=MS_SCRIPTS_DIR / "ms_multiface_texture.py",
            script_args=[
                "--mode", "export-web-glb-from-obj",
                "--project", str(work_dir / "web_glb_export.psx"),
                "--stl", str(final_obj_path),
                "--out-glb", str(final_glb_path),
                "--metrics-out", str(glb_m_out),
                "--web-glb-faces", str(ms_cfg.get("web_glb_target_faces", 200000)),
                "--web-glb-tex-size", str(ms_cfg.get("web_glb_texture_size", 4096)),
            ]
            + (["--no-web-glb-ao"] if not bool(ms_cfg.get("web_glb_bake_ao", True)) else []),
            timeout_seconds=ms_timeout,
            logger=logger,
        )
        return json.loads(glb_m_out.read_text(encoding="utf-8")).get("web_glb_info")

    if artifact_type == "rigid-multiface" and engine == "metashape":
        weave_gaps = bool(mf_cfg.get("rigid_weave_gaps", False))
        focus_masks, even_photos = bool(mf_cfg.get("rigid_focus_masks", False)), bool(mf_cfg.get("rigid_even_photos", False))
        photo_prep: dict[str, Any] | None = None
        if weave_gaps or focus_masks or even_photos:
            from core.photo_focus import prepare_texture_photos

            photo_prep = prepare_texture_photos(
                pose_results, stl_path, focus=focus_masks, even=even_photos, weave_gaps=weave_gaps, logger=logger
            )
        manifest_poses = []
        for pr in pose_results:
            T_mat = np.load(str(pr["T_ms_to_stl_path"]))
            s_val, R_val, t_val = decompose_similarity(T_mat)
            audit_info = pr["reg_metrics"].get("silhouette_audit", {})
            bad_cams = cap_bulk_camera_disable(
                audit_info.get("bad_cameras", []), audit_info.get("audited_cameras"), pr["pose_id"], logger
            )
            manifest_poses.append(
                {
                    "pose_id": pr["pose_id"],
                    "project_psx": str(pr["project_psx"]),
                    "transform": {"scale": float(s_val), "R": R_val.tolist(), "t": t_val.tolist()},
                    "bad_cameras": bad_cams,
                    "eroded_masks_dir": str(pr.get("texture_masks_dir") or pr["eroded_masks_dir"] or "") or None,
                    "photo_map": pr.get("photo_map") or {},
                }
            )
        from core.rigid_primary_fill import resolve_primary_pose

        primary_pose = resolve_primary_pose(
            mf_cfg.get("rigid_primary_pose", ""),
            pose_results,
            {str(ps.get("pose_id")): str(ps.get("photos_dir", "")) for ps in poses_spec},
        )
        blender_glb = bool(mf_cfg.get("rigid_glb_blender", False))
        late_glb = bool(primary_pose) or weave_gaps or blender_glb  # GLB from the finished texture, not inside the Metashape run
        fill_obj_path = work_dir / "primary_fill" / f"{final_obj_path.stem}_fill.obj"
        manifest_path = work_dir / "poses_manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "stl_bbox_min": orig_metrics["orig_bbox_min"],
                    "stl_bbox_max": orig_metrics["orig_bbox_max"],
                    "poses": manifest_poses,
                    "primary_fill": {"primary": primary_pose, "fill_obj": str(fill_obj_path)} if primary_pose else None,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        m_out = work_dir / "ms_multiface_metrics.json"
        args = [
            "--mode", "rigid-multiface",
            "--project", str(work_dir / "project_multiface.psx"),
            "--stl", str(stl_path),
            "--poses-manifest", str(manifest_path),
            "--out-obj", str(final_obj_path),
            "--metrics-out", str(m_out),
            "--texture-size", str(tex_size),
            "--page-count", str(page_count),
            "--mapping-mode", str(ms_cfg.get("uv_mapping_mode", "GenericMapping")),
            "--blending-mode", str(ms_cfg.get("blending_mode", "MosaicBlending")),
            "--texture-format", str(ms_cfg.get("texture_format", "PNG")),
        ]
        average_obj = work_dir / "average_fill" / f"{final_obj_path.stem}_avg.obj"
        use_average = bool(mf_cfg.get("rigid_unseen_average", False)) and not primary_pose and not weave_gaps
        if use_average:
            average_obj.parent.mkdir(exist_ok=True)
            args.extend(["--average-obj", str(average_obj)])
        if not bool(ms_cfg.get("fill_holes", False)):
            args.append("--no-fill-holes")
        if not bool(ms_cfg.get("ghosting_filter", True)):
            args.append("--no-ghosting-filter")
        if bool(ms_cfg.get("export_glb", True)) and not late_glb:
            args.extend(
                [
                    "--out-glb", str(final_glb_path),
                    "--web-glb-faces", str(ms_cfg.get("web_glb_target_faces", 200000)),
                    "--web-glb-tex-size", str(ms_cfg.get("web_glb_texture_size", 4096)),
                ]
            )
            if not bool(ms_cfg.get("web_glb_bake_ao", True)):
                args.append("--no-web-glb-ao")

        _run_metashape_script(
            metashape_exe=metashape_exe,
            script_path=MS_SCRIPTS_DIR / "ms_multiface_texture.py",
            script_args=args,
            timeout_seconds=ms_timeout,
            logger=logger,
        )
        tex_metrics = json.loads(m_out.read_text(encoding="utf-8"))
        if primary_pose:
            from core.rigid_primary_fill import run_primary_fill_stage

            tex_metrics["primary_fill"] = run_primary_fill_stage(
                stl_path, manifest_poses, pose_results, primary_pose, final_obj_path, fill_obj_path, work_dir, config, logger
            )
        if (not bool(ms_cfg.get("fill_holes", False))) and bool(ms_cfg.get("fill_unseen_dominant_color", True)):
            tex_metrics["dominant_fill_stats"] = fill_unseen_texture_pages(
                [Path(p) for p in tex_metrics.get("texture_files", [])], logger=logger
            )
        if not primary_pose and not weave_gaps and bool(mf_cfg.get("rigid_unseen_fix", True)):
            from core.rigid_unseen_fix import fill_unpainted

            tex_metrics["unpainted_fill"] = fill_unpainted(
                final_obj_path, stl_path,
                [{**pr, "exclude": mp["bad_cameras"]} for pr, mp in zip(pose_results, manifest_poses)], mf_cfg, logger,
                average_obj=average_obj if use_average else None,
            )
            late_glb |= tex_metrics["unpainted_fill"]["changed"]  # the GLB baked with the texture has the holes
        if mf_cfg.get("rigid_detail_photos"):
            from core.rigid_detail_photo import paint_detail

            tex_metrics["detail_photos"] = paint_detail(final_obj_path, pose_results, list(mf_cfg["rigid_detail_photos"]),
                                                        sigma_px=float(mf_cfg.get("rigid_detail_sigma_px", 5.0)), logger=logger)
            late_glb |= tex_metrics["detail_photos"]["changed"]
        if photo_prep:
            tex_metrics["photo_prep"] = photo_prep
        if weave_gaps:
            from core.texture_retouch import darken_gaps_obj

            tex_metrics["weave_gaps"] = darken_gaps_obj(final_obj_path, log=logger.info, fresh=True)
        if late_glb and bool(ms_cfg.get("export_glb", True)):
            if blender_glb:
                rough, spec = ms_cfg.get("web_glb_roughness"), ms_cfg.get("web_glb_specular")
                tex_metrics["web_glb_info"] = export_web_pbr_glb_universal(
                    master_obj_path=final_obj_path,
                    out_glb_path=final_glb_path,
                    config=config,
                    target_faces=int(ms_cfg.get("web_glb_target_faces", 200000)),
                    tex_size=int(ms_cfg.get("web_glb_texture_size", 4096)),
                    bake_ao=bool(ms_cfg.get("web_glb_bake_ao", True)),
                    roughness=0.90 if rough is None else float(rough),
                    specular_ior=0.12 if spec is None else float(spec),
                    bake_normal=bool(ms_cfg.get("web_glb_bake_normal", True)),
                    normal_size=int(ms_cfg.get("web_glb_normal_size", 0) or 0),
                    logger=logger,
                )
            else:
                tex_metrics["web_glb_info"] = _metashape_web_glb()
            tex_metrics["out_glb_path"] = str(final_glb_path) if final_glb_path.exists() else None
        if final_glb_path.exists():
            from core.obj_view_export import apply_glb_material

            tex_metrics["web_glb_material"] = apply_glb_material(final_glb_path, config)

    else:
        # Shared-UV projection per pose + multi-pose UV blending
        # (thin-2sided, soft-deformable, and rigid-multiface under RealityScan)
        per_pose_tex_pages: list[list[Path]] = []
        thin_warp_reports: list[dict[str, Any]] = []
        _master_cache: dict[str, Any] = {}

        thin_sync_report: dict[str, Any] = {}
        thin_sharp_reports: list[dict[str, Any]] = []
        _thin_proj: dict[str, Path] = {}
        _thin_sharp_json: dict[str, Path] = {}

        def _prepare_thin_projection_meshes() -> None:
            """thin-2sided: per-pose projection meshes (master UV mesh bent in-plane onto each face's photos).

            1. Silhouette warp: outline of the mesh follows the photo outline of that face.
            2. Two-sided pattern sync: interior of both faces moved half way so front and back
               embroidery coincide in STL space.
            3. Sharp camera list per face for the crisp texture pass (Metashape).
            Final geometry and UVs stay the master's; only photo projection uses these meshes.
            """
            if _thin_proj:
                return
            for pr in pose_results:
                _thin_proj[pr["pose_id"]] = master_uv_obj
            use_warp = bool(mf_cfg.get("thin_silhouette_warp", True))
            use_sync = bool(mf_cfg.get("thin_pattern_sync", True)) and len(pose_results) == 2
            use_sharp = bool(mf_cfg.get("thin_sharp_texture", True)) and engine != "realityscan"
            if not (use_warp or use_sync or use_sharp):
                return
            sync_p = work_dir / "thin_pattern_sync.json"
            outs = {pr["pose_id"]: pr["work_dir"] / "thin_warped_with_uv.obj" for pr in pose_results}
            infos = {pr["pose_id"]: pr["work_dir"] / "thin_warp.json" for pr in pose_results}
            sharps = {pr["pose_id"]: pr["work_dir"] / "tex_sharp_cameras.json" for pr in pose_results}
            if (
                resume
                and all(infos[k].is_file() for k in infos)
                and (not use_sync or sync_p.is_file())
            ):
                for pr in pose_results:
                    thin_warp_reports.append({"pose_id": pr["pose_id"], **json.loads(infos[pr["pose_id"]].read_text(encoding="utf-8"))})
                    if outs[pr["pose_id"]].is_file():
                        _thin_proj[pr["pose_id"]] = outs[pr["pose_id"]]
                    if use_sharp and sharps[pr["pose_id"]].is_file():
                        _thin_sharp_json[pr["pose_id"]] = sharps[pr["pose_id"]]
                if sync_p.is_file():
                    thin_sync_report.update(json.loads(sync_p.read_text(encoding="utf-8")))
                logger.info("[RESUME] Reusing thin-2sided projection meshes.")
                return
            try:
                from core.nonrigid_warp import read_obj_vertices_and_lines, write_obj_with_new_vertices
                from core.thin_pattern_sync import (
                    score_texture_cameras,
                    select_sharp_texture_cameras,
                    sync_two_sided_patterns,
                )
                from core.thin_sheet_warp import warp_and_verify

                v, vi, lines = read_obj_vertices_and_lines(master_uv_obj)
                axis = thin_axis if thin_axis is not None else detect_thin_normal_axis(stl_pts)
                verts_by_pose: dict[str, np.ndarray] = {}
                changed: dict[str, bool] = {}
                for pr in pose_results:
                    pid = pr["pose_id"]
                    verts_by_pose[pid] = v
                    changed[pid] = False
                    if not use_warp:
                        continue
                    try:
                        warped, w_info = warp_and_verify(
                            v,
                            pr["cameras_json"],
                            np.load(str(pr["T_ms_to_stl_path"])),
                            axis,
                            max_disp_ratio=float(mf_cfg.get("thin_warp_max_disp_ratio", 0.05)),
                            logger=logger,
                        )
                    except Exception as exc_w:
                        logger.warning("Thin-sheet silhouette warp failed on %s (%s); using rigid mesh.", pid, exc_w)
                        warped, w_info = None, {"applied": False, "reason": f"error: {exc_w}"}
                    infos[pid].write_text(json.dumps(w_info, indent=2), encoding="utf-8")
                    thin_warp_reports.append({"pose_id": pid, **w_info})
                    if warped is not None:
                        verts_by_pose[pid] = warped
                        changed[pid] = True

                best_cam: dict[str, str | None] = {pr["pose_id"]: None for pr in pose_results}
                if use_sharp or use_sync:
                    for pr in pose_results:
                        pid = pr["pose_id"]
                        try:
                            sc = score_texture_cameras(
                                verts_by_pose[pid], pr["cameras_json"], np.load(str(pr["T_ms_to_stl_path"])), axis
                            )
                            scores = sc["scores"]
                            if scores:
                                best_cam[pid] = scores[0]["label"]
                            keep = select_sharp_texture_cameras(
                                scores, keep_ratio=float(mf_cfg.get("thin_sharp_keep_ratio", 0.65))
                            ) if use_sharp else []
                            rep = {"pose_id": pid, "kept": keep, "scores": scores[:16]}
                            thin_sharp_reports.append(rep)
                            if keep and pr["camera_iou_json"].exists():
                                iou_bad = set(json.loads(pr["camera_iou_json"].read_text(encoding="utf-8")).get("bad_cameras", []))
                                keep = [k for k in keep if k not in iou_bad]
                                rep["kept"] = keep
                            close = []
                            if len(keep) >= 6 and bool(mf_cfg.get("thin_closeups", False)):
                                from core.thin_pattern_sync import closeup_texture_cameras

                                close = closeup_texture_cameras(
                                    verts_by_pose[pid], pr["cameras_json"], np.load(str(pr["T_ms_to_stl_path"])), axis, keep
                                )
                                rep["closeups"] = close
                                keep = keep + [c["label"] for c in close]
                            if len(keep) >= 6:
                                cams_all = json.loads(Path(pr["cameras_json"]).read_text(encoding="utf-8"))
                                bad = sorted(c["label"] for c in cams_all.get("cameras", []) if c["label"] not in set(keep))
                                sharps[pid].write_text(
                                    json.dumps({"bad_cameras": bad, "allow_bulk_disable": True, "kept": keep,
                                                "closeups": [c["label"] for c in close]}, indent=2),
                                    encoding="utf-8",
                                )
                                _thin_sharp_json[pid] = sharps[pid]
                                logger.info(
                                    "Sharp texture cameras (%s): %d near-nadir frames kept (%s)",
                                    pid, len(keep), ", ".join(keep),
                                )
                                if close:
                                    logger.info("Close-ups added (%s): %s", pid, close)
                        except Exception as exc_s:
                            logger.warning("Sharp camera scoring failed on %s: %s", pid, exc_s)

                relief_ok = False
                if bool(mf_cfg.get("thin_relief_sync", False)) and all(best_cam.values()):
                    from core.thin_relief_sync import relief_sync
                    from core.uv_blender import parse_obj_uv_geometry

                    try:
                        moved, r_info = relief_sync(
                            v, parse_obj_uv_geometry(master_uv_obj)[2], [
                                {"verts": verts_by_pose[pr["pose_id"]], "cameras_json": pr["cameras_json"],
                                 "T": np.load(str(pr["T_ms_to_stl_path"])), "camera": best_cam[pr["pose_id"]]}
                                for pr in pose_results
                            ], axis, logger=logger,
                        )
                        thin_sync_report["relief"] = r_info
                        if moved is not None:
                            relief_ok = True
                            for pr, nv in zip(pose_results, moved):
                                verts_by_pose[pr["pose_id"]] = nv
                                changed[pr["pose_id"]] = True
                            sync_p.write_text(json.dumps(thin_sync_report, indent=2), encoding="utf-8")
                    except Exception as exc_r:
                        logger.warning("Relief sync failed (%s); keeping the outline fit.", exc_r)
                if use_sync and not relief_ok:  # both faces on the scan relief already coincide
                    pa, pb = pose_results[0], pose_results[1]
                    try:
                        na, nb, s_info = sync_two_sided_patterns(
                            verts_by_pose[pa["pose_id"]],
                            verts_by_pose[pb["pose_id"]],
                            pa["cameras_json"],
                            pb["cameras_json"],
                            np.load(str(pa["T_ms_to_stl_path"])),
                            np.load(str(pb["T_ms_to_stl_path"])),
                            axis,
                            best_a=best_cam[pa["pose_id"]],
                            best_b=best_cam[pb["pose_id"]],
                            max_offset_mm=float(mf_cfg.get("thin_pattern_sync_max_mm", 4.0)),
                            base_verts=v,
                            logger=logger,
                        )
                    except Exception as exc_y:
                        logger.warning("Two-sided pattern sync failed (%s); faces kept independent.", exc_y)
                        na, nb, s_info = None, None, {"applied": False, "reason": f"error: {exc_y}"}
                    if na is not None and nb is not None:
                        verts_by_pose[pa["pose_id"]] = na
                        verts_by_pose[pb["pose_id"]] = nb
                        changed[pa["pose_id"]] = changed[pb["pose_id"]] = True
                    thin_sync_report.update(s_info)
                    sync_p.write_text(json.dumps(thin_sync_report, indent=2), encoding="utf-8")

                for pr in pose_results:
                    pid = pr["pose_id"]
                    if not infos[pid].is_file():
                        infos[pid].write_text(json.dumps({"applied": False, "reason": "disabled"}), encoding="utf-8")
                    if changed[pid]:
                        write_obj_with_new_vertices(outs[pid], verts_by_pose[pid], vi, lines)
                        _thin_proj[pid] = outs[pid]
                    elif outs[pid].is_file():
                        outs[pid].unlink()  # stale mesh from an earlier run must not be resumed
            except Exception as exc_p:
                logger.warning("thin-2sided projection mesh preparation failed (%s); using rigid mesh.", exc_p)

        def _thin_pose_projection_mesh(pr: dict[str, Any]) -> Path:
            _prepare_thin_projection_meshes()
            return _thin_proj.get(pr["pose_id"], master_uv_obj)

        for pr in pose_results:
            p_work = pr["work_dir"]
            pose_obj_out = p_work / f"tex_{pr['pose_id']}.obj"
            pose_m_out = p_work / "ms_pose_tex_metrics.json"
            if resume and pose_m_out.exists():
                try:
                    pm_cached = json.loads(pose_m_out.read_text(encoding="utf-8"))
                    tex_cached = [Path(x) for x in pm_cached.get("texture_files", [])]
                    if tex_cached and all(p.exists() for p in tex_cached):
                        logger.info("[RESUME] Reusing projected texture for %s (%s)", pr["pose_id"], tex_cached[0].name)
                        per_pose_tex_pages.append(tex_cached)
                        continue
                except Exception:
                    pass

            if engine == "realityscan":
                if artifact_type in {"thin-2sided", "rigid-multiface"}:
                    T_mat = np.load(str(pr["T_ms_to_stl_path"]))
                    uv_src = _thin_pose_projection_mesh(pr) if artifact_type == "thin-2sided" else master_uv_obj
                else:
                    T_mat = None
                    uv_src = pr["warped_uv_obj"]

                pm = rs_project_shared_uv(
                    rs_exe=engine_exe,
                    project_rsproj=pr["project_psx"],
                    uv_obj_path=uv_src,
                    out_obj=pose_obj_out,
                    metrics_out=pose_m_out,
                    config=config,
                    T_rs_to_stl=T_mat,
                    disable_cameras_json=pr["camera_iou_json"] if pr["camera_iou_json"].exists() else None,
                    eroded_masks_dir=pr["eroded_masks_dir"],
                    logger=logger,
                )
            else:
                args = [
                    "--mode", "project-shared-uv",
                    "--project", str(pr["project_psx"]),
                    "--out-obj", str(pose_obj_out),
                    "--metrics-out", str(pose_m_out),
                    "--texture-size", str(tex_size),
                    "--blending-mode", str(ms_cfg.get("blending_mode", "MosaicBlending")),
                    "--texture-format", "PNG",
                ]
                if artifact_type == "thin-2sided":
                    T_mat = np.load(str(pr["T_ms_to_stl_path"]))
                    s_val, R_val, t_val = decompose_similarity(T_mat)
                    t_json = p_work / "ms_transform.json"
                    t_json.write_text(
                        json.dumps(
                            {
                                "scale": float(s_val),
                                "R": R_val.tolist(),
                                "t": t_val.tolist(),
                                "stl_bbox_min": orig_metrics["orig_bbox_min"],
                                "stl_bbox_max": orig_metrics["orig_bbox_max"],
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    args.extend(["--stl", str(_thin_pose_projection_mesh(pr)), "--transform-json", str(t_json)])
                    if pr["camera_iou_json"].exists():
                        args.extend(["--disable-cameras-json", str(pr["camera_iou_json"])])
                else:
                    # soft-deformable: warped_with_uv.obj is already in pose k's Metashape space!
                    args.extend(["--stl", str(pr["warped_uv_obj"])])
                    if pr["camera_iou_json"].exists():
                        args.extend(["--disable-cameras-json", str(pr["camera_iou_json"])])

                if pr["eroded_masks_dir"]:
                    args.extend(["--eroded-masks-dir", str(pr["eroded_masks_dir"])])

                _run_metashape_script(
                    metashape_exe=metashape_exe,
                    script_path=MS_SCRIPTS_DIR / "ms_multiface_texture.py",
                    script_args=args,
                    timeout_seconds=ms_timeout,
                    logger=logger,
                )
                pm = json.loads(pose_m_out.read_text(encoding="utf-8"))
            per_pose_tex_pages.append([Path(x) for x in pm.get("texture_files", [])])

        # thin-2sided (Metashape): crisp pass from the sharp near-nadir frames only.
        # Composited over the full pass on the face texels in the blend; rim/holes keep the full pass.
        per_pose_sharp_pages: dict[str, list[Path]] = {}
        if artifact_type == "thin-2sided" and engine != "realityscan":
            _prepare_thin_projection_meshes()
        if artifact_type == "thin-2sided" and engine != "realityscan" and _thin_sharp_json:
            for pr in pose_results:
                pid = pr["pose_id"]
                if pid not in _thin_sharp_json:
                    continue
                s_obj = pr["work_dir"] / f"tex_{pid}_sharp.obj"
                s_m = pr["work_dir"] / "ms_pose_tex_sharp_metrics.json"
                try:
                    if resume and s_m.exists():
                        sm = json.loads(s_m.read_text(encoding="utf-8"))
                        s_pages = [Path(x) for x in sm.get("texture_files", [])]
                        if s_pages and all(p.exists() for p in s_pages):
                            logger.info("[RESUME] Reusing sharp texture for %s", pid)
                            per_pose_sharp_pages[pid] = s_pages
                            continue
                    s_args = [
                        "--mode", "project-shared-uv",
                        "--project", str(pr["project_psx"]),
                        "--out-obj", str(s_obj),
                        "--metrics-out", str(s_m),
                        "--texture-size", str(tex_size),
                        "--blending-mode", str(ms_cfg.get("blending_mode", "MosaicBlending")),
                        "--texture-format", "PNG",
                        "--stl", str(_thin_pose_projection_mesh(pr)),
                        "--transform-json", str(pr["work_dir"] / "ms_transform.json"),
                        "--disable-cameras-json", str(_thin_sharp_json[pid]),
                    ]
                    if pr["eroded_masks_dir"]:
                        s_args.extend(["--eroded-masks-dir", str(pr["eroded_masks_dir"])])
                    if bool(mf_cfg.get("thin_even_shading", False)):
                        from core.photo_shading import even_photo_shading

                        even = even_photo_shading(
                            stl_pts, pr["cameras_json"], np.load(str(pr["T_ms_to_stl_path"])),
                            thin_axis if thin_axis is not None else detect_thin_normal_axis(stl_pts),
                            json.loads(_thin_sharp_json[pid].read_text(encoding="utf-8"))["kept"],
                            pr["work_dir"] / "even_photos", logger=logger,
                            partial=set(json.loads(_thin_sharp_json[pid].read_text(encoding="utf-8")).get("closeups", [])),
                        )
                        even_json = pr["work_dir"] / "even_photos.json"
                        even_json.write_text(json.dumps(even["photo_paths"], indent=2), encoding="utf-8")
                        s_args.extend(["--photo-paths-json", str(even_json)])
                    logger.info("Sharp texture pass (%s)...", pid)
                    _run_metashape_script(
                        metashape_exe=metashape_exe,
                        script_path=MS_SCRIPTS_DIR / "ms_multiface_texture.py",
                        script_args=s_args,
                        timeout_seconds=ms_timeout,
                        logger=logger,
                    )
                    sm = json.loads(s_m.read_text(encoding="utf-8"))
                    per_pose_sharp_pages[pid] = [Path(x) for x in sm.get("texture_files", [])]
                except Exception as exc_sp:
                    logger.warning("Sharp texture pass failed on %s (%s); using the full pass only.", pid, exc_sp)

        # Identical-2-sided thin mode (1 photo pose -> mirror through local mid-plane for crisp identical back!)
        if artifact_type == "thin-2sided" and len(per_pose_tex_pages) == 1:
            pr0 = pose_results[0]
            p_work = pr0["work_dir"]
            mirrored_obj = work_dir / "master_mirrored_z.obj"
            build_local_midplane_mirrored_obj(master_uv_obj, mirrored_obj, thin_axis=thin_axis, logger=logger)
            back_obj_out = p_work / "tex_pose_back_mirrored.obj"
            back_m_out = p_work / "ms_pose_back_tex_metrics.json"
            if engine == "realityscan":
                T_mat0 = np.load(str(pr0["T_ms_to_stl_path"]))
                pm_back = rs_project_shared_uv(
                    rs_exe=engine_exe,
                    project_rsproj=pr0["project_psx"],
                    uv_obj_path=mirrored_obj,
                    out_obj=back_obj_out,
                    metrics_out=back_m_out,
                    config=config,
                    T_rs_to_stl=T_mat0,
                    disable_cameras_json=pr0["camera_iou_json"] if pr0["camera_iou_json"].exists() else None,
                    eroded_masks_dir=pr0["eroded_masks_dir"],
                    logger=logger,
                )
            else:
                back_args = [
                    "--mode", "project-shared-uv",
                    "--project", str(pr0["project_psx"]),
                    "--stl", str(mirrored_obj),
                    "--transform-json", str(p_work / "ms_transform.json"),
                    "--out-obj", str(back_obj_out),
                    "--metrics-out", str(back_m_out),
                    "--texture-size", str(tex_size),
                    "--blending-mode", str(ms_cfg.get("blending_mode", "MosaicBlending")),
                    "--texture-format", "PNG",
                ]
                if pr0["camera_iou_json"].exists():
                    back_args.extend(["--disable-cameras-json", str(pr0["camera_iou_json"])])
                if pr0["eroded_masks_dir"]:
                    back_args.extend(["--eroded-masks-dir", str(pr0["eroded_masks_dir"])])
                _run_metashape_script(
                    metashape_exe=metashape_exe,
                    script_path=MS_SCRIPTS_DIR / "ms_multiface_texture.py",
                    script_args=back_args,
                    timeout_seconds=ms_timeout,
                    logger=logger,
                )
                pm_back = json.loads(back_m_out.read_text(encoding="utf-8"))
            per_pose_tex_pages.append([Path(x) for x in pm_back.get("texture_files", [])])

        # Blend each UV page across all poses
        num_pages = min(len(pgs) for pgs in per_pose_tex_pages)
        blended_pages: list[Path] = []
        blend_reports: list[dict[str, Any]] = []

        for page_i in range(num_pages):
            out_page = work_dir / f"blended_page_{page_i}.png"
            if artifact_type == "thin-2sided":
                _sp: list[Path | None] = [None, None]
                for k_sp, pr in enumerate(pose_results[:2]):
                    pages_sp = per_pose_sharp_pages.get(pr["pose_id"], [])
                    _sp[k_sp] = pages_sp[page_i] if len(pages_sp) > page_i else None
                b_info = blend_thin_2sided_uv_textures(
                    master_uv_obj_path=master_uv_obj,
                    front_tex_path=per_pose_tex_pages[0][page_i],
                    back_tex_path=per_pose_tex_pages[1][page_i],
                    front_sharp_tex_path=_sp[0],
                    back_sharp_tex_path=_sp[1],
                    out_tex_path=out_page,
                    thin_axis=thin_axis,
                    edge_band=float(mf_cfg.get("thin_edge_band", 0.20)),
                    material_index=page_i if num_pages > 1 else None,
                    logger=logger,
                )
            elif artifact_type == "rigid-multiface":
                vis_list = []
                def_list = []
                for pr in pose_results:
                    vw, dz = compute_pose_visibility_weights_for_rigid(
                        master_uv_obj_path=master_uv_obj,
                        cameras_json_path=pr["cameras_json"],
                        T_rs_to_stl=np.load(str(pr["T_ms_to_stl_path"])),
                    )
                    vis_list.append(vw)
                    def_list.append(dz)
                b_info = blend_soft_multipose_uv_textures(
                    master_uv_obj_path=master_uv_obj,
                    pose_tex_paths=[pgs[page_i] for pgs in per_pose_tex_pages],
                    pose_vis_weights=vis_list,
                    pose_deform_mm=def_list,
                    out_tex_path=out_page,
                    deform_penalty=0.0,
                    pyramid_levels=int(mf_cfg.get("soft_pyramid_levels", 5)),
                    material_index=page_i if num_pages > 1 else None,
                    logger=logger,
                )
            else:
                vis_list = [np.load(pr["reg_metrics"]["nonrigid_warp"]["vis_weight_path"]) for pr in pose_results]
                def_list = [np.load(pr["reg_metrics"]["nonrigid_warp"]["deform_mag_path"]) for pr in pose_results]
                imr_list = [
                    np.load(pr["reg_metrics"]["nonrigid_warp"]["in_mask_path"])
                    if pr["reg_metrics"]["nonrigid_warp"].get("in_mask_path")
                    and Path(pr["reg_metrics"]["nonrigid_warp"]["in_mask_path"]).is_file()
                    else None
                    for pr in pose_results
                ]
                b_info = blend_soft_multipose_uv_textures(
                    master_uv_obj_path=master_uv_obj,
                    pose_tex_paths=[pgs[page_i] for pgs in per_pose_tex_pages],
                    pose_vis_weights=vis_list,
                    pose_deform_mm=def_list,
                    out_tex_path=out_page,
                    deform_penalty=float(mf_cfg.get("soft_deform_penalty", 0.25)),
                    pyramid_levels=int(mf_cfg.get("soft_pyramid_levels", 5)),
                    material_index=page_i if num_pages > 1 else None,
                    pose_in_mask_ratios=imr_list,
                    logger=logger,
                    fill_holes_3d=bool(mf_cfg.get("soft_fill_holes_3d", True)),
                    tall_top_lock=(
                        float(mf_cfg.get("soft_tall_top_lock", 0.40))
                        if mf_cfg.get("soft_tall_top_lock", 0.40) is not None
                        else None
                    ),
                )
            if artifact_type == "thin-2sided" and num_pages == 1 and bool(mf_cfg.get("thin_edge_clean", False)):
                from core.thin_edge_clean import clean_edge_of_poses

                try:
                    b_info["edge_clean"] = clean_edge_of_poses(
                        out_page, master_uv_obj, thin_axis if thin_axis is not None else detect_thin_normal_axis(stl_pts),
                        [json.loads(Path(pr["cameras_json"]).read_text(encoding="utf-8")) for pr in pose_results],
                        band_mm=float(mf_cfg.get("thin_edge_clean_mm", 2.0)), logger=logger,
                    )
                except Exception as exc_e:
                    logger.warning("Thin edge clean skipped (%s)", exc_e)
            blended_pages.append(out_page)
            blend_reports.append(b_info)

        fill_unseen_texture_pages(blended_pages, logger=logger)
        mtl_path, final_tex_paths = _write_final_master_obj_and_mtl(
            master_uv_obj=master_uv_obj,
            blended_tex_paths=blended_pages,
            out_obj_path=final_obj_path,
        )

        openwork_info = None
        if artifact_type == "soft-deformable" and bool(mf_cfg.get("soft_flip_bend", False)) and len(final_tex_paths) == 1:
            from core.openwork_clean import clean_openwork_texture

            try:
                openwork_info = clean_openwork_texture(final_obj_path, final_tex_paths[0], logger=logger)
            except Exception as exc:
                logger.warning("Openwork clean-up skipped: %s", exc)

        web_glb_info = None
        if bool(ms_cfg.get("export_glb", True)):
            from core.system_info import find_blender_info
            _blender_exe, _ = find_blender_info(config)
            # For single-page Shared-UV Master OBJs, Blender Collapse Decimation preserves the
            # exact Master UV and reuses the 8K Master Diffuse directly (0% re-bake blur loss!),
            # while still baking 8K Tangent Normal + 4K AO maps!
            if engine == "realityscan" or (len(final_tex_paths) == 1 and _blender_exe is not None):
                web_glb_info = export_web_pbr_glb_universal(
                    master_obj_path=final_obj_path,
                    out_glb_path=final_glb_path,
                    config=config,
                    target_faces=int(ms_cfg.get("web_glb_target_faces", 200000)),
                    tex_size=int(ms_cfg.get("web_glb_texture_size", 4096)),
                    bake_ao=bool(ms_cfg.get("web_glb_bake_ao", True)),
                    logger=logger,
                )
            else:
                web_glb_info = _metashape_web_glb()

        tex_metrics = {
            "artifact_type": artifact_type,
            "out_obj_path": str(final_obj_path),
            "out_glb_path": str(final_glb_path) if final_glb_path.exists() else None,
            "mtl_path": str(mtl_path),
            "texture_files": [str(p) for p in final_tex_paths],
            "openwork_clean": openwork_info,
            "uv_blend_reports": blend_reports,
            "thin_silhouette_warp": thin_warp_reports,
            "thin_pattern_sync": thin_sync_report,
            "rigid_joint_alignment": joint_info,
            "thin_sharp_texture": thin_sharp_reports,
            "web_glb_info": web_glb_info,
        }

    view_obj_info = None
    if final_glb_path.exists():
        try:
            view_obj_info = finalize_view_outputs(final_glb_path, config, artifact_type, logger=logger)
            tex_metrics["view_obj_info"] = view_obj_info
        except Exception as exc:
            logger.warning("Failed to export 360-deg viewer OBJ from GLB: %s", exc)

    polish_info = None
    if bool(mf_cfg.get("export_blender_polish_workspace", False)) and final_obj_path.is_file():
        try:
            from core.blender_polish import build_polish_workspace

            polish_info = build_polish_workspace(
                output_dir=out_dir,
                config=config,
                target_faces=int(ms_cfg.get("web_glb_target_faces", 250000)),
                logger=logger,
            )
            tex_metrics["blender_polish_workspace"] = polish_info
        except Exception as exc:
            logger.warning("Skipped Blender Polish Workspace (.blend) export: %s", exc)

    state.mark_stage_done(stage4, tex_metrics)
    stage_timings[stage4] = round(time.perf_counter() - t0, 2)

    # -------------------------------------------------------------------------
    # STAGE 5: Geometric < 0.01 mm Verification against Original Standard STL
    # -------------------------------------------------------------------------
    stage5 = "stage5_verify_geometry"
    t0 = time.perf_counter()
    state.mark_stage_started(stage5)
    verif_metrics = verify_direct_obj_against_stl(
        obj_path=final_obj_path,
        orig_metrics=orig_metrics,
        max_bbox_error_mm=float(restore_cfg.get("max_bbox_error_mm", 0.01)),
        max_centroid_error_mm=float(restore_cfg.get("max_centroid_error_mm", 0.01)),
        logger=logger,
    )
    state.mark_stage_done(stage5, verif_metrics)
    stage_timings[stage5] = round(time.perf_counter() - t0, 2)
    total_elapsed_sec = round(time.perf_counter() - t_pipeline_start, 2)

    report = {
        "completed_at": utc_now_iso(),
        "status": "SUCCESS",
        "photogrammetry_engine": engine,
        "artifact_type": artifact_type,
        "total_elapsed_sec": total_elapsed_sec,
        "stage_timings_sec": stage_timings,
        "inputs": {
            "stl_path": str(stl_path),
            "poses": [
                {
                    "pose_id": p["pose_id"],
                    "photos_dir": str(p["photos_dir"]),
                    "masks_dir": str(p["masks_dir"]) if p.get("masks_dir") else None,
                }
                for p in poses_spec
            ],
        },
        "outputs": {
            "final_obj": str(final_obj_path),
            "final_view_obj": view_obj_info["view_obj_path"] if view_obj_info else None,
            "final_glb": tex_metrics.get("out_glb_path"),
            "mtl_files": verif_metrics["mtl_files"],
            "texture_files": verif_metrics["texture_files"],
        },
        "stage1_stl_reference": orig_metrics,
        "poses_alignment_and_registration": [
            {"pose_id": pr["pose_id"], "align": pr["align_metrics"], "registration": pr["reg_metrics"]}
            for pr in pose_results
        ],
        "stage4_texture_projection": tex_metrics,
        "stage5_verification": verif_metrics,
    }
    if engine == "metashape":
        from core.agisoft_export import export_agisoft_project

        report["agisoft_project"] = export_agisoft_project(
            out_dir, config, report=report, metashape_exe=metashape_exe, logger=logger
        )
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    state.mark_pipeline_done(report_path)
    logger.info("MULTIFACE pipeline (%s) COMPLETED! Output: %s", artifact_type, final_obj_path)
    return report
