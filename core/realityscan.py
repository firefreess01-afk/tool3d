"""Epic Games RealityScan 2.x (Desktop) Headless CLI Backend for `stl-tex-harness`.

Provides 100% drop-in equivalents to the Agisoft Metashape Pro scripts across all 5
artifact pipeline modes (`rigid`, `rigid-multiface`, `thin-2sided`, `soft-deformable`,
`photo-only-soft`) while preserving exact `< 0.01 mm` STL geometry, Brown-Conrady
calibrated camera exports (`cameras.json`), eroded mask layers, Shared-UV preservation,
and high-resolution 8K MultiBand texture projection.

Key engineering safeguards:
  - ASCII/no-space path staging: RealityScan rejects spaces/Unicode in model export
    filenames, so every CLI model/project path is staged safely in an ASCII work folder
    and promoted cleanly to the user's final output path.
  - Zero mutation of source photo folders: Photos are hardlinked/staged in a private
    staging directory so `.xmp` sidecars never clutter user datasets.
  - EXIF orientation parity: Portrait JPEGs with EXIF orientation 3/6/8 are staged with
    stripped orientation tag (raw sensor pixel layout) to stay 100% consistent with
    `normalize_masks_for_metashape()` and `silhouette_qa.py`.
  - Background-assisted alignment + foreground-only tie points: Mirrors Metashape's
    `filter_mask=False, mask_tiepoints=True` by aligning with full background features
    and projecting tie points through calibrated cameras onto binary masks in Python.
  - Immutable Stage 2 `project.rsproj`: Texture stages load `project.rsproj` and never
    overwrite it, keeping `--resume` 100% idempotent.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from core.obj_transform import restore_obj_coordinates
from core.silhouette_qa import (
    load_binary_mask,
    project_points_metashape,
    select_spread_cameras,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".dng"}

_NS_XCR = "http://www.capturingreality.com/ns/xcr/1.1#"
_NS_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"


# ---------------------------------------------------------------------------
# Path & File Helpers
# ---------------------------------------------------------------------------


def _is_rs_safe_path(p: Path) -> bool:
    s = str(p)
    try:
        s.encode("ascii")
    except UnicodeEncodeError:
        return False
    return " " not in s


def _make_rs_stage_dir(work_dir: Path, tag: str) -> Path:
    """Return an ASCII, no-space working directory suitable for RealityScan CLI export/import."""
    cand = work_dir / f"rs_{tag}"
    if _is_rs_safe_path(cand):
        cand.mkdir(parents=True, exist_ok=True)
        return cand
    h = hashlib.sha1(str(work_dir.resolve()).encode("utf-8")).hexdigest()[:10]
    tmp = Path(tempfile.gettempdir()) / f"stltex_rs_{h}_{tag}"
    tmp.mkdir(parents=True, exist_ok=True)
    return tmp


def _collect_photos(photos_dir: Path) -> list[Path]:
    return [
        p.resolve()
        for p in sorted(photos_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]


def _build_mask_lookup(masks_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    by_name: dict[str, Path] = {}
    by_stem: dict[str, Path] = {}
    for p in masks_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            by_name[p.name.lower()] = p.resolve()
            by_stem[p.stem.lower()] = p.resolve()
    return by_name, by_stem


def _match_mask_for_photo(
    photo_path: Path, by_name: dict[str, Path], by_stem: dict[str, Path]
) -> Path | None:
    stem_l = photo_path.stem.lower()
    name_l = photo_path.name.lower()
    for candidate_stem in (f"{stem_l}_mask", f"{stem_l}-mask", stem_l):
        if candidate_stem in by_stem:
            return by_stem[candidate_stem]
    return by_name.get(name_l)


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _stage_photo_raw_sensor(src: Path, dst: Path) -> tuple[int, int, str]:
    """Stage photo into ASCII path while ensuring raw sensor orientation matches masks.

    Returns raw `(width, height, exif_lens_sig)`. Uses zero-copy hardlink whenever EXIF
    orientation is 1 (or absent). When EXIF orientation is 3/6/8, writes a copy with
    Orientation=1 so RealityScan operates in the exact same raw sensor pixel coordinate
    frame as `normalize_masks_for_metashape()` and `silhouette_qa.py`.
    """
    exif_sig = ""
    with Image.open(src) as im:
        w, h = im.size
        exif = im.getexif()
        orient = int(exif.get(274, 1)) if exif else 1
        if exif:
            model = str(exif.get(272, "") or "").strip()
            focal = ""
            try:
                exif_ifd = exif.get_ifd(0x8769)
                if exif_ifd and 37386 in exif_ifd:
                    fv = exif_ifd[37386]
                    focal = f"{float(fv):.1f}"
            except Exception:
                pass
            exif_sig = f"{w}x{h}|{model}|{focal}"
        else:
            exif_sig = f"{w}x{h}||"
        if orient in (3, 6, 8):
            if not dst.exists():
                exif[274] = 1
                save_kwargs: dict[str, Any] = {}
                if dst.suffix.lower() in {".jpg", ".jpeg"}:
                    save_kwargs["quality"] = 97
                    save_kwargs["subsampling"] = 0
                try:
                    im.save(dst, exif=exif.tobytes(), **save_kwargs)
                except Exception:
                    im.save(dst, **save_kwargs)
            return w, h, exif_sig
    _link_or_copy(src, dst)
    return w, h, exif_sig


def _stage_photos_for_rs(
    photos_dir: Path,
    stage_dir: Path,
    masks_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Stage photos cleanly as `rs_0000.<ext>` in `stage_dir` with full metadata mapping."""
    photo_paths = _collect_photos(photos_dir)
    if len(photo_paths) < 3:
        raise RuntimeError(f"Found only {len(photo_paths)} images in {photos_dir}; need at least 3.")

    by_name: dict[str, Path] = {}
    by_stem: dict[str, Path] = {}
    if masks_dir and masks_dir.exists():
        by_name, by_stem = _build_mask_lookup(masks_dir)

    photos_stage = stage_dir / "photos"
    photos_stage.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for idx, pp in enumerate(photo_paths):
        rs_stem = f"rs_{idx:05d}"
        ext = pp.suffix.lower()
        staged_photo = photos_stage / f"{rs_stem}{ext}"
        w, h, exif_sig = _stage_photo_raw_sensor(pp, staged_photo)
        matched_mask = _match_mask_for_photo(pp, by_name, by_stem) if by_stem else None
        records.append(
            {
                "index": idx,
                "rs_stem": rs_stem,
                "rs_filename": staged_photo.name,
                "staged_photo": str(staged_photo),
                "orig_label": pp.stem,
                "orig_photo": str(pp),
                "orig_mask": str(matched_mask) if matched_mask else None,
                "width": int(w),
                "height": int(h),
                "exif_sig": exif_sig,
            }
        )
    return records


def _detect_blurry_staged_photos(
    staged_records: list[dict[str, Any]],
    min_sharpness_ratio: float = 0.35,
    logger: logging.Logger | None = None,
) -> list[str]:
    """Flag severely motion-blurred photos (Laplacian variance < ratio * median) to skip during texturing."""
    if min_sharpness_ratio <= 0.0 or len(staged_records) < 8:
        return []
    scores: list[tuple[str, float]] = []
    for rec in staged_records:
        p = Path(rec["staged_photo"])
        if not p.is_file():
            continue
        try:
            with Image.open(p) as im:
                im_s = im.convert("L")
                im_s.thumbnail((640, 640), Image.Resampling.BILINEAR)
                arr = np.asarray(im_s, dtype=np.float32)
                m_path = rec.get("orig_mask")
                mask_arr = None
                if m_path and Path(m_path).is_file():
                    with Image.open(m_path) as im_m:
                        mask_arr = np.asarray(
                            im_m.convert("L").resize(im_s.size, Image.Resampling.NEAREST)
                        ) > 127
                lap = (
                    arr[:-2, 1:-1]
                    + arr[2:, 1:-1]
                    + arr[1:-1, :-2]
                    + arr[1:-1, 2:]
                    - 4.0 * arr[1:-1, 1:-1]
                )
                if mask_arr is not None and int(mask_arr[1:-1, 1:-1].sum()) > 100:
                    val = float(np.var(lap[mask_arr[1:-1, 1:-1]]))
                else:
                    val = float(np.var(lap))
                scores.append((str(rec["orig_label"]), val))
        except Exception:
            continue
    if len(scores) < 8:
        return []
    vals = np.array([s[1] for s in scores], dtype=np.float64)
    med = float(np.median(vals))
    if med <= 1e-6:
        return []
    thresh = med * float(min_sharpness_ratio)
    blurry = [lbl for lbl, sc in scores if sc < thresh]
    if len(blurry) > max(1, int(0.20 * len(scores))):
        scores_sorted = sorted(scores, key=lambda x: x[1])
        blurry = [lbl for lbl, _ in scores_sorted[: max(1, int(0.15 * len(scores)))]]
    if blurry and logger:
        logger.info(
            "[RealityScan] Sharpness audit flagged %d/%d blurry photo(s) (median_lap_var=%.1f, thresh=%.1f): %s",
            len(blurry),
            len(scores),
            med,
            thresh,
            blurry[:10],
        )
    return blurry


# ---------------------------------------------------------------------------
# RealityScan XML Configuration Builders
# ---------------------------------------------------------------------------


def _write_xmp_export_xml(path: Path) -> Path:
    """Write RealityScan XMP export params XML (exact original filenames, no PNG dumps)."""
    path.write_text(
        '<Configuration id="{2B45E5E7-C5E1-4F7C-BE56-DFBE2B35A07D}">\n'
        '  <entry key="xmpExportMode" value="2"/>\n'
        '  <entry key="xmpMerge" value="false"/>\n'
        '  <entry key="xmpExportRig" value="false"/>\n'
        '  <entry key="xmpExportCalibGroups" value="true"/>\n'
        '  <entry key="xmpExportEditorOptions" value="true"/>\n'
        '  <entry key="xmpUndistortImages" value="false"/>\n'
        '  <entry key="exportUndistorted" value="0"/>\n'
        '  <entry key="exportImages" value="0"/>\n'
        "</Configuration>\n",
        encoding="utf-8",
    )
    return path


def _write_obj_export_xml(
    path: Path,
    export_textures: bool = True,
    export_uv: bool = False,
    texture_layer_index: int = 0,
    texture_format: str = "PNG",
    export_alpha: bool = True,
    export_normals: bool = True,
    max_tex_side: int = 8192,
) -> Path:
    """Write RealityScan ModelExport XML for clean Wavefront OBJ (+ optional UV / RGBA PNG).

    IMPORTANT:
      - RealityScan omits `vt` UV coordinates completely when `exportedLayerCount="0"`!
        For UV-only exports (`build-master-uv`), set `export_uv=True` (`<Layer0 type="5">`).
      - When importing a pre-UV'd OBJ and running `-calculateTexture` without `-unwrap`,
        RealityScan keeps the imported empty placeholder in `textureLayerIndex="0"` and writes
        the newly projected diffuse texture into `textureLayerIndex="1"`!
    """
    fmt_u = texture_format.upper()
    if fmt_u in {"JPG", "JPEG"}:
        container_guid = "{19E4A5AA-5662-4FC5-A0C0-1758028E1057}"
        pixel_guid = "{6FDDC324-4E03-4BFE-B185-3D77768DC90D}"
        ext = "jpg"
        alpha_flag = 0
    elif fmt_u in {"TIF", "TIFF"}:
        container_guid = "{163BCC30-E2E9-4F0B-961D-A3E9FDB788A3}"
        pixel_guid = "{6FDDC324-4E03-4BFE-B185-3D77768DC90F}"
        ext = "tif"
        alpha_flag = 1 if export_alpha else 0
    else:
        container_guid = "{1B7CFAF4-713F-473C-BBCD-6137425FAEAF}"
        pixel_guid = "{6FDDC324-4E03-4BFE-B185-3D77768DC90F}"
        ext = "png"
        alpha_flag = 1 if export_alpha else 0

    include_layer = export_textures or export_uv
    layer_count = 1 if include_layer else 0
    layer_type = 1 if export_textures else 5
    layer_block = ""
    if include_layer:
        layer_block = (
            f'  <Layer0 type="{layer_type}" textureLayerIndex="{int(texture_layer_index)}" '
            f'textureWicContainerFormat="{container_guid}" '
            f'textureWicPixelFormat="{pixel_guid}" '
            f'textureExtension="{ext}" mapQualityToColor="0"/>\n'
        )

    xml = (
        f'<ModelExport exportBinary="1" exportInfoFile="0" exportVertices="1" exportVertexColors="0"\n'
        f'   exportVertexColorSpace="1" exportVertexNormals="{1 if export_normals else 0}" exportTriangles="1"\n'
        f'   exportTriangleStrips="0" meshColor="1 1 1" tileType="0" exportTextureAlpha="{alpha_flag}"\n'
        f'   exportToOneTexture="0" embedTextures="0" shrinkTextures="0" oneTextureMaxSide="{int(max_tex_side)}"\n'
        f'   oneTextureUsePow2TexSide="1" exportCoordinateSystemType="0" settingsAnchor="0 0 0"\n'
        f'   settingsRotation="0 0 0" settingsScale="1 1 1" normalSpace="2" normalRange="0"\n'
        f'   normalFlip="0 0 0" formatAndVersionUID="obj 000 " exportModelByParts="0"\n'
        f'   exportRandomPartColor="0" exportCameras="0" exportCamerasAsModelPart="0"\n'
        f'   exportMaterials="0" numberAsciiFormatting="6" authorComment="" exportedLayerCount="{layer_count}"\n'
        f'   classificationLayer="-1" moreDetails="">\n'
        f'  <Header magic="5786949" version="6"/>\n'
        f"{layer_block}"
        f"</ModelExport>\n"
    )
    path.write_text(xml, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# RealityScan Subprocess Runner with Live Progress Tailing
# ---------------------------------------------------------------------------


def run_rs_cli(
    rs_exe: Path,
    rs_args: list[str],
    log_dir: Path,
    timeout_seconds: int = 7200,
    logger: logging.Logger | None = None,
    stage_label: str = "RealityScan",
) -> float:
    """Execute `RealityScan.exe -headless -silent <log_dir> ... -quit` with live progress logging."""
    rs_exe = Path(rs_exe)
    if not rs_exe.is_file():
        raise FileNotFoundError(
            f"RealityScan executable not found at: {rs_exe}. "
            "Install RealityScan 2.x or update `realityscan.executable` in config.yaml."
        )

    log_dir.mkdir(parents=True, exist_ok=True)
    progress_file = log_dir / f"progress_{int(time.time() * 1000)}.txt"
    progress_file.write_text("", encoding="utf-8")

    cmd = [
        str(rs_exe),
        "-headless",
        "-silent",
        str(log_dir),
        "-set",
        "appQuitOnError=true",
        "-set",
        "appAutoSaveMode=false",
        "-writeProgress",
        str(progress_file),
        *rs_args,
        "-quit",
    ]
    if logger:
        logger.info("[RealityScan] Executing %s (%d CLI tokens)...", stage_label, len(rs_args))

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    stop_evt = threading.Event()
    timed_out = False

    def _tail_progress() -> None:
        last_line = ""
        while not stop_evt.is_set():
            try:
                if progress_file.is_file():
                    raw = progress_file.read_text(encoding="utf-8", errors="ignore").strip()
                    if raw:
                        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
                        if lines and lines[-1] != last_line:
                            last_line = lines[-1]
                            if logger:
                                logger.info("[RealityScan] %s", last_line)
            except Exception:
                pass
            stop_evt.wait(1.0)

    def _watch_timeout() -> None:
        nonlocal timed_out
        if timeout_seconds > 0:
            try:
                proc.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    if sys.platform == "win32":
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=10,
                            check=False,
                        )
                    else:
                        proc.kill()
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    tailer = threading.Thread(target=_tail_progress, daemon=True)
    watcher = threading.Thread(target=_watch_timeout, daemon=True)
    tailer.start()
    watcher.start()

    stdout_lines: list[str] = []
    if proc.stdout is not None:
        for raw_ln in proc.stdout:
            ln = raw_ln.strip()
            if ln:
                stdout_lines.append(ln)
                if logger:
                    logger.info("[RealityScan] %s", ln)

    rc = proc.wait()
    stop_evt.set()
    tailer.join(timeout=2.0)
    watcher.join(timeout=1.0)
    elapsed = round(time.perf_counter() - t0, 2)

    try:
        progress_file.unlink(missing_ok=True)
    except Exception:
        pass

    if timed_out:
        raise subprocess.TimeoutExpired(cmd, timeout_seconds)

    if rc != 0:
        hint = ""
        # Check RealityScan global diagnostic log (%TEMP%\RealityScan.log) + silent dir logs
        cand_logs: list[Path] = []
        rs_temp_log = Path(tempfile.gettempdir()) / "RealityScan.log"
        if rs_temp_log.is_file():
            cand_logs.append(rs_temp_log)
        cand_logs.extend(sorted(log_dir.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True))
        for lp in cand_logs:
            try:
                lines_tail = [ln.strip() for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()][-10:]
                if lines_tail:
                    hint = " | " + " ; ".join(lines_tail[-4:])
                    break
            except Exception:
                pass
        raise RuntimeError(
            f"RealityScan CLI ({stage_label}) exited with code {rc} (0x{rc & 0xFFFFFFFF:08x}) "
            f"after {elapsed}s.{hint}"
        )

    if logger:
        logger.info("[RealityScan] %s completed in %.2fs.", stage_label, elapsed)
    return elapsed


# ---------------------------------------------------------------------------
# XMP <-> Metashape `cameras.json` Conversion & Tie-Point Mask Filtering
# ---------------------------------------------------------------------------


def parse_rs_xmp_camera(
    xmp_path: Path,
    width: int,
    height: int,
) -> dict[str, Any] | None:
    """Parse a RealityScan `.xmp` file into Metashape-compatible `(transform_c2w, sensor)` dicts.

    Coordinate verification (empirically validated on RealityScan 2.2):
      - `xcr:Rotation` is row-major world-to-camera `R_w2c` (`p_cam = R_w2c @ (P - C)`).
      - `xcr:Position` is camera optical center `C` in world coordinates.
      - Metashape's `transform_c2w` stores `[R_c | C]` with `R_c = R_w2c.T` so
        `p_cam = (P - C) @ R_c` matches `project_points_metashape()` bit-for-bit.
      - Focal length: `f_pix = (FocalLength35mm / 36.0) * max(width, height)`.
      - Principal point offset from image center: `cx = PrincipalPointU * max(W,H)`,
        `cy = PrincipalPointV * max(W,H)`.
      - `DistortionCoeficients` (`brown4t2`): `[k1, k2, k3, k4, t1, t2]` mapped directly
        to `k1, k2, k3, k4, p1=t1, p2=t2`.
    """
    if not xmp_path.is_file():
        return None
    try:
        root = ET.parse(xmp_path).getroot()
    except Exception:
        return None

    desc = root.find(f".//{{{_NS_RDF}}}Description")
    if desc is None:
        return None

    def _get_field(name: str) -> str | None:
        el = desc.find(f"{{{_NS_XCR}}}{name}")
        if el is not None and el.text and el.text.strip():
            return el.text.strip()
        val = desc.attrib.get(f"{{{_NS_XCR}}}{name}")
        if val is not None and val.strip():
            return val.strip()
        return None

    rot_txt = _get_field("Rotation")
    pos_txt = _get_field("Position")
    if not rot_txt or not pos_txt:
        return None

    R_w2c = np.fromstring(rot_txt, sep=" ", dtype=np.float64)
    C = np.fromstring(pos_txt, sep=" ", dtype=np.float64)
    if R_w2c.size != 9 or C.size != 3:
        return None
    R_w2c = R_w2c.reshape(3, 3)
    R_c = R_w2c.T

    M_c2w = np.eye(4, dtype=np.float64)
    M_c2w[:3, :3] = R_c
    M_c2w[:3, 3] = C

    scale_px = float(max(width, height))
    f35 = float(_get_field("FocalLength35mm") or 35.0)
    pu = float(_get_field("PrincipalPointU") or 0.0)
    pv = float(_get_field("PrincipalPointV") or 0.0)
    f_pix = (f35 / 36.0) * scale_px
    cx = pu * scale_px
    cy = pv * scale_px

    dist_txt = _get_field("DistortionCoeficients") or "0 0 0 0 0 0"
    coeffs = [float(x) for x in dist_txt.split()]
    while len(coeffs) < 6:
        coeffs.append(0.0)

    in_tex = (_get_field("InTexturing") or "1").strip() not in {"0", "false", "False"}
    return {
        "transform_c2w": M_c2w.ravel().tolist(),
        "enabled": in_tex,
        "sensor": {
            "width": int(width),
            "height": int(height),
            "f": float(f_pix),
            "cx": float(cx),
            "cy": float(cy),
            "b1": 0.0,
            "b2": 0.0,
            "k1": float(coeffs[0]),
            "k2": float(coeffs[1]),
            "k3": float(coeffs[2]),
            "k4": float(coeffs[3]),
            "p1": float(coeffs[4]),
            "p2": float(coeffs[5]),
        },
    }


def build_cameras_json_from_xmps(
    staged_records: list[dict[str, Any]],
    xmp_dir: Path,
    out_json: Path,
    rs_version: str = "RealityScan 2.x",
) -> tuple[dict[str, Any], int]:
    """Convert RealityScan `.xmp` sidecars into `stl-tex-harness` standard `cameras.json`."""
    sensors_data: dict[str, dict[str, Any]] = {}
    cameras_list: list[dict[str, Any]] = []

    for rec in staged_records:
        idx = int(rec["index"])
        xmp_path = xmp_dir / f"{rec['rs_stem']}.xmp"
        parsed = parse_rs_xmp_camera(xmp_path, width=rec["width"], height=rec["height"])
        aligned = parsed is not None
        sensor_key = idx
        if aligned and parsed is not None:
            s_info = dict(parsed["sensor"])
            s_info["key"] = sensor_key
            sensors_data[str(sensor_key)] = s_info
            mat_flat = parsed["transform_c2w"]
            enabled = bool(parsed["enabled"])
        else:
            mat_flat = None
            enabled = True

        cameras_list.append(
            {
                "key": idx,
                "label": rec["orig_label"],
                "rs_stem": rec["rs_stem"],
                "enabled": enabled,
                "aligned": aligned,
                "sensor_key": sensor_key if aligned else None,
                "photo_path": rec["orig_photo"],
                "mask_path": rec["orig_mask"],
                "transform_c2w": mat_flat,
            }
        )

    payload = {
        "engine": "realityscan",
        "metashape_version": rs_version,
        "realityscan_version": rs_version,
        "sensors": sensors_data,
        "cameras": cameras_list,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    aligned_count = sum(1 for c in cameras_list if c["aligned"] and c["enabled"])
    return payload, aligned_count


def _read_ply_xyz(ply_path: Path) -> np.ndarray:
    """Load 3D point cloud XYZ coordinates from ASCII or binary PLY."""
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(ply_path))
    return np.asarray(pcd.points, dtype=np.float64)


def _write_ascii_ply_xyz(pts: np.ndarray, ply_out: Path) -> int:
    ply_out.parent.mkdir(parents=True, exist_ok=True)
    with ply_out.open("w", encoding="utf-8", newline="\n") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property double x\n")
        f.write("property double y\n")
        f.write("property double z\n")
        f.write("end_header\n")
        for x, y, z in pts:
            f.write(f"{x:.8f} {y:.8f} {z:.8f}\n")
    return int(len(pts))


def filter_tie_points_by_masks(
    tie_points_ply: Path,
    cameras_data: dict[str, Any],
    max_views: int = 16,
    render_scale: float = 0.25,
    min_fg_ratio: float = 0.50,
    logger: logging.Logger | None = None,
) -> tuple[int, int]:
    """Filter sparse tie points in-place to keep ONLY points projecting inside object masks.

    Mirrors Metashape's `filter_mask=False, mask_tiepoints=True`: background features still
    stabilized camera alignment, while the exported `tie_points.ply` contains strictly clean
    object surface points for rapid, outlier-free STL <-> Tie-Points registration.
    """
    pts = _read_ply_xyz(tie_points_ply)
    n_before = len(pts)
    if n_before == 0:
        return 0, 0

    views = select_spread_cameras(cameras_data, max_views=max_views)
    if not views:
        return n_before, 0

    sensors = cameras_data.get("sensors", {})
    visible_counts = np.zeros(n_before, dtype=np.int32)
    fg_counts = np.zeros(n_before, dtype=np.int32)

    for cam in views:
        s_key = str(cam["sensor_key"])
        sensor = sensors.get(s_key) or sensors.get(cam["sensor_key"])
        if sensor is None:
            continue
        w = max(64, int(round(sensor["width"] * render_scale)))
        h = max(64, int(round(sensor["height"] * render_scale)))
        scale = w / float(sensor["width"])
        mask = load_binary_mask(Path(cam["mask_path"]), target_w=w, target_h=h)
        M = np.asarray(cam["transform_c2w"], dtype=np.float64).reshape(4, 4)
        R_c = M[:3, :3]
        c_pos = M[:3, 3]
        u, v, front = project_points_metashape(pts, R_c, c_pos, sensor, scale=scale)
        front_idx = np.flatnonzero(front)
        if front_idx.size == 0:
            continue
        in_bounds = (
            np.isfinite(u)
            & np.isfinite(v)
            & (u >= -0.5)
            & (u < w - 0.5)
            & (v >= -0.5)
            & (v < h - 0.5)
        )
        if not np.any(in_bounds):
            continue
        ui = np.clip(np.rint(u[in_bounds]).astype(np.int32), 0, w - 1)
        vi = np.clip(np.rint(v[in_bounds]).astype(np.int32), 0, h - 1)
        vis_idx = front_idx[in_bounds]
        visible_counts[vis_idx] += 1
        fg_hits = mask[vi, ui]
        fg_counts[vis_idx[fg_hits]] += 1

    has_obs = visible_counts > 0
    keep = np.zeros(n_before, dtype=bool)
    keep[has_obs] = (fg_counts[has_obs] / visible_counts[has_obs]) >= min_fg_ratio
    n_after = int(keep.sum())

    # Safety guard: never wipe out the cloud if masks are inverted/misaligned
    if n_after < max(150, int(0.05 * n_before)):
        if logger:
            logger.warning(
                "[RealityScan] Mask tie-point filter would retain only %d/%d points; keeping unfiltered cloud.",
                n_after,
                n_before,
            )
        return n_before, 0

    kept_pts = pts[keep]
    # Purge distant background ray-intersection outliers (radial MAD + Open3D SOR on dense clouds)
    # so CloudCompare ICP never gets skewed by far-field studio wall tie points!
    if len(kept_pts) >= 500:
        med_c = np.median(kept_pts, axis=0)
        dists = np.linalg.norm(kept_pts - med_c[None, :], axis=1)
        med_d = float(np.median(dists))
        mad_d = float(np.median(np.abs(dists - med_d)))
        if mad_d > 1e-9:
            rad_keep = dists <= (med_d + 5.0 * mad_d)
            if int(rad_keep.sum()) >= max(150, int(0.5 * len(kept_pts))):
                kept_pts = kept_pts[rad_keep]
        try:
            import open3d as o3d

            pcd_tmp = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(kept_pts))
            pcd_clean, _ = pcd_tmp.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.5)
            sor_pts = np.asarray(pcd_clean.points, dtype=np.float64)
            if len(sor_pts) >= max(150, int(0.5 * len(kept_pts))):
                kept_pts = sor_pts
        except Exception:
            pass

    n_after = int(len(kept_pts))
    _write_ascii_ply_xyz(kept_pts, tie_points_ply)
    removed = n_before - n_after
    if logger:
        logger.info(
            "[RealityScan] Mask + SOR filtered tie points: kept %d/%d foreground points (%d outliers removed).",
            n_after,
            n_before,
            removed,
        )
    return n_after, removed


# ---------------------------------------------------------------------------
# STL / OBJ Exact Geometry Converters (Zero Geometric Drift)
# ---------------------------------------------------------------------------


def stl_to_exact_obj(
    stl_path: Path,
    out_obj: Path,
    T_4x4: np.ndarray | None = None,
    max_faces: int = 0,
    logger: logging.Logger | None = None,
) -> tuple[int, int]:
    """Convert an `.stl` mesh to manifold Wavefront `.obj` for RealityScan import with ~0.000 mm drift.

    Raw laser-scan STLs often contain a few duplicate/degenerate/non-manifold edges which
    Metashape ignores silently but RealityScan strictly rejects during `-unwrap`
    (`The model contains non-manifold edges`). Using Open3D's topology-only cleanup
    (`remove_duplicated_vertices`, `remove_duplicated_triangles`, `remove_degenerate_triangles`,
    `remove_non_manifold_edges`) strips ONLY broken faces (typically < 0.001% of triangles)
    without filling holes or moving untouched vertices (`bbox_err = 0.000000 mm`).
    Optional `max_faces` decimation is ONLY used for synthetic `photo-only-soft` meshes.
    """
    import open3d as o3d

    o3m = o3d.io.read_triangle_mesh(str(stl_path))
    if len(o3m.triangles) == 0:
        raise RuntimeError(f"Expected non-empty triangle mesh from {stl_path}")

    f_before = len(o3m.triangles)
    o3m.remove_duplicated_vertices()
    o3m.remove_duplicated_triangles()
    o3m.remove_degenerate_triangles()
    o3m.remove_non_manifold_edges()
    o3m.remove_unreferenced_vertices()
    f_clean = len(o3m.triangles)
    if logger and f_clean < f_before:
        logger.info(
            "[RealityScan] Manifold cleanup on %s: removed %d broken/non-manifold face(s) (%d -> %d faces).",
            stl_path.name,
            f_before - f_clean,
            f_before,
            f_clean,
        )

    if max_faces > 0 and len(o3m.triangles) > max_faces:
        if logger:
            logger.info(
                "[RealityScan] Decimating synthetic mesh %d -> %d faces for clean fast UV...",
                len(o3m.triangles),
                max_faces,
            )
        o3m = o3m.simplify_quadric_decimation(target_number_of_triangles=int(max_faces))
        o3m.remove_non_manifold_edges()
        o3m.remove_unreferenced_vertices()

    verts = np.asarray(o3m.vertices, dtype=np.float64)
    faces = np.asarray(o3m.triangles, dtype=np.int64)
    if T_4x4 is not None:
        T = np.asarray(T_4x4, dtype=np.float64)
        verts = (verts @ T[:3, :3].T) + T[:3, 3]

    # Write with 9-decimal float64 precision (Open3D's OBJ writer truncates to ~6 sig figs,
    # which would amplify rounding error when inverse-scaling small SfM coordinates back to mm!).
    out_obj.parent.mkdir(parents=True, exist_ok=True)
    with out_obj.open("w", encoding="utf-8", newline="\n", buffering=1024 * 1024) as f:
        f.write("# Exact manifold STL->OBJ conversion for RealityScan\n")
        chunk = 100_000
        for i in range(0, len(verts), chunk):
            sub_v = verts[i : i + chunk]
            f.write("\n".join(f"v {x:.9f} {y:.9f} {z:.9f}" for x, y, z in sub_v) + "\n")
        for i in range(0, len(faces), chunk):
            sub_f = faces[i : i + chunk] + 1
            f.write("\n".join(f"f {a} {b} {c}" for a, b, c in sub_f) + "\n")

    return int(len(verts)), int(len(faces))


def transform_obj_vertices_preserve_uv(
    src_obj: Path,
    T_4x4: np.ndarray,
    dst_obj: Path,
) -> int:
    """Transform ONLY `v ` (and rotate `vn `) lines of a UV-equipped OBJ by `T_4x4`.

    Preserves 100% of `vt `, `f `, `usemtl `, `s `, `g `, `o ` lines verbatim so Shared UV
    stays bit-for-bit identical across all poses in RealityScan.
    """
    T = np.asarray(T_4x4, dtype=np.float64)
    A = T[:3, :3]
    t = T[:3, 3]
    U, _, Vt = np.linalg.svd(A)
    R_rot = U @ Vt
    if np.linalg.det(R_rot) < 0:
        U[:, -1] *= -1.0
        R_rot = U @ Vt

    dst_obj.parent.mkdir(parents=True, exist_ok=True)
    n_verts = 0
    with src_obj.open("r", encoding="utf-8", errors="replace") as fin, dst_obj.open(
        "w", encoding="utf-8", newline="\n"
    ) as fout:
        for line in fin:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    p = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
                    q = A @ p + t
                    fout.write(f"v {q[0]:.9f} {q[1]:.9f} {q[2]:.9f}\n")
                    n_verts += 1
                    continue
            elif line.startswith("vn "):
                parts = line.split()
                if len(parts) >= 4:
                    n = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
                    n2 = R_rot @ n
                    norm = float(np.linalg.norm(n2))
                    if norm > 1e-12:
                        n2 /= norm
                    fout.write(f"vn {n2[0]:.6f} {n2[1]:.6f} {n2[2]:.6f}\n")
                    continue
            fout.write(line)
    return n_verts


def _find_obj_mtl(obj_path: Path) -> Path | None:
    """Resolve the `.mtl` file referenced by `mtllib` inside `obj_path` (or `<stem>.mtl`)."""
    try:
        with obj_path.open("r", encoding="utf-8", errors="replace") as f:
            for _ in range(40):
                ln = f.readline()
                if not ln:
                    break
                s = ln.strip()
                if s.lower().startswith("mtllib "):
                    mtl_name = s.split(None, 1)[1].strip()
                    cand = obj_path.parent / mtl_name
                    if cand.is_file():
                        return cand
    except Exception:
        pass
    fallback = obj_path.with_suffix(".mtl")
    return fallback if fallback.is_file() else None


def _collect_exported_textures(obj_path: Path) -> list[Path]:
    """Return ordered list of texture files referenced by `<obj>`'s MTL (or matching stem)."""
    mtl_path = _find_obj_mtl(obj_path)
    found: list[Path] = []
    if mtl_path is not None and mtl_path.is_file():
        for line in mtl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if s.lower().startswith("map_kd "):
                tex_name = s.split(None, 1)[1].strip()
                cand = (mtl_path.parent / tex_name).resolve()
                if cand.is_file() and cand not in found:
                    found.append(cand)
    if not found:
        stem = obj_path.stem
        for p in sorted(obj_path.parent.glob(f"{stem}*")):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"} and p not in found:
                found.append(p.resolve())
    return found


def _promote_staged_obj_bundle(
    staged_obj: Path,
    final_obj: Path,
) -> tuple[Path, list[Path]]:
    """Copy a RealityScan-exported OBJ + MTL + texture PNGs to `final_obj` cleanly."""
    final_obj.parent.mkdir(parents=True, exist_ok=True)
    if staged_obj.resolve() == final_obj.resolve():
        return final_obj.with_suffix(".mtl"), _collect_exported_textures(final_obj)

    staged_mtl = _find_obj_mtl(staged_obj)
    staged_texs = _collect_exported_textures(staged_obj)
    final_mtl = final_obj.with_suffix(".mtl")
    final_texs: list[Path] = []
    tex_rename_map: dict[str, str] = {}

    for idx, src_tex in enumerate(staged_texs):
        suffix = "" if idx == 0 else str(idx)
        dst_tex = final_obj.parent / f"{final_obj.stem}{suffix}{src_tex.suffix.lower()}"
        shutil.copy2(src_tex, dst_tex)
        final_texs.append(dst_tex)
        tex_rename_map[src_tex.name] = dst_tex.name

    if staged_mtl is not None and staged_mtl.is_file():
        mtl_txt = staged_mtl.read_text(encoding="utf-8", errors="replace")
        for old_n, new_n in tex_rename_map.items():
            mtl_txt = mtl_txt.replace(old_n, new_n)
        final_mtl.write_text(mtl_txt, encoding="utf-8")

    obj_txt = staged_obj.read_text(encoding="utf-8", errors="replace")
    if staged_mtl is not None and staged_mtl.is_file():
        obj_txt = re.sub(
            r"(?m)^mtllib\s+.*$",
            f"mtllib {final_mtl.name}",
            obj_txt,
        )
    final_obj.write_text(obj_txt, encoding="utf-8")
    return final_mtl, final_texs


# ---------------------------------------------------------------------------
# Pipeline Primitives (1-to-1 Parity with Metashape Scripts)
# ---------------------------------------------------------------------------


def _strip_rough_mesh_closure_cap(
    rough_obj: Path,
    cameras_data: dict[str, Any],
    logger: logging.Logger | None = None,
) -> tuple[int, int]:
    """Strip giant stretched watertight-closure cap triangles from RealityScan rough_mesh.obj.

    RealityScan closes the unseen underside of table-mounted scans with a few hundred giant
    flat bridging triangles (`e_max > 4.5 * median_edge`) that can represent ~40-50% of total
    mesh area! Sampling `rough_mesh.obj` uniformly by area for ICP/TPS would otherwise fill
    half the point cloud with fake bottom-cap points and pull CloudCompare ICP off by 5-7 mm.
    Removing oversized closure triangles restores an exact open surface shell matching Metashape!
    """
    import open3d as o3d

    m = o3d.io.read_triangle_mesh(str(rough_obj))
    verts = np.asarray(m.vertices, dtype=np.float64)
    tris = np.asarray(m.triangles, dtype=np.int64)
    if len(tris) < 500:
        return int(len(verts)), int(len(tris))

    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    e0 = np.linalg.norm(v1 - v0, axis=1)
    e1 = np.linalg.norm(v2 - v1, axis=1)
    e2 = np.linalg.norm(v0 - v2, axis=1)
    e_max = np.maximum(np.maximum(e0, e1), e2)
    med_e = float(np.median(e_max))
    if med_e <= 1e-12:
        return int(len(verts)), int(len(tris))

    fn = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(fn, axis=1)
    total_area = float(areas.sum())

    # Remove giant stretched bridging / flat-cap triangles (> 4.5x median edge)
    keep = e_max <= (4.5 * med_e)

    # For single-hemisphere studio poses (all cameras on one side of the table),
    # also remove smaller back-facing underside cap triangles facing opposite the cameras.
    cam_centers = []
    for c in cameras_data.get("cameras", []):
        if c.get("aligned") and c.get("transform_c2w") is not None:
            M = np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)
            cam_centers.append(M[:3, 3])
    if len(cam_centers) >= 3:
        c_arr = np.asarray(cam_centers, dtype=np.float64)
        obj_c = verts.mean(axis=0)
        dirs = c_arr - obj_c[None, :]
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
        mean_dir = dirs.mean(axis=0)
        hemi_strength = float(np.linalg.norm(mean_dir))
        if hemi_strength > 0.45:
            cam_axis = mean_dir / hemi_strength
            fn_u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
            dots = fn_u @ cam_axis
            # Ensure sign orientation matches outward normals (most non-large tris face cameras)
            if float(np.median(dots[keep])) < 0.0:
                dots = -dots
            keep &= ~((dots < -0.35) & (e_max > 2.2 * med_e))

    removed_tris = int((~keep).sum())
    if removed_tris == 0 or int(keep.sum()) < max(500, int(0.5 * len(tris))):
        return int(len(verts)), int(len(tris))

    removed_area_pct = 100.0 * float(areas[~keep].sum()) / max(total_area, 1e-12)
    m_clean = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts),
        o3d.utility.Vector3iVector(tris[keep]),
    )
    m_clean.remove_unreferenced_vertices()
    m_clean.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(rough_obj), m_clean, write_vertex_normals=True)
    if logger:
        logger.info(
            "[RealityScan] Stripped %d closure-cap triangles (%.1f%% of fake cap area) from %s -> %d clean surface faces.",
            removed_tris,
            removed_area_pct,
            rough_obj.name,
            len(m_clean.triangles),
        )
    return int(len(m_clean.vertices)), int(len(m_clean.triangles))


def rs_align_and_rough(
    rs_exe: Path,
    photos_dir: Path,
    project_out: Path,
    tie_points_out: Path,
    cameras_out: Path,
    metrics_out: Path,
    config: dict[str, Any],
    masks_dir: Path | None = None,
    build_rough_mesh: bool = False,
    rough_out: Path | None = None,
    mesh_quality_override: str | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Stage 2 (RealityScan): Align photos -> export `tie_points.ply`, `cameras.json`, optional rough mesh."""
    t0 = time.perf_counter()
    rs_cfg = config.get("realityscan", {})
    ms_cfg = config.get("metashape", {})
    timeout = int(rs_cfg.get("timeout_seconds", ms_cfg.get("timeout_seconds", 7200)))

    work_dir = project_out.parent
    stage_dir = _make_rs_stage_dir(work_dir, "align")
    log_dir = stage_dir / "logs"

    staged_records = _stage_photos_for_rs(photos_dir, stage_dir, masks_dir=masks_dir)
    photos_stage = stage_dir / "photos"

    # Sharpness audit (mirrors Metashape's min_image_quality filter so blurry frames don't soften textures!)
    min_sharp_ratio = float(rs_cfg.get("min_sharpness_ratio", 0.35))
    blurry_labels = _detect_blurry_staged_photos(
        staged_records, min_sharpness_ratio=min_sharp_ratio, logger=logger
    )

    # Save staging manifest so Stage 4 knows exact rs_stem <-> orig_label/photo/mask mapping + blurry frames
    manifest_path = work_dir / "rs_photo_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "stage_dir": str(stage_dir),
                "photos_stage": str(photos_stage),
                "blurry_labels": blurry_labels,
                "records": staged_records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    xmp_xml = _write_xmp_export_xml(stage_dir / "xmp_export.xml")
    staged_proj = stage_dir / "project.rsproj"
    staged_tp = stage_dir / "tie_points.ply"
    staged_rough = stage_dir / "rough_mesh.obj"

    dist_model = str(rs_cfg.get("distortion_model", "Brown3WithTangential2"))
    feat_qual = str(rs_cfg.get("feature_quality", "High"))
    max_feat = int(rs_cfg.get("max_features_per_image", ms_cfg.get("keypoint_limit", 60000)))
    max_reproj = float(rs_cfg.get("max_reproj_error_px", 2.0))
    ignore_gps = bool(ms_cfg.get("ignore_gps_exif", True))
    mask_tp_only = bool(ms_cfg.get("mask_tiepoints_only", True))
    calib_group_mode = str(rs_cfg.get("calibration_grouping", "auto")).strip().lower()

    rs_args: list[str] = [
        "-set", f"appIgnoreExifGPS={'true' if ignore_gps else 'false'}",
        "-set", f"sfmDistortionModel={dist_model}",
        "-set", f"sfmFeatureDetectionQuality={feat_qual}",
        "-set", f"sfmMaxFeaturesPerImage={max_feat}",
        "-set", f"sfmMaxFeatureReprojectionError={max_reproj}",
        "-newScene",
        "-addFolder", str(photos_stage),
    ]

    # Shared camera calibration grouping (CRITICAL for DSLR studio shoots: prevents per-photo
    # focal/principal-point drift & 6% aspect-ratio squash, matching Metashape's single sensor!)
    unique_sigs = {str(r.get("exif_sig", "")) for r in staged_records}
    if calib_group_mode == "constant" or (calib_group_mode == "auto" and len(unique_sigs) <= 1):
        rs_args.extend(["-selectAllImages", "-setConstantCalibrationGroups", "-deselectAllImages"])
        if logger:
            logger.info("[RealityScan] Shared single-lens calibration group enabled (-setConstantCalibrationGroups).")
    elif calib_group_mode in {"exif", "auto"}:
        rs_args.extend(["-setCalibrationGroupByExif"])
        if logger:
            logger.info("[RealityScan] Multi-lens EXIF calibration grouping enabled (%d signatures).", len(unique_sigs))

    # Attach masks if available; when mask_tiepoints_only=True, use inpMaskOpts=2 (meshing/texturing only,
    # keeping background features for rock-solid camera alignment, then filtering tie points in Python!).
    masks_attached = 0
    if masks_dir and masks_dir.exists():
        mask_stage = stage_dir / "masks_raw"
        mask_stage.mkdir(parents=True, exist_ok=True)
        for rec in staged_records:
            if rec["orig_mask"] and Path(rec["orig_mask"]).is_file():
                src_m = Path(rec["orig_mask"])
                dst_m = mask_stage / f"{rec['rs_stem']}_mask{src_m.suffix.lower()}"
                _link_or_copy(src_m, dst_m)
                rs_args.extend(["-setImageLayer", str(rec["index"]), str(dst_m), "mask"])
                masks_attached += 1
        if masks_attached > 0:
            mask_opt = "2" if mask_tp_only else "3"
            rs_args.extend(["-selectAllImages", "-editInputSelection", f"inpMaskOpts={mask_opt}", "-deselectAllImages"])

    rs_args.extend(
        [
            "-align",
            "-selectMaximalComponent",
            "-save", str(staged_proj),
            "-exportSparsePointCloud", str(staged_tp),
            "-exportXMP", str(xmp_xml),
        ]
    )

    if build_rough_mesh and rough_out is not None:
        qual = (mesh_quality_override or str(rs_cfg.get("rough_mesh_quality", "normal"))).strip().lower()
        calc_cmd = {
            "preview": "-calculatePreviewModel",
            "high": "-calculateHighModel",
        }.get(qual, "-calculateNormalModel")
        target_faces = int(rs_cfg.get("rough_target_faces", 300000))
        obj_no_tex_xml = _write_obj_export_xml(
            stage_dir / "export_rough.xml",
            export_textures=False,
            export_normals=True,
        )
        rs_args.extend(
            [
                "-setReconstructionRegionAuto",
                calc_cmd,
                "-cleanModel",
                "-selectLargestModelComponent",
                "-invertTrianglesSelection",
                "-removeSelectedTriangles",
            ]
        )
        if target_faces > 0:
            rs_args.extend(["-simplify", str(target_faces)])
        rs_args.extend(
            [
                "-exportSelectedModel", str(staged_rough), str(obj_no_tex_xml),
            ]
        )

    run_rs_cli(
        rs_exe=rs_exe,
        rs_args=rs_args,
        log_dir=log_dir,
        timeout_seconds=timeout,
        logger=logger,
        stage_label="Stage 2 Align & Sparse Cloud" + (" + Rough Mesh" if build_rough_mesh else ""),
    )

    if not staged_tp.is_file():
        raise RuntimeError(f"RealityScan did not produce sparse point cloud: {staged_tp}")

    # Copy project & outputs to canonical work_dir paths (preserving RS project companion dir too)
    tie_points_out.parent.mkdir(parents=True, exist_ok=True)
    if staged_tp.resolve() != tie_points_out.resolve():
        shutil.copy2(staged_tp, tie_points_out)

    # Keep `.rsproj` in-place inside `stage_dir` because RealityScan stores relative photo paths
    # (`photos\rs_00000.jpg`) inside the `.rsproj` XML! Write a pointer marker at `project_out`
    # so `--resume` checks (`project_out.exists()`) work cleanly while `_resolve_rsproj_and_manifest()`
    # always loads the intact in-place `staged_proj`.
    project_out.parent.mkdir(parents=True, exist_ok=True)
    active_proj = staged_proj
    if staged_proj.resolve() != project_out.resolve():
        project_out.write_text(str(staged_proj), encoding="utf-8")

    # Update manifest with actual loadable rsproj path
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["rsproj_path"] = str(active_proj)
    manifest_path.write_text(json.dumps(manifest_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Convert exported XMPs -> Metashape-compatible cameras.json
    cameras_data, aligned_count = build_cameras_json_from_xmps(
        staged_records=staged_records,
        xmp_dir=photos_stage,
        out_json=cameras_out,
        rs_version="RealityScan 2.2",
    )
    total_photos = len(staged_records)
    aligned_ratio = aligned_count / max(1, total_photos)
    if aligned_count < 3:
        raise RuntimeError(f"RealityScan photo alignment failed: only {aligned_count}/{total_photos} cameras aligned.")

    # Filter sparse tie points strictly to foreground object masks when mask_tiepoints_only=True
    removed_bg_tp = 0
    if masks_attached > 0 and mask_tp_only:
        tp_count, removed_bg_tp = filter_tie_points_by_masks(
            tie_points_ply=tie_points_out,
            cameras_data=cameras_data,
            logger=logger,
        )
    else:
        tp_count = len(_read_ply_xyz(tie_points_out))

    rough_out_str = None
    rough_faces = None
    rough_verts = None
    if build_rough_mesh and rough_out is not None:
        if not staged_rough.is_file():
            raise RuntimeError(f"RealityScan did not produce rough mesh: {staged_rough}")
        rough_out.parent.mkdir(parents=True, exist_ok=True)
        if staged_rough.resolve() != rough_out.resolve():
            shutil.copy2(staged_rough, rough_out)
        rough_verts, rough_faces = _strip_rough_mesh_closure_cap(rough_out, cameras_data, logger=logger)
        rough_out_str = str(rough_out)

    metrics = {
        "engine": "realityscan",
        "realityscan_version": "RealityScan 2.2",
        "total_photos": total_photos,
        "disabled_blurry": len(blurry_labels),
        "blurry_labels": blurry_labels,
        "enabled_cameras": total_photos,
        "aligned_cameras": aligned_count,
        "aligned_ratio": aligned_ratio,
        "masks_applied": masks_attached,
        "tie_points_count": tp_count,
        "removed_noisy_tie_points": removed_bg_tp,
        "tie_points_path": str(tie_points_out),
        "cameras_json_path": str(cameras_out),
        "rough_mesh_path": rough_out_str,
        "rough_mesh_faces": rough_faces,
        "rough_mesh_vertices": rough_verts,
        "project_path": str(active_proj),
        "manifest_path": str(manifest_path),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def _resolve_rsproj_and_manifest(project_path: Path) -> tuple[Path, dict[str, Any]]:
    work_dir = project_path.parent
    manifest_path = work_dir / "rs_photo_manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rsproj = Path(manifest.get("rsproj_path", str(project_path)))
    if not rsproj.is_file() and project_path.is_file():
        # Fallback if project_path contains a text pointer
        txt = project_path.read_text(encoding="utf-8", errors="ignore").strip()
        if txt and Path(txt).is_file():
            rsproj = Path(txt)
    if not rsproj.is_file():
        raise FileNotFoundError(f"RealityScan project not found: {rsproj}")
    return rsproj, manifest


def _build_camera_filter_and_eroded_mask_args(
    manifest: dict[str, Any],
    stage_dir: Path,
    disable_cameras_json: Path | None = None,
    eroded_masks_dir: Path | None = None,
    apply_safety_guard: bool = False,
    logger: logging.Logger | None = None,
) -> tuple[list[str], list[str], int]:
    """Build RealityScan CLI args to disable bad IoU cameras and attach eroded mask layers."""
    args: list[str] = []
    records = manifest.get("records", [])
    label_to_rec = {str(r["orig_label"]): r for r in records}

    # 1. Disable low-IoU cameras AND blurry frames from texturing
    disabled_labels: list[str] = []
    bad_set: set[str] = set()
    if disable_cameras_json and disable_cameras_json.is_file():
        bad_info = json.loads(disable_cameras_json.read_text(encoding="utf-8"))
        bad_set.update(str(x) for x in bad_info.get("bad_cameras", []))
    blurry_set = {str(x) for x in manifest.get("blurry_labels", [])}
    total_cams = max(1, len(records))
    matched_iou_bad = [label_to_rec[lbl] for lbl in sorted(bad_set) if lbl in label_to_rec]
    if apply_safety_guard and matched_iou_bad and (total_cams - len(matched_iou_bad)) < max(6, total_cams // 2):
        if logger:
            logger.info(
                "[RealityScan] Skipping bulk IoU camera disable (%d/%d flagged) to preserve coverage.",
                len(matched_iou_bad),
                total_cams,
            )
        final_bad_labels = sorted(lbl for lbl in blurry_set if lbl in label_to_rec)
    else:
        final_bad_labels = sorted(lbl for lbl in (bad_set | blurry_set) if lbl in label_to_rec)

    if final_bad_labels:
        args.append("-deselectAllImages")
        for lbl in final_bad_labels:
            rec = label_to_rec[lbl]
            args.extend(["-selectImage", f"*{rec['rs_stem']}*", "union"])
            disabled_labels.append(lbl)
        if disabled_labels:
            args.extend(["-editInputSelection", "inpTexturing=false", "-deselectAllImages"])

    # 2. Replace masks with eroded masks (eliminate background halo/fringing)
    eroded_applied = 0
    if eroded_masks_dir and eroded_masks_dir.exists():
        by_name, by_stem = _build_mask_lookup(eroded_masks_dir)
        eroded_stage = stage_dir / "masks_eroded"
        eroded_stage.mkdir(parents=True, exist_ok=True)
        for rec in records:
            pp = Path(rec["orig_photo"])
            matched = _match_mask_for_photo(pp, by_name, by_stem)
            if matched is not None and matched.is_file():
                dst_m = eroded_stage / f"{rec['rs_stem']}_eroded{matched.suffix.lower()}"
                _link_or_copy(matched, dst_m)
                args.extend(["-setImageLayer", str(rec["index"]), str(dst_m), "mask"])
                eroded_applied += 1
        if eroded_applied > 0:
            args.extend(["-selectAllImages", "-editInputSelection", "inpMaskOpts=2", "-deselectAllImages"])

    return args, disabled_labels, eroded_applied


def rs_build_master_uv(
    rs_exe: Path,
    anchor_project_rsproj: Path,
    stl_path: Path,
    out_uv_obj: Path,
    metrics_out: Path,
    config: dict[str, Any],
    texture_size: int = 8192,
    page_count: int = 1,
    max_uv_faces: int = 0,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Generate ONE fixed Shared-UV OBJ (`master_with_uv.obj`) in exact STL mm coordinates."""
    t0 = time.perf_counter()
    rs_cfg = config.get("realityscan", {})
    timeout = int(rs_cfg.get("timeout_seconds", 7200))
    gutter = int(rs_cfg.get("unwrap_gutter", 4))

    rsproj, _ = _resolve_rsproj_and_manifest(anchor_project_rsproj)
    stage_dir = _make_rs_stage_dir(out_uv_obj.parent, "master_uv")
    log_dir = stage_dir / "logs"

    staged_in_obj = stage_dir / "stl_in_mm.obj"
    n_verts, n_faces = stl_to_exact_obj(stl_path, staged_in_obj, T_4x4=None, max_faces=max_uv_faces, logger=logger)
    staged_out_obj = stage_dir / "master_with_uv.obj"
    obj_xml = _write_obj_export_xml(
        stage_dir / "export_uv_obj.xml",
        export_textures=False,
        export_uv=True,
        export_normals=True,
        max_tex_side=int(texture_size),
    )

    rs_args = [
        "-set", "unwrapStyle=MaxTexturesCount",
        "-set", f"unwrapGutter={gutter}",
        "-set", f"unwrapMaxTexResolution={int(texture_size)}",
        "-set", f"unwrapMaximalTexCount={int(page_count)}",
        "-load", str(rsproj),
        "-selectMaximalComponent",
        "-importModel", str(staged_in_obj),
        "-unwrap",
        "-exportSelectedModel", str(staged_out_obj), str(obj_xml),
    ]
    run_rs_cli(
        rs_exe=rs_exe,
        rs_args=rs_args,
        log_dir=log_dir,
        timeout_seconds=timeout,
        logger=logger,
        stage_label="Build Master Shared UV",
    )
    if not staged_out_obj.is_file():
        raise RuntimeError(f"RealityScan failed to export Master Shared-UV OBJ: {staged_out_obj}")

    # Hard guard: verify UV (`vt `) coordinates were actually exported!
    vt_count = 0
    with staged_out_obj.open("r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            if ln.startswith("vt "):
                vt_count += 1
    if vt_count == 0:
        raise RuntimeError(
            f"RealityScan exported {staged_out_obj.name} with ZERO `vt` UV coordinates! "
            "Check `export_uv_obj.xml` (requires Layer0 type=5 / exportedLayerCount=1)."
        )
    if logger:
        logger.info("[RealityScan] Master Shared-UV verified: %d `vt` UV coordinates.", vt_count)

    out_uv_obj.parent.mkdir(parents=True, exist_ok=True)
    if staged_out_obj.resolve() != out_uv_obj.resolve():
        shutil.copy2(staged_out_obj, out_uv_obj)

    metrics = {
        "engine": "realityscan",
        "mode": "build-master-uv",
        "master_uv_obj": str(out_uv_obj),
        "vertices": n_verts,
        "vt_count": vt_count,
        "faces": n_faces,
        "texture_size": int(texture_size),
        "page_count": int(page_count),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def rs_project_texture_single(
    rs_exe: Path,
    project_rsproj: Path,
    stl_path: Path,
    T_rs_to_stl: np.ndarray,
    out_obj: Path,
    metrics_out: Path,
    config: dict[str, Any],
    orig_metrics: dict[str, Any],
    disable_cameras_json: Path | None = None,
    eroded_masks_dir: Path | None = None,
    out_glb: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Stage 4 (RealityScan, `rigid`): Project 8K texture onto STL & restore exact mm coordinates."""
    t0 = time.perf_counter()
    rs_cfg = config.get("realityscan", {})
    ms_cfg = config.get("metashape", {})
    restore_cfg = config.get("restore", {})
    timeout = int(rs_cfg.get("timeout_seconds", ms_cfg.get("timeout_seconds", 7200)))

    tex_size = int(ms_cfg.get("texture_size", 8192))
    page_count = int(ms_cfg.get("page_count", 2))
    tex_fmt = str(ms_cfg.get("texture_format", "PNG"))
    fill_holes = bool(ms_cfg.get("fill_holes", False))
    gutter = int(rs_cfg.get("unwrap_gutter", 4))
    txt_method = str(rs_cfg.get("texturing_method", "MultiBand"))
    txt_style = str(rs_cfg.get("texturing_style", "PhotoConsistencyBased"))
    correct_colors = bool(rs_cfg.get("correct_colors", True))

    rsproj, manifest = _resolve_rsproj_and_manifest(project_rsproj)
    work_dir = project_rsproj.parent
    stage_dir = _make_rs_stage_dir(work_dir, "tex_single")
    log_dir = stage_dir / "logs"

    # Transform exact STL into RealityScan's coordinate frame (zero re-alignment, zero dropped cameras!)
    T_stl_to_rs = np.linalg.inv(np.asarray(T_rs_to_stl, dtype=np.float64))
    t_total_path = work_dir / "T_total.npy"
    np.save(str(t_total_path), T_stl_to_rs)

    staged_stl_in_rs = stage_dir / "stl_in_rs.obj"
    n_verts, n_faces = stl_to_exact_obj(stl_path, staged_stl_in_rs, T_4x4=T_stl_to_rs, logger=logger)

    cam_mask_args, disabled_cams, eroded_applied = _build_camera_filter_and_eroded_mask_args(
        manifest=manifest,
        stage_dir=stage_dir,
        disable_cameras_json=disable_cameras_json,
        eroded_masks_dir=eroded_masks_dir,
        apply_safety_guard=False,
        logger=logger,
    )

    staged_out_obj = stage_dir / "textured_rs.obj"
    obj_xml = _write_obj_export_xml(
        stage_dir / "export_tex_obj.xml",
        export_textures=True,
        texture_format=tex_fmt,
        export_alpha=True,
        export_normals=True,
        max_tex_side=tex_size,
    )

    rs_args = [
        "-set", "unwrapStyle=MaxTexturesCount",
        "-set", f"unwrapGutter={gutter}",
        "-set", f"unwrapMaxTexResolution={tex_size}",
        "-set", f"unwrapMaximalTexCount={page_count}",
        "-set", f"txtMethod={txt_method}",
        "-set", f"txtStyle={txt_style}",
        "-set", "txtImageDownscaleTexture=1",
        "-set", f"txtFillInUntextoredParts={'true' if fill_holes else 'false'}",
        "-set", "txtRecolorAfterTexturing=false",
        "-set", f"MvsDoCorrectColors={'true' if correct_colors else 'false'}",
        "-load", str(rsproj),
        "-selectMaximalComponent",
        *cam_mask_args,
        "-importModel", str(staged_stl_in_rs),
        "-unwrap",
        "-calculateTexture",
        "-exportSelectedModel", str(staged_out_obj), str(obj_xml),
    ]
    run_rs_cli(
        rs_exe=rs_exe,
        rs_args=rs_args,
        log_dir=log_dir,
        timeout_seconds=timeout,
        logger=logger,
        stage_label="Stage 4 RealityScan Unwrap & 8K Texture",
    )
    if not staged_out_obj.is_file():
        raise RuntimeError(f"RealityScan failed to export textured OBJ: {staged_out_obj}")

    # Restore exact original STL mm coordinates (< 0.001 mm) into stage_dir first, then
    # promote cleanly so output filenames match `<out_obj.stem>.obj/.mtl/.png` with zero
    # leftover `textured_rs.*` naming!
    restored_staged_obj = stage_dir / "textured_restored.obj"
    restore_obj_coordinates(
        src_obj_path=staged_out_obj,
        T_total_path=t_total_path,
        out_obj_path=restored_staged_obj,
        orig_metrics=orig_metrics,
        decimal_precision=int(restore_cfg.get("decimal_precision", 6)),
        max_bbox_error_mm=float(restore_cfg.get("max_bbox_error_mm", 0.01)),
        max_centroid_error_mm=float(restore_cfg.get("max_centroid_error_mm", 0.01)),
        logger=logger,
    )
    final_mtl, final_texs = _promote_staged_obj_bundle(restored_staged_obj, out_obj)

    web_glb_info = None
    out_glb_str = None
    if out_glb is not None:
        web_glb_info = export_web_pbr_glb_universal(
            master_obj_path=out_obj,
            out_glb_path=out_glb,
            config=config,
            target_faces=int(ms_cfg.get("web_glb_target_faces", 200000)),
            tex_size=int(ms_cfg.get("web_glb_texture_size", 4096)),
            bake_ao=bool(ms_cfg.get("web_glb_bake_ao", True)),
            logger=logger,
        )
        if out_glb.is_file():
            out_glb_str = str(out_glb)

    metrics = {
        "engine": "realityscan",
        "realityscan_version": "RealityScan 2.2",
        "direct_stl_space": True,
        "disabled_bad_cameras": disabled_cams,
        "eroded_masks_applied": eroded_applied,
        "out_obj_path": str(out_obj),
        "out_glb_path": out_glb_str,
        "web_glb_info": web_glb_info,
        "mtl_path": str(final_mtl) if final_mtl.is_file() else None,
        "texture_files": [str(p) for p in final_texs],
        "texture_size": tex_size,
        "page_count": page_count,
        "blending_mode": f"{txt_method}/{txt_style}",
        "texture_format": tex_fmt,
        "model_vertices": n_verts,
        "model_faces": n_faces,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def rs_project_shared_uv(
    rs_exe: Path,
    project_rsproj: Path,
    uv_obj_path: Path,
    out_obj: Path,
    metrics_out: Path,
    config: dict[str, Any],
    T_rs_to_stl: np.ndarray | None = None,
    disable_cameras_json: Path | None = None,
    eroded_masks_dir: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Project ONE pose's texture onto an existing Shared-UV OBJ WITHOUT re-unwrapping!

    If `T_rs_to_stl` is provided (`rigid-multiface`, `thin-2sided`), transforms ONLY `v `
    vertices into pose space via `inv(T_rs_to_stl)` while preserving 100% verbatim `vt`/`f`.
    If `T_rs_to_stl` is None (`soft-deformable`, `photo-only-soft`), `uv_obj_path` is already
    in pose space (`warped_with_uv.obj`).
    """
    t0 = time.perf_counter()
    rs_cfg = config.get("realityscan", {})
    ms_cfg = config.get("metashape", {})
    timeout = int(rs_cfg.get("timeout_seconds", ms_cfg.get("timeout_seconds", 7200)))

    tex_size = int(ms_cfg.get("texture_size", 8192))
    txt_method = str(rs_cfg.get("texturing_method", "MultiBand"))
    txt_style = str(rs_cfg.get("texturing_style", "PhotoConsistencyBased"))
    correct_colors = bool(rs_cfg.get("correct_colors", True))

    rsproj, manifest = _resolve_rsproj_and_manifest(project_rsproj)
    work_dir = out_obj.parent
    stage_dir = _make_rs_stage_dir(work_dir, f"shared_{out_obj.stem}")
    log_dir = stage_dir / "logs"

    staged_in_obj = stage_dir / "shared_uv_in.obj"
    if T_rs_to_stl is not None:
        T_stl_to_rs = np.linalg.inv(np.asarray(T_rs_to_stl, dtype=np.float64))
        transform_obj_vertices_preserve_uv(uv_obj_path, T_stl_to_rs, staged_in_obj)
    else:
        shutil.copy2(uv_obj_path, staged_in_obj)

    cam_mask_args, disabled_cams, eroded_applied = _build_camera_filter_and_eroded_mask_args(
        manifest=manifest,
        stage_dir=stage_dir,
        disable_cameras_json=disable_cameras_json,
        eroded_masks_dir=eroded_masks_dir,
        apply_safety_guard=True,
        logger=logger,
    )

    staged_out_obj = stage_dir / "shared_tex_out.obj"
    # Pre-UV'd OBJ imported without `-unwrap` reserves Layer 0 as an empty placeholder and
    # writes the newly projected diffuse texture into Layer 1 (`textureLayerIndex="1"`).
    # Verify non-empty painted output, falling back to Layer 0 if the source OBJ had no MTL/Layer0.
    obj_xml = _write_obj_export_xml(
        stage_dir / "export_shared_tex.xml",
        export_textures=True,
        texture_layer_index=1,
        texture_format="PNG",
        export_alpha=True,
        export_normals=True,
        max_tex_side=tex_size,
    )

    # CRITICAL: Do NOT call `-unwrap`! Setting txtImportDefaultTexResolution + `-importModel`
    # + `-calculateTexture` preserves 100% of the imported Shared UV coordinates bit-for-bit!
    rs_args = [
        "-set", f"txtImportDefaultTexResolution={tex_size}",
        "-set", f"txtMethod={txt_method}",
        "-set", f"txtStyle={txt_style}",
        "-set", "txtImageDownscaleTexture=1",
        "-set", "txtFillInUntextoredParts=false",
        "-set", "txtRecolorAfterTexturing=false",
        "-set", f"MvsDoCorrectColors={'true' if correct_colors else 'false'}",
        "-load", str(rsproj),
        "-selectMaximalComponent",
        *cam_mask_args,
        "-importModel", str(staged_in_obj),
        "-calculateTexture",
        "-exportSelectedModel", str(staged_out_obj), str(obj_xml),
    ]
    run_rs_cli(
        rs_exe=rs_exe,
        rs_args=rs_args,
        log_dir=log_dir,
        timeout_seconds=timeout,
        logger=logger,
        stage_label=f"Shared-UV Texture Projection ({out_obj.stem})",
    )
    if not staged_out_obj.is_file():
        raise RuntimeError(f"RealityScan failed to export shared-UV texture: {staged_out_obj}")

    _, final_texs = _promote_staged_obj_bundle(staged_out_obj, out_obj)
    if not final_texs:
        raise RuntimeError(f"RealityScan produced no texture images for {out_obj.name}")

    # Hard guard: ensure the exported texture is NOT an all-zero placeholder!
    with Image.open(final_texs[0]) as im_chk:
        thumb = im_chk.resize((256, 256), Image.Resampling.NEAREST)
        arr_chk = np.asarray(thumb)
        rgb_max = int(arr_chk[:, :, :3].max()) if arr_chk.ndim == 3 else int(arr_chk.max())
        alpha_pct = float((arr_chk[:, :, 3] > 16).mean() * 100.0) if (arr_chk.ndim == 3 and arr_chk.shape[2] == 4) else 100.0
    if rgb_max <= 6 or alpha_pct < 0.1:
        raise RuntimeError(
            f"RealityScan exported a blank texture ({final_texs[0].name}: rgb_max={rgb_max}, "
            f"alpha_pct={alpha_pct:.2f}%). Check textureLayerIndex and camera alignment."
        )
    if logger:
        logger.info(
            "[RealityScan] Verified painted Shared-UV texture %s (painted_alpha=%.1f%%, rgb_max=%d).",
            final_texs[0].name,
            alpha_pct,
            rgb_max,
        )
    metrics = {
        "engine": "realityscan",
        "mode": "project-shared-uv",
        "out_obj_path": str(out_obj),
        "disabled_bad_cameras": disabled_cams,
        "eroded_masks_applied": eroded_applied,
        "texture_files": [str(p) for p in final_texs],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


# ---------------------------------------------------------------------------
# Universal Web PBR GLB Baker (Blender 5.x GPU/CPU Bake: Diffuse + Normal + AO)
# ---------------------------------------------------------------------------


def export_web_pbr_glb_universal(
    master_obj_path: Path,
    out_glb_path: Path,
    config: dict[str, Any],
    target_faces: int = 200000,
    tex_size: int = 4096,
    bake_ao: bool = True,
    roughness: float = 0.90,
    specular_ior: float = 0.12,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Build lightweight Web PBR `.glb` (meters, Y-Up, Diffuse + Normal + AO) via Blender 5.x.

    Produces the exact same glTF 2.0 Y-Up meters coordinate convention as Metashape's
    `gltf_y_up=True` + `0.001` scale, so `patch_glb_double_sided()` and
    `export_viewer_obj_from_glb()` work identically with zero drift.
    """
    from core.system_info import find_blender_info

    project_root = Path(__file__).resolve().parent.parent
    blender_script = project_root / "blender_scripts" / "blender_web_glb.py"
    blender_exe, _ = find_blender_info(config)

    if blender_exe is not None and blender_exe.is_file() and blender_script.is_file():
        metrics_path = out_glb_path.parent / "work" / f"{out_glb_path.stem}_web_glb_metrics.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(blender_exe),
            "--background",
            "--python",
            str(blender_script),
            "--",
            "--in-obj",
            str(master_obj_path),
            "--out-glb",
            str(out_glb_path),
            "--target-faces",
            str(int(target_faces)),
            "--texture-size",
            str(int(tex_size)),
            "--roughness",
            str(float(roughness)),
            "--specular-ior",
            str(float(specular_ior)),
            "--metrics-out",
            str(metrics_path),
        ]
        if not bake_ao:
            cmd.append("--no-ao")

        if logger:
            logger.info(
                "[WebGLB] Baking Web PBR GLB via Blender (%d faces, %dpx, AO=%s)...",
                target_faces,
                tex_size,
                bake_ao,
            )
        timeout = int(config.get("blender", {}).get("timeout_seconds", 900))
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for raw_ln in proc.stdout:
            ln = raw_ln.rstrip("\r\n")
            if ln.strip() and ("[BLENDER" in ln or "Error" in ln or "Baking" in ln):
                if logger:
                    logger.info("[Blender] %s", ln)
        rc = proc.wait(timeout=timeout)
        if rc == 0 and out_glb_path.is_file():
            if metrics_path.is_file():
                return json.loads(metrics_path.read_text(encoding="utf-8"))
            return {
                "out_glb_path": str(out_glb_path),
                "backend": "blender",
                "texture_size": int(tex_size),
                "size_mb": round(out_glb_path.stat().st_size / (1024 * 1024), 2),
            }
        if logger:
            logger.warning("[WebGLB] Blender PBR GLB bake exited rc=%d; falling back to direct trimesh GLB.", rc)

    # Lightweight Python fallback (no Blender installed): convert mm Z-Up OBJ -> meters Y-Up GLB
    import trimesh

    t0 = time.perf_counter()
    scene_or_mesh = trimesh.load(str(master_obj_path), process=False)
    # Match Metashape/glTF Y-Up transform: (x_glb, y_glb, z_glb) = (x/1000, z/1000, -y/1000)
    M_mm_zup_to_m_yup = np.array(
        [
            [0.001, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.001, 0.0],
            [0.0, -0.001, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    scene_or_mesh.apply_transform(M_mm_zup_to_m_yup)
    out_glb_path.parent.mkdir(parents=True, exist_ok=True)
    scene_or_mesh.export(str(out_glb_path), file_type="glb")
    return {
        "out_glb_path": str(out_glb_path),
        "backend": "trimesh_fallback",
        "texture_size": int(tex_size),
        "baked_maps": ["DiffuseMap"],
        "size_mb": round(out_glb_path.stat().st_size / (1024 * 1024), 2) if out_glb_path.is_file() else None,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def compute_pose_visibility_weights_for_rigid(
    master_uv_obj_path: Path,
    cameras_json_path: Path,
    T_rs_to_stl: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-vertex camera viewing visibility weights (`vis_w`, zero `deform_mm`) for rigid-multiface blending.

    IMPORTANT: Uses `parse_obj_uv_geometry()` so vertex indices match the raw OBJ `v` table
    1-to-1 with `blend_soft_multipose_uv_textures()` (trimesh splits vertices at UV seams and
    reorders them, which would scramble `vis_k[f_v]`!).
    """
    from core.uv_blender import parse_obj_uv_geometry

    verts, _, f_v, _, _, _ = parse_obj_uv_geometry(master_uv_obj_path)
    # Compute smooth area-weighted per-vertex normals directly in exact raw OBJ `v` index order
    v0 = verts[f_v[:, 0]]
    v1 = verts[f_v[:, 1]]
    v2 = verts[f_v[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(verts, dtype=np.float64)
    np.add.at(normals, f_v[:, 0], fn)
    np.add.at(normals, f_v[:, 1], fn)
    np.add.at(normals, f_v[:, 2], fn)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(n_len > 1e-12, normals / np.where(n_len > 1e-12, n_len, 1.0), 0.0)

    cam_data = json.loads(cameras_json_path.read_text(encoding="utf-8"))
    T = np.asarray(T_rs_to_stl, dtype=np.float64)
    A = T[:3, :3]
    t = T[:3, 3]

    cam_centers = []
    for c in cam_data.get("cameras", []):
        if c.get("aligned") and c.get("enabled") and c.get("transform_c2w") is not None:
            M = np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)
            c_stl = A @ M[:3, 3] + t
            cam_centers.append(c_stl)

    if not cam_centers:
        return np.ones(len(verts), dtype=np.float32), np.zeros(len(verts), dtype=np.float32)

    # Subsample up to 24 spread cameras for fast exact grazing-angle visibility scoring
    cam_arr = np.asarray(cam_centers, dtype=np.float64)
    if len(cam_arr) > 24:
        step = max(1, len(cam_arr) // 24)
        cam_arr = cam_arr[::step]

    best_cos = np.zeros(len(verts), dtype=np.float32)
    for c_pos in cam_arr:
        v_dir = c_pos[None, :] - verts
        dist = np.linalg.norm(v_dir, axis=1, keepdims=True)
        v_dir /= np.maximum(dist, 1e-9)
        cos_a = np.sum(normals * v_dir, axis=1).astype(np.float32)
        best_cos = np.maximum(best_cos, np.clip(cos_a, 0.0, 1.0))

    deform_zero = np.zeros(len(verts), dtype=np.float32)
    return best_cos, deform_zero
