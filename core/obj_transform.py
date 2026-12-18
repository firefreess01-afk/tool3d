"""Stage 5: Text-level OBJ coordinate restoration back to original STL mm space.

Applies T_inv = T_total^-1 directly to `v ` and `vn ` lines in the textured OBJ
exported from Metashape while preserving 100% of `vt `, `f `, `mtllib `,
`usemtl `, and multi-page `.mtl` + `.png` assets without re-indexing UVs.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np


def _copy_mtl_and_textures(
    src_obj_path: Path,
    out_dir: Path,
    mtl_filenames: list[str],
    logger: logging.Logger | None = None,
) -> dict[str, list[str]]:
    """Copy referenced .mtl files and all texture image files referenced inside them."""
    src_dir = src_obj_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    copied_mtls: list[str] = []
    copied_textures: list[str] = []
    tex_keywords = (
        "map_Kd",
        "map_Ka",
        "map_Ks",
        "map_Ns",
        "map_d",
        "map_bump",
        "map_Bump",
        "bump",
        "disp",
        "decal",
        "norm",
    )

    for mtl_name in mtl_filenames:
        src_mtl = src_dir / mtl_name
        if not src_mtl.exists():
            if logger:
                logger.warning("Referenced MTL file not found: %s", src_mtl)
            continue
        dst_mtl = out_dir / src_mtl.name
        if src_mtl.resolve() != dst_mtl.resolve():
            shutil.copy2(src_mtl, dst_mtl)
        copied_mtls.append(str(dst_mtl))

        with src_mtl.open("r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                parts = stripped.split(None, 1)
                if len(parts) < 2:
                    continue
                key, rest = parts[0], parts[1].strip()
                if key in tex_keywords:
                    # Handle optional flags like `-bm 1.0 filename.png`; file is last token or rest
                    tex_rel = rest
                    src_tex = src_dir / tex_rel
                    if not src_tex.exists():
                        tex_rel = rest.split()[-1]
                        src_tex = src_dir / tex_rel
                    if src_tex.exists():
                        dst_tex = out_dir / src_tex.name
                        if src_tex.resolve() != dst_tex.resolve():
                            shutil.copy2(src_tex, dst_tex)
                        if str(dst_tex) not in copied_textures:
                            copied_textures.append(str(dst_tex))
                    elif logger:
                        logger.warning("Referenced texture not found: %s", src_tex)

    return {"mtl_files": copied_mtls, "texture_files": copied_textures}


def _compute_surface_centroid_from_obj(
    verts: np.ndarray, triangles: list[tuple[int, int, int]]
) -> np.ndarray:
    """Compute area-weighted surface centroid (invariant to UV seam vertex duplication)."""
    if not triangles:
        return verts.mean(axis=0)
    tris = np.asarray(triangles, dtype=np.int64)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    centers = (v0 + v1 + v2) / 3.0
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = float(areas.sum())
    if total_area > 0.0:
        return (centers * areas[:, None]).sum(axis=0) / total_area
    return verts.mean(axis=0)


def restore_obj_coordinates(
    src_obj_path: Path,
    T_total_path: Path | np.ndarray,
    out_obj_path: Path,
    orig_metrics: dict[str, Any] | None = None,
    decimal_precision: int = 6,
    max_bbox_error_mm: float = 0.01,
    max_centroid_error_mm: float = 0.01,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Apply T_inv to `v` and `vn` lines of OBJ while preserving UVs/faces verbatim."""
    src_obj_path = Path(src_obj_path)
    out_obj_path = Path(out_obj_path)
    out_obj_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(T_total_path, np.ndarray):
        T_total = np.asarray(T_total_path, dtype=np.float64)
    else:
        T_total = np.asarray(np.load(str(T_total_path)), dtype=np.float64)

    if T_total.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform matrix, got {T_total.shape}")

    T_inv = np.linalg.inv(T_total)
    R_inv_scaled = T_inv[:3, :3]
    t_inv = T_inv[:3, 3]
    # Normal matrix: (M^-1)^T = (T_inv[:3,:3]^-1)^T = T_total[:3,:3]^T
    N_mat = np.linalg.inv(R_inv_scaled).T

    fmt = f"{{:.{decimal_precision}f}}"

    transformed_verts: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    mtl_filenames: list[str] = []
    vt_count = 0
    vn_count = 0
    face_line_count = 0

    with src_obj_path.open("r", encoding="utf-8", errors="replace") as fin, out_obj_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as fout:
        for line in fin:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) < 4:
                    fout.write(line)
                    continue
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                nx = R_inv_scaled[0, 0] * x + R_inv_scaled[0, 1] * y + R_inv_scaled[0, 2] * z + t_inv[0]
                ny = R_inv_scaled[1, 0] * x + R_inv_scaled[1, 1] * y + R_inv_scaled[1, 2] * z + t_inv[1]
                nz = R_inv_scaled[2, 0] * x + R_inv_scaled[2, 1] * y + R_inv_scaled[2, 2] * z + t_inv[2]
                transformed_verts.append((nx, ny, nz))
                extra = (" " + " ".join(parts[4:])) if len(parts) > 4 else ""
                fout.write(f"v {fmt.format(nx)} {fmt.format(ny)} {fmt.format(nz)}{extra}\n")

            elif line.startswith("vn "):
                parts = line.split()
                if len(parts) < 4:
                    fout.write(line)
                    continue
                vx, vy, vz = float(parts[1]), float(parts[2]), float(parts[3])
                rx = N_mat[0, 0] * vx + N_mat[0, 1] * vy + N_mat[0, 2] * vz
                ry = N_mat[1, 0] * vx + N_mat[1, 1] * vy + N_mat[1, 2] * vz
                rz = N_mat[2, 0] * vx + N_mat[2, 1] * vy + N_mat[2, 2] * vz
                norm = float(np.sqrt(rx * rx + ry * ry + rz * rz))
                if norm > 1e-12:
                    rx, ry, rz = rx / norm, ry / norm, rz / norm
                vn_count += 1
                fout.write(f"vn {fmt.format(rx)} {fmt.format(ry)} {fmt.format(rz)}\n")

            else:
                if line.startswith("vt "):
                    vt_count += 1
                elif line.startswith("f "):
                    face_line_count += 1
                    # Parse vertex indices (1-based or negative) for surface centroid check
                    tokens = line.split()[1:]
                    v_indices: list[int] = []
                    n_verts = len(transformed_verts)
                    for tok in tokens:
                        v_str = tok.split("/")[0]
                        if not v_str:
                            continue
                        idx = int(v_str)
                        v_indices.append(idx - 1 if idx > 0 else n_verts + idx)
                    if len(v_indices) >= 3:
                        for k in range(1, len(v_indices) - 1):
                            triangles.append((v_indices[0], v_indices[k], v_indices[k + 1]))
                elif line.startswith("mtllib "):
                    mtl_name = line[len("mtllib ") :].strip()
                    if mtl_name and mtl_name not in mtl_filenames:
                        mtl_filenames.append(mtl_name)
                fout.write(line)

    if not transformed_verts:
        raise ValueError(f"No vertices (`v `) found in {src_obj_path}")

    assets = _copy_mtl_and_textures(src_obj_path, out_obj_path.parent, mtl_filenames, logger=logger)

    verts_arr = np.asarray(transformed_verts, dtype=np.float64)
    bbox_min = verts_arr.min(axis=0)
    bbox_max = verts_arr.max(axis=0)
    bbox_size = bbox_max - bbox_min
    bbox_center = 0.5 * (bbox_min + bbox_max)
    surface_centroid = _compute_surface_centroid_from_obj(verts_arr, triangles)

    result: dict[str, Any] = {
        "output_obj": str(out_obj_path),
        "mtl_files": assets["mtl_files"],
        "texture_files": assets["texture_files"],
        "vertex_count": int(len(verts_arr)),
        "vt_count": vt_count,
        "vn_count": vn_count,
        "face_count": face_line_count,
        "restored_bbox_min": [float(x) for x in bbox_min],
        "restored_bbox_max": [float(x) for x in bbox_max],
        "restored_bbox_size": [float(x) for x in bbox_size],
        "restored_bbox_center": [float(x) for x in bbox_center],
        "restored_centroid": [float(x) for x in surface_centroid],
    }

    if orig_metrics is not None:
        orig_size = np.asarray(orig_metrics["orig_bbox_size"], dtype=np.float64)
        orig_centroid = np.asarray(orig_metrics["orig_centroid"], dtype=np.float64)
        bbox_size_err = float(np.max(np.abs(bbox_size - orig_size)))
        centroid_err = float(np.linalg.norm(surface_centroid - orig_centroid))

        bbox_center_err = None
        if "orig_bbox_center" in orig_metrics:
            orig_center = np.asarray(orig_metrics["orig_bbox_center"], dtype=np.float64)
            bbox_center_err = float(np.linalg.norm(bbox_center - orig_center))

        passed = (bbox_size_err < max_bbox_error_mm) and (centroid_err < max_centroid_error_mm)
        result["verification"] = {
            "passed": passed,
            "max_bbox_size_error_mm": bbox_size_err,
            "centroid_error_mm": centroid_err,
            "bbox_center_error_mm": bbox_center_err,
            "tolerance_bbox_mm": max_bbox_error_mm,
            "tolerance_centroid_mm": max_centroid_error_mm,
        }

        if logger:
            logger.info(
                "Coordinate restore verification: %s | bbox_err=%.6f mm | centroid_err=%.6f mm",
                "PASS" if passed else "FAIL",
                bbox_size_err,
                centroid_err,
            )

        if not passed:
            raise ValueError(
                f"Coordinate restoration verification FAILED: "
                f"bbox_size_err={bbox_size_err:.6f} mm (limit {max_bbox_error_mm}), "
                f"centroid_err={centroid_err:.6f} mm (limit {max_centroid_error_mm})"
            )

    return result


def verify_direct_obj_against_stl(
    obj_path: Path,
    orig_metrics: dict[str, Any],
    max_bbox_error_mm: float = 0.01,
    max_centroid_error_mm: float = 0.01,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Verify an OBJ exported directly in STL mm space matches original STL within < 0.01 mm."""
    obj_path = Path(obj_path)
    verts: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    vt_count = 0
    vn_count = 0
    face_count = 0

    with obj_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("vt "):
                vt_count += 1
            elif line.startswith("vn "):
                vn_count += 1
            elif line.startswith("f "):
                face_count += 1
                tokens = line.split()[1:]
                v_indices: list[int] = []
                n_v = len(verts)
                for tok in tokens:
                    v_str = tok.split("/")[0]
                    if v_str:
                        idx = int(v_str)
                        v_indices.append(idx - 1 if idx > 0 else n_v + idx)
                if len(v_indices) >= 3:
                    for k in range(1, len(v_indices) - 1):
                        triangles.append((v_indices[0], v_indices[k], v_indices[k + 1]))

    verts_arr = np.asarray(verts, dtype=np.float64)
    bbox_min = verts_arr.min(axis=0)
    bbox_max = verts_arr.max(axis=0)
    bbox_size = bbox_max - bbox_min
    bbox_center = 0.5 * (bbox_min + bbox_max)
    surface_centroid = _compute_surface_centroid_from_obj(verts_arr, triangles)

    orig_size = np.asarray(orig_metrics["orig_bbox_size"], dtype=np.float64)
    orig_centroid = np.asarray(orig_metrics["orig_centroid"], dtype=np.float64)
    orig_center = np.asarray(orig_metrics["orig_bbox_center"], dtype=np.float64)

    bbox_size_err = float(np.max(np.abs(bbox_size - orig_size)))
    centroid_err = float(np.linalg.norm(surface_centroid - orig_centroid))
    bbox_center_err = float(np.linalg.norm(bbox_center - orig_center))
    passed = (bbox_size_err < max_bbox_error_mm) and (centroid_err < max_centroid_error_mm)

    if logger:
        logger.info(
            "Direct STL-space OBJ verification: %s | bbox_err=%.6f mm | centroid_err=%.6f mm | "
            "center_err=%.6f mm",
            "PASS" if passed else "FAIL",
            bbox_size_err,
            centroid_err,
            bbox_center_err,
        )

    if not passed:
        raise ValueError(
            f"Direct STL-space verification FAILED: bbox_err={bbox_size_err:.6f} mm, "
            f"centroid_err={centroid_err:.6f} mm"
        )

    stem = obj_path.stem
    tex_files = sorted(
        str(p)
        for p in obj_path.parent.glob(f"{stem}*")
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    )
    mtl_path = obj_path.with_suffix(".mtl")

    return {
        "output_obj": str(obj_path),
        "mtl_files": [str(mtl_path)] if mtl_path.exists() else [],
        "texture_files": tex_files,
        "vertex_count": int(len(verts_arr)),
        "vt_count": vt_count,
        "vn_count": vn_count,
        "face_count": face_count,
        "restored_bbox_min": [float(x) for x in bbox_min],
        "restored_bbox_max": [float(x) for x in bbox_max],
        "restored_bbox_size": [float(x) for x in bbox_size],
        "restored_bbox_center": [float(x) for x in bbox_center],
        "restored_centroid": [float(x) for x in surface_centroid],
        "verification": {
            "passed": passed,
            "max_bbox_size_error_mm": bbox_size_err,
            "centroid_error_mm": centroid_err,
            "bbox_center_error_mm": bbox_center_err,
            "tolerance_bbox_mm": max_bbox_error_mm,
            "tolerance_centroid_mm": max_centroid_error_mm,
        },
    }
