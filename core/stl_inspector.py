"""Stage 1 (Read-only): Inspect standard/pre-cleaned STL and record reference mm metrics.

Because the input STL is already clean and geometrically accurate, this module
NEVER modifies, decimates, or re-meshes the STL. It only extracts float64
bounding-box and surface-centroid metrics for Stage 5 coordinate-restoration
verification (< 0.01 mm).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


def compute_mesh_metrics(mesh: trimesh.Trimesh) -> dict[str, Any]:
    """Compute UV-seam-invariant float64 geometric metrics for a triangle mesh."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        raise ValueError("Input mesh contains no vertices or faces.")

    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    bbox_size = bbox_max - bbox_min
    bbox_center = 0.5 * (bbox_min + bbox_max)
    bbox_diag = float(np.linalg.norm(bbox_size))

    # Area-weighted triangle centroid (invariant to vertex duplication along UV seams)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    tri_centers = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    tri_areas = 0.5 * np.linalg.norm(cross, axis=1)
    total_area = float(tri_areas.sum())
    if total_area > 0.0:
        surface_centroid = (tri_centers * tri_areas[:, None]).sum(axis=0) / total_area
    else:
        surface_centroid = verts.mean(axis=0)

    return {
        "vertex_count": int(len(verts)),
        "face_count": int(len(faces)),
        "is_watertight": bool(mesh.is_watertight),
        "orig_bbox_min": [float(x) for x in bbox_min],
        "orig_bbox_max": [float(x) for x in bbox_max],
        "orig_bbox_size": [float(x) for x in bbox_size],
        "orig_bbox_center": [float(x) for x in bbox_center],
        "orig_bbox_diag": bbox_diag,
        "orig_centroid": [float(x) for x in surface_centroid],
        "surface_area_mm2": total_area,
    }


def load_trimesh(path: Path) -> trimesh.Trimesh:
    """Load an STL/OBJ/PLY file as a single Trimesh without modifying geometry."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Mesh file not found: {path}")

    loaded = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise ValueError(f"Scene contains no triangle meshes: {path}")
        loaded = trimesh.util.concatenate(geoms)
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"Unsupported mesh type loaded from {path}: {type(loaded)}")
    return loaded


def inspect_stl(stl_path: Path, logger: logging.Logger | None = None) -> dict[str, Any]:
    """Read-only inspection of the standard input STL."""
    stl_path = Path(stl_path)
    mesh = load_trimesh(stl_path)
    metrics = compute_mesh_metrics(mesh)

    # Non-destructive check for inverted winding on closed meshes
    if mesh.is_watertight and float(mesh.volume) < 0.0:
        metrics["winding_warning"] = "Mesh volume is negative (normals may point inward)."
        if logger:
            logger.warning(
                "Input STL appears to have inward-pointing normals (negative volume). "
                "Proceeding without modifying geometry as requested."
            )

    if logger:
        size = metrics["orig_bbox_size"]
        logger.info(
            "Inspected standard STL: %s | verts=%d faces=%d | bbox=(%.3f, %.3f, %.3f) mm",
            stl_path.name,
            metrics["vertex_count"],
            metrics["face_count"],
            size[0],
            size[1],
            size[2],
        )

    return metrics
