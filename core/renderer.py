"""Headless 6-view offscreen renderer using Open3D Filament/Vulkan + Pillow grid composer."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont


VIEW_SPECS: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = [
    ("FRONT", (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    ("BACK", (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    ("LEFT", (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("RIGHT", (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("TOP", (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    ("BOTTOM", (0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
]


def _compose_6view_grid(
    panels: list[tuple[str, Image.Image]],
    title: str,
    subtitle: str,
) -> Image.Image:
    w, h = panels[0][1].size
    header_h = 54
    label_h = 26
    pad = 8

    grid_w = 3 * w + 4 * pad
    grid_h = header_h + 2 * (h + label_h) + 3 * pad
    canvas = Image.new("RGB", (grid_w, grid_h), (24, 26, 32))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text((pad + 4, 8), title, fill=(245, 245, 245), font=font)
    draw.text((pad + 4, 28), subtitle, fill=(185, 195, 210), font=font)

    for idx, (label, img) in enumerate(panels):
        row = idx // 3
        col = idx % 3
        x0 = pad + col * (w + pad)
        y0 = header_h + pad + row * (h + label_h + pad)
        draw.rectangle([x0, y0, x0 + w, y0 + label_h], fill=(40, 44, 54))
        draw.text((x0 + 8, y0 + 6), label, fill=(235, 240, 250), font=font)
        canvas.paste(img, (x0, y0 + label_h))

    return canvas


def _safe_render_rgb(
    renderer: o3d.visualization.rendering.OffscreenRenderer, max_attempts: int = 4
) -> np.ndarray:
    """Guard against Open3D 0.20 Vulkan returning an unflushed all-black frame on camera move."""
    arr = np.empty((1, 1, 3), dtype=np.uint8)
    for _ in range(max_attempts):
        o3d_img = renderer.render_to_image()
        arr = np.array(o3d_img, copy=True)
        if int(arr.max()) > 5:
            return arr
    return arr


def _render_scene_6views(
    renderer: o3d.visualization.rendering.OffscreenRenderer,
    center: np.ndarray,
    radius: float,
    width: int,
    height: int,
) -> list[tuple[str, Image.Image]]:
    distance = max(radius * 2.5, 1e-3)
    fov = 45.0
    near_plane = max(radius * 0.05, 1e-4)
    far_plane = max(radius * 12.0, 10.0)
    aspect = float(width) / float(max(1, height))

    panels: list[tuple[str, Image.Image]] = []
    for label, direction, up in VIEW_SPECS:
        dir_vec = np.asarray(direction, dtype=np.float64)
        dir_vec /= np.linalg.norm(dir_vec)
        eye = center + dir_vec * distance
        renderer.scene.camera.set_projection(
            fov,
            aspect,
            near_plane,
            far_plane,
            o3d.visualization.rendering.Camera.FovType.Vertical,
        )
        renderer.scene.camera.look_at(center.tolist(), eye.tolist(), list(up))
        # Flush Vulkan swapchain frame cleanly
        _ = renderer.render_to_image()
        arr = _safe_render_rgb(renderer)
        pil_img = Image.fromarray(arr)
        panels.append((label, pil_img))
    return panels


def render_registration_overlay(
    aligned_stl_path: Path,
    rough_mesh_path: Path,
    out_png_path: Path,
    width: int = 640,
    height: int = 480,
    fitness: float | None = None,
    rmse_ratio: float | None = None,
    logger: logging.Logger | None = None,
) -> Path:
    """Render 6-view overlay of aligned STL (semi-transparent red) on rough mesh (blue)."""
    aligned_mesh = o3d.io.read_triangle_mesh(str(aligned_stl_path))
    rough_mesh = o3d.io.read_triangle_mesh(str(rough_mesh_path))
    if not aligned_mesh.has_vertex_normals():
        aligned_mesh.compute_vertex_normals()
    if not rough_mesh.has_vertex_normals():
        rough_mesh.compute_vertex_normals()

    bbox = aligned_mesh.get_axis_aligned_bounding_box()
    rough_bbox = rough_mesh.get_axis_aligned_bounding_box()
    min_b = np.minimum(bbox.get_min_bound(), rough_bbox.get_min_bound())
    max_b = np.maximum(bbox.get_max_bound(), rough_bbox.get_max_bound())
    center = 0.5 * (min_b + max_b)
    radius = 0.5 * float(np.linalg.norm(max_b - min_b))

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([0.12, 0.13, 0.16, 1.0])
    renderer.scene.scene.set_sun_light([0.5, 0.5, -1.0], [1.0, 1.0, 1.0], 75000.0)
    renderer.scene.scene.enable_sun_light(True)
    renderer.scene.scene.enable_indirect_light(True)

    mat_rough = o3d.visualization.rendering.MaterialRecord()
    mat_rough.shader = "defaultLit"
    mat_rough.base_color = [0.22, 0.52, 0.92, 1.0]
    mat_rough.base_roughness = 0.65

    mat_stl = o3d.visualization.rendering.MaterialRecord()
    mat_stl.shader = "defaultLitTransparency"
    mat_stl.base_color = [0.95, 0.22, 0.18, 0.58]
    mat_stl.base_roughness = 0.45

    renderer.scene.add_geometry("rough_mesh", rough_mesh, mat_rough)
    renderer.scene.add_geometry("aligned_stl", aligned_mesh, mat_stl)

    panels = _render_scene_6views(renderer, center=center, radius=radius, width=width, height=height)

    metrics_str = ""
    if fitness is not None and rmse_ratio is not None:
        metrics_str = f" | fitness={fitness:.4f} | rmse_ratio={rmse_ratio:.5f}"

    grid = _compose_6view_grid(
        panels,
        title=f"Registration QA Overlay{metrics_str}",
        subtitle="RED (semi-transparent) = Aligned Standard STL   |   BLUE = Metashape Rough Mesh",
    )
    out_png_path = Path(out_png_path)
    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(str(out_png_path))

    if logger:
        logger.info("Saved 6-view registration overlay: %s", out_png_path)
    return out_png_path


def render_tiepoints_overlay(
    stl_path: Path,
    aligned_tiepoints_ply: Path,
    out_png_path: Path,
    width: int = 640,
    height: int = 480,
    fitness: float | None = None,
    median_err_mm: float | None = None,
    mean_iou: float | None = None,
    logger: logging.Logger | None = None,
) -> Path:
    """Render 6-view overlay of Standard STL (semi-transparent red) and aligned Tie Points (blue)."""
    stl_mesh = o3d.io.read_triangle_mesh(str(stl_path))
    if not stl_mesh.has_vertex_normals():
        stl_mesh.compute_vertex_normals()
    tp_pcd = o3d.io.read_point_cloud(str(aligned_tiepoints_ply))
    tp_pcd.paint_uniform_color([0.18, 0.58, 0.98])

    bbox = stl_mesh.get_axis_aligned_bounding_box()
    min_b = np.asarray(bbox.get_min_bound(), dtype=np.float64)
    max_b = np.asarray(bbox.get_max_bound(), dtype=np.float64)
    center = 0.5 * (min_b + max_b)
    radius = 0.5 * float(np.linalg.norm(max_b - min_b))

    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([0.12, 0.13, 0.16, 1.0])
    renderer.scene.scene.set_sun_light([0.5, 0.5, -1.0], [1.0, 1.0, 1.0], 75000.0)
    renderer.scene.scene.enable_sun_light(True)
    renderer.scene.scene.enable_indirect_light(True)

    mat_stl = o3d.visualization.rendering.MaterialRecord()
    mat_stl.shader = "defaultLitTransparency"
    mat_stl.base_color = [0.95, 0.24, 0.20, 0.62]
    mat_stl.base_roughness = 0.50

    mat_pts = o3d.visualization.rendering.MaterialRecord()
    mat_pts.shader = "defaultUnlit"
    mat_pts.point_size = 2.5

    renderer.scene.add_geometry("stl_mesh", stl_mesh, mat_stl)
    renderer.scene.add_geometry("tie_points", tp_pcd, mat_pts)

    panels = _render_scene_6views(renderer, center=center, radius=radius, width=width, height=height)

    parts = []
    if fitness is not None:
        parts.append(f"fitness={fitness:.4f}")
    if median_err_mm is not None:
        parts.append(f"med_err={median_err_mm:.3f}mm")
    if mean_iou is not None:
        parts.append(f"IoU={mean_iou:.4f}")
    metrics_str = (" | " + " | ".join(parts)) if parts else ""

    grid = _compose_6view_grid(
        panels,
        title=f"Tie-Points -> Standard STL QA Overlay{metrics_str}",
        subtitle="RED = Standard STL (mm)   |   BLUE DOTS = Metashape Tie Points (ICP Aligned)",
    )
    out_png_path = Path(out_png_path)
    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(str(out_png_path))

    if logger:
        logger.info("Saved 6-view tie-points overlay: %s", out_png_path)
    return out_png_path


def render_textured_check(
    textured_obj_path: Path,
    out_png_path: Path,
    width: int = 640,
    height: int = 480,
    logger: logging.Logger | None = None,
) -> Path:
    """Render 6-view inspection grid of the textured OBJ model."""
    textured_obj_path = Path(textured_obj_path)
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([0.14, 0.15, 0.18, 1.0])
    renderer.scene.scene.set_sun_light([0.5, 0.5, -1.0], [1.0, 1.0, 1.0], 70000.0)
    renderer.scene.scene.enable_sun_light(True)
    renderer.scene.scene.enable_indirect_light(True)

    loaded_as_model = False
    try:
        model = o3d.io.read_triangle_model(str(textured_obj_path))
        if model is not None and len(model.meshes) > 0:
            renderer.scene.add_model("textured_model", model)
            bbox = renderer.scene.bounding_box
            loaded_as_model = True
    except Exception:
        loaded_as_model = False

    if not loaded_as_model:
        mesh = o3d.io.read_triangle_mesh(str(textured_obj_path), enable_post_processing=True)
        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultLit"
        renderer.scene.add_geometry("textured_mesh", mesh, mat)
        bbox = mesh.get_axis_aligned_bounding_box()

    min_b = np.asarray(bbox.get_min_bound(), dtype=np.float64)
    max_b = np.asarray(bbox.get_max_bound(), dtype=np.float64)
    center = 0.5 * (min_b + max_b)
    radius = 0.5 * float(np.linalg.norm(max_b - min_b))

    panels = _render_scene_6views(renderer, center=center, radius=radius, width=width, height=height)
    grid = _compose_6view_grid(
        panels,
        title="Textured Model QA Check (6 Views)",
        subtitle=f"Source: {textured_obj_path.name}",
    )
    out_png_path = Path(out_png_path)
    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(str(out_png_path))

    if logger:
        logger.info("Saved 6-view textured model QA grid: %s", out_png_path)
    return out_png_path
