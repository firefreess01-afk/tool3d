"""Live Blender 5.x integration tests for Stage 6: Post-Build Feedback Fixer.

Tests REAL Blender 5.1/5.3 headless execution (`blender --background --python ...`)
combined with Detail-Preserving UV Texture Inpainting on both target museum scenarios:
  1. Smoothing a 3.5 mm fishing-line indentation crease on a textured handbag strap
     (preserving 0.000 mm drift on untouched vertices + erasing crease shadow on texture).
  2. Removing an 8 mm protruding auxiliary pin on a flat textile/card
     (deleting pin spike + filling hole flush + erasing silver pin spot on texture + Draco WebP GLB).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from core.feedback_fixer import find_blender, parse_feedback_prompt, run_feedback_fix


def _create_textured_grid_obj(
    out_obj: Path,
    nx: int,
    ny: int,
    width_mm: float,
    height_mm: float,
    z_fn,
    tex_rgb: np.ndarray,
) -> Path:
    """Create a clean subdivided planar mesh OBJ with exact [0,1]x[0,1] UV + MTL + PNG."""
    xs = np.linspace(-width_mm / 2.0, width_mm / 2.0, nx)
    ys = np.linspace(-height_mm / 2.0, height_mm / 2.0, ny)
    verts = []
    uvs = []
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            z = float(z_fn(x, y))
            verts.append((x, y, z))
            u = i / float(nx - 1)
            v = 1.0 - (j / float(ny - 1))
            uvs.append((u, v))

    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i + 1
            b = a + 1
            c = a + nx + 1
            d = a + nx
            faces.append((a, b, c))
            faces.append((a, c, d))

    out_obj.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = out_obj.with_suffix(".mtl")
    tex_path = out_obj.with_suffix(".png")
    Image.fromarray(tex_rgb.astype(np.uint8), mode="RGB").save(tex_path)
    mtl_path.write_text(
        f"newmtl mat0\nKa 1 1 1\nKd 1 1 1\nmap_Kd {tex_path.name}\n",
        encoding="utf-8",
    )

    with out_obj.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"mtllib {mtl_path.name}\n")
        f.write("usemtl mat0\n")
        for x, y, z in verts:
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            f.write(f"vt {u:.6f} {v:.6f}\n")
        for a, b, c in faces:
            f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    return out_obj


def test_prompt_parser_vietnamese_intents() -> None:
    p1 = parse_feedback_prompt("Làm mềm vết hằn dây cước bán kính 9mm", [[0, 0, 0], [10, 0, 0]])
    assert p1["parsed_action"] == "smooth_crease"
    assert p1["stroke_mode"] is True
    assert p1["operations"][0]["radius_mm"] == 9.0

    p2 = parse_feedback_prompt("Xóa 2 đầu kim ghim cố định 4.5 mm", [[5, 5, 1], [-5, 5, 1]])
    assert p2["parsed_action"] == "remove_pin"
    assert p2["stroke_mode"] is False
    assert len(p2["operations"]) == 2
    assert p2["operations"][0]["radius_mm"] == 4.5

    p3 = parse_feedback_prompt("Chỉ vá màu vết bóng trên texture, giữ nguyên lưới 3D", [[0, 0, 0]])
    assert p3["parsed_action"] == "inpaint_texture_only"


@pytest.mark.skipif(find_blender() is None, reason="Blender 5.x not installed on machine")
def test_blender_smooth_fishing_line_crease(tmp_path: Path) -> None:
    """Scenario 1: Smooth a 3.5 mm deep fishing-line crease on a bag strap + erase crease shadow."""
    # Textured strap 120mm (Y) x 40mm (X) with a sharp V-shaped crease along y = 0
    tex = np.full((256, 256, 3), [150, 95, 60], dtype=np.uint8)
    # Add fine leather grain + dark shadow strip along the crease (rows 124..132)
    rng = np.random.default_rng(11)
    tex = np.clip(tex.astype(np.int16) + rng.integers(-6, 7, size=tex.shape), 0, 255).astype(np.uint8)
    tex[124:132, :] = [20, 15, 12]

    def strap_z(x: float, y: float) -> float:
        # 3.5 mm sharp fishing-line groove across the strap at y = 0
        return -3.5 * np.exp(-0.5 * (y / 1.8) ** 2)

    in_obj = _create_textured_grid_obj(
        tmp_path / "strap_before.obj",
        nx=41,
        ny=81,
        width_mm=40.0,
        height_mm=120.0,
        z_fn=strap_z,
        tex_rgb=tex,
    )

    out_dir = tmp_path / "strap_fixed"
    report = run_feedback_fix(
        input_obj=in_obj,
        prompt="Làm mềm vết hằn do buộc dây cước mạnh bán kính 10mm",
        out_dir=out_dir,
        config={"blender": {"inpaint_dilate_px": 3}},
        points_3d=[[-18.0, 0.0, -3.0], [18.0, 0.0, -3.0]],
        stroke_mode=True,
        export_glb=True,
        draco_glb=True,
        render_preview=True,
    )

    fixed_obj = Path(report["outputs"]["fixed_obj"])
    fixed_glb = Path(report["outputs"]["fixed_glb"])
    assert fixed_obj.exists()
    assert fixed_glb.exists() and fixed_glb.stat().st_size > 1000
    assert Path(report["outputs"]["before_vs_after_png"]).exists()

    # Check geometry: crease depth at y=0 must be significantly reduced while far ends stay 0.000 mm untouched!
    m_before = trimesh.load(str(in_obj), force="mesh", process=False)
    m_after = trimesh.load(str(fixed_obj), force="mesh", process=False)
    v_b = np.asarray(m_before.vertices, dtype=np.float64)
    v_a = np.asarray(m_after.vertices, dtype=np.float64)

    crease_before = abs(float(v_b[:, 2].min()))
    crease_after = abs(float(v_a[:, 2].min()))
    assert crease_after < crease_before * 0.65, f"Crease not smoothed enough: {crease_before:.2f} -> {crease_after:.2f} mm"

    # Untouched region (|y| > 20 mm) must have ZERO coordinate drift (< 0.001 mm)!
    far_b = v_b[np.abs(v_b[:, 1]) > 20.0]
    far_a = v_a[np.abs(v_a[:, 1]) > 20.0]
    assert np.allclose(far_a.min(axis=0), far_b.min(axis=0), atol=0.001)
    assert np.allclose(far_a.max(axis=0), far_b.max(axis=0), atol=0.001)

    # Check texture: dark crease shadow at center row 128 must be repaired back close to warm leather [150,95,60]
    fixed_tex_path = Path(report["inpaint_metrics"]["inpainted_files"][0]["texture"])
    fixed_tex = np.asarray(Image.open(fixed_tex_path).convert("RGB"))
    center_mean_r = float(fixed_tex[126:130, 80:176, 0].mean())
    assert center_mean_r > 120.0, f"Dark crease shadow was not inpainted: mean R={center_mean_r}"


@pytest.mark.skipif(find_blender() is None, reason="Blender 5.x not installed on machine")
def test_blender_remove_auxiliary_pin(tmp_path: Path) -> None:
    """Scenario 2: Delete an 8 mm protruding pin on flat textile + fill hole + inpaint silver pin spot."""
    tex = np.full((256, 256, 3), [130, 85, 55], dtype=np.uint8)
    # Bright silver pin head spot right in the center (120..136)
    tex[120:136, 120:136] = [235, 235, 240]

    def cloth_with_pin_z(x: float, y: float) -> float:
        r = float(np.hypot(x, y))
        return 8.0 * np.exp(-0.5 * (r / 1.8) ** 2) if r < 6.0 else 0.0

    in_obj = _create_textured_grid_obj(
        tmp_path / "cloth_with_pin.obj",
        nx=51,
        ny=51,
        width_mm=100.0,
        height_mm=100.0,
        z_fn=cloth_with_pin_z,
        tex_rgb=tex,
    )

    out_dir = tmp_path / "cloth_pin_removed"
    report = run_feedback_fix(
        input_obj=in_obj,
        prompt="Xóa kim ghim cố định bán kính 6mm",
        out_dir=out_dir,
        config={"blender": {"inpaint_dilate_px": 5}},
        points_3d=[[0.0, 0.0, 2.0]],
        export_glb=True,
        draco_glb=True,
        render_preview=True,
    )

    fixed_obj = Path(report["outputs"]["fixed_obj"])
    assert fixed_obj.exists()
    assert Path(report["outputs"]["fixed_glb"]).exists()

    op_info = report["blender_metrics"]["operations"][0]
    assert op_info["deleted_faces"] > 0
    assert op_info["filled_faces"] > 0

    # Pin spike (+8.0 mm) must be completely gone (flush near z=0)!
    m_after = trimesh.load(str(fixed_obj), force="mesh", process=False)
    z_max_after = float(np.asarray(m_after.vertices, dtype=np.float64)[:, 2].max())
    assert z_max_after < 1.0, f"Pin spike was not removed cleanly: z_max={z_max_after:.3f} mm"

    # Silver pin spot [235,235,240] on texture must be inpainted close to brown cloth [130,85,55]!
    fixed_tex_path = Path(report["inpaint_metrics"]["inpainted_files"][0]["texture"])
    fixed_tex = np.asarray(Image.open(fixed_tex_path).convert("RGB"))
    center_b = float(fixed_tex[124:132, 124:132, 2].mean())
    assert center_b < 110.0, f"Silver pin spot was not inpainted: mean B={center_b}"
