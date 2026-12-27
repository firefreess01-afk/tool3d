"""Unit tests for the Batch-Ready Blender Polish Workspace & 1-Click Re-Export module."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from core.blender_polish import discover_artifact_bundle, write_reexport_bat
from main import build_parser


def _make_dummy_output(root: Path, art_id: str = "PILLOW1") -> Path:
    out_dir = root / f"output_{art_id}"
    out_dir.mkdir(parents=True)
    (out_dir / f"{art_id}_textured.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n", encoding="utf-8")
    Image.fromarray(np.full((64, 64, 4), [200, 180, 160, 255], dtype=np.uint8), mode="RGBA").save(
        out_dir / f"{art_id}_textured.png"
    )
    for idx, col in [(1, [220, 50, 50, 255]), (2, [50, 50, 220, 255])]:
        pdir = out_dir / "work" / f"pose_{idx}"
        pdir.mkdir(parents=True)
        Image.fromarray(np.full((64, 64, 4), col, dtype=np.uint8), mode="RGBA").save(pdir / f"tex_pose_{idx}.png")
    return out_dir


def test_discover_artifact_bundle_finds_master_and_pose_clone_slots(tmp_path: Path) -> None:
    out_dir = _make_dummy_output(tmp_path, "3D3")
    bundle = discover_artifact_bundle(out_dir)
    assert bundle["artifact_id"] == "3D3"
    assert bundle["master_obj"].name == "3D3_textured.obj"
    assert bundle["master_png"].name == "3D3_textured.png"
    assert len(bundle["pose_textures"]) == 2
    assert bundle["pose_textures"][0][0] == "02_Pose1_Top"
    assert bundle["pose_textures"][1][0] == "03_Pose2_Bottom"


def test_write_reexport_bat_contains_reexport_cli(tmp_path: Path) -> None:
    out_dir = _make_dummy_output(tmp_path, "3D3")
    bat = write_reexport_bat(out_dir, "3D3")
    assert bat.is_file()
    txt = bat.read_text(encoding="utf-8")
    assert "-m core.blender_polish reexport" in txt
    assert "%~dp0" in txt
    assert str(out_dir) not in txt  # portable across machines (no hardcoded local path)


def test_cli_flags_export_blend_polish() -> None:
    parser = build_parser()
    a1 = parser.parse_args(["--export-blend-polish", "--stl", "a.stl", "--photos", "p", "--out", "o"])
    assert a1.export_blend_polish is True
    assert a1.no_blend_polish is False

    a2 = parser.parse_args(["--no-blend-polish", "--stl", "a.stl", "--photos", "p", "--out", "o"])
    assert a2.export_blend_polish is False
    assert a2.no_blend_polish is True


def test_reexport_keeps_glb_material_of_the_run() -> None:
    from core.blender_polish import glb_material_kwargs

    k = glb_material_kwargs({"web_glb_roughness": 1.0, "web_glb_specular": 0.0}, "rigid-multiface")
    assert (k["roughness"], k["specular_ior"]) == (1.0, 0.0)
    k = glb_material_kwargs({"web_glb_roughness": None, "web_glb_metallic": 0.6, "web_glb_metal_mask": True}, "photo-only-rigid")
    assert (k["roughness"], k["specular_ior"], k["metallic"], k["metal_mask"]) == (0.75, 0.25, 0.6, True)
    assert glb_material_kwargs({}, None)["roughness"] == 0.90


def test_reexport_reads_look_from_delivered_glb(tmp_path: Path) -> None:
    import json
    import struct

    from core.blender_polish import glb_look

    def write(material: dict) -> Path:
        doc = {"materials": [material], "accessors": [{"count": 30}], "meshes": [{"primitives": [{"indices": 0}]}]}
        body = json.dumps(doc).encode()
        p = tmp_path / "a.glb"
        p.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(body)) + struct.pack("<I4s", len(body), b"JSON") + body)
        return p

    look = glb_look(write({"pbrMetallicRoughness": {"roughnessFactor": 0.96, "metallicFactor": 0}, "normalTexture": {},
                           "extensions": {"KHR_materials_specular": {"specularFactor": 0.06}}}))
    assert look == {"target_faces": 10, "bake_ao": False, "bake_normal": True, "specular_ior": 0.03,
                    "roughness": 0.96, "metallic": 0.0, "metal_mask": False}
    masked = glb_look(write({"pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 0}}}))
    assert "roughness" not in masked and "metal_mask" not in masked
    assert glb_look(tmp_path / "khong_co.glb") == {}


def test_stale_canvas_is_detected(tmp_path: Path) -> None:
    import os

    from core.blender_polish import canvas_is_stale

    canvas, master = tmp_path / "c.png", tmp_path / "m.png"
    canvas.write_bytes(b"old")
    master.write_bytes(b"new")
    os.utime(canvas, (100, 100))
    os.utime(master, (200, 200))
    assert canvas_is_stale(canvas, master)
    os.utime(canvas, (300, 300))  # painted after the last delivery
    assert not canvas_is_stale(canvas, master)
    master.write_bytes(b"old")
    os.utime(canvas, (100, 100))
    assert not canvas_is_stale(canvas, master)
