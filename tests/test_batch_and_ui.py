"""Unit tests for Industrial Batch Auto-Classifier (`core/batch_manager.py`) and Control Panel UI (`app_ui.py`)."""

from __future__ import annotations

import json
import struct
import threading
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from app_ui import create_server
from core.batch_manager import fast_stl_stats, scan_artifact_folder, scan_batch_root
from core.obj_view_export import export_viewer_obj_from_glb, patch_glb_double_sided


def _write_binary_stl_box(path: Path, size_xyz: tuple[float, float, float]) -> None:
    """Write a valid minimal binary STL box of dimensions (dx, dy, dz)."""
    dx, dy, dz = size_xyz
    verts = np.array(
        [
            [0, 0, 0],
            [dx, 0, 0],
            [dx, dy, 0],
            [0, dy, 0],
            [0, 0, dz],
            [dx, 0, dz],
            [dx, dy, dz],
            [0, dy, dz],
        ],
        dtype=np.float32,
    )
    tris = [
        (0, 1, 2), (0, 2, 3),
        (4, 6, 5), (4, 7, 6),
        (0, 4, 5), (0, 5, 1),
        (2, 6, 7), (2, 7, 3),
        (0, 3, 7), (0, 7, 4),
        (1, 5, 6), (1, 6, 2),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"unit-test-stl".ljust(80, b"\x00"))
        f.write(struct.pack("<I", len(tris)))
        for i0, i1, i2 in tris:
            f.write(struct.pack("<3f", 0.0, 0.0, 1.0))
            for idx in (i0, i1, i2):
                f.write(struct.pack("<3f", *verts[idx]))
            f.write(struct.pack("<H", 0))


def _write_dummy_photo_and_mask(photo_path: Path, mask_path: Path) -> None:
    photo_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (120, 90), (210, 200, 190)).save(photo_path)
    msk = Image.new("L", (120, 90), 0)
    arr = np.zeros((90, 120), dtype=np.uint8)
    arr[15:75, 20:100] = 255
    Image.fromarray(arr, mode="L").save(mask_path)


def test_fast_stl_stats_and_auto_classify_modes(tmp_path: Path) -> None:
    # 1. Thin 2-sided embroidery (thickness ratio = 6 / 300 = 0.02 < 0.08) with plural masks/
    thin_dir = tmp_path / "EMB_01"
    _write_binary_stl_box(thin_dir / "scan3d" / "emb.stl", (260.0, 300.0, 6.0))
    _write_dummy_photo_and_mask(thin_dir / "jpg" / "mat-tren" / "01.jpg", thin_dir / "masks" / "mat-tren" / "01.png")
    _write_dummy_photo_and_mask(thin_dir / "jpg" / "mat-duoi" / "02.jpg", thin_dir / "masks" / "mat-duoi" / "02.png")

    faces, sz = fast_stl_stats(thin_dir / "scan3d" / "emb.stl")
    assert faces == 12
    assert sz == [260.0, 300.0, 6.0]

    s_thin = scan_artifact_folder(thin_dir)
    assert s_thin.valid
    assert s_thin.recommended_mode == "thin-2sided"
    assert len(s_thin.poses) == 2
    assert s_thin.poses[0].name == "mat-tren"
    assert s_thin.poses[1].name == "mat-duoi"
    assert s_thin.has_masks is True

    # 2. Soft 2-sided handbag (thick 3D + 2 poses)
    bag_dir = tmp_path / "BAG_02"
    _write_binary_stl_box(bag_dir / "scan3d" / "bag.stl", (350.0, 400.0, 500.0))
    _write_dummy_photo_and_mask(bag_dir / "jpg" / "mat-tren" / "a.jpg", bag_dir / "mask" / "mat-tren" / "a.png")
    _write_dummy_photo_and_mask(bag_dir / "jpg" / "mat-duoi" / "b.jpg", bag_dir / "mask" / "mat-duoi" / "b.png")
    s_bag = scan_artifact_folder(bag_dir)
    assert s_bag.valid
    assert s_bag.recommended_mode == "soft-deformable"

    # 3. Single-pose rigid artifact
    rigid_dir = tmp_path / "VASE_03"
    _write_binary_stl_box(rigid_dir / "scan3d" / "vase.stl", (180.0, 180.0, 260.0))
    _write_dummy_photo_and_mask(rigid_dir / "jpg" / "v1.jpg", rigid_dir / "mask" / "v1.png")
    s_rigid = scan_artifact_folder(rigid_dir)
    assert s_rigid.valid
    assert s_rigid.recommended_mode == "rigid"

    # 4. Batch root scan discovers all 3
    all_scans = scan_batch_root(tmp_path)
    assert {s.artifact_id for s in all_scans} == {"BAG_02", "EMB_01", "VASE_03"}


def test_control_panel_http_api(tmp_path: Path) -> None:
    server = create_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "stl-tex-harness Studio" in html and 'id="tab-single"' in html

        with urllib.request.urlopen(base + "/api/system") as resp:
            sys_info = json.loads(resp.read().decode("utf-8"))
            assert "metashape_ok" in sys_info
            assert "blender_ok" in sys_info
            assert "gpu_ok" in sys_info
            assert isinstance(sys_info["gpus"], list)
            assert sys_info["cpu"]["logical_cores"] >= 1
            assert sys_info["memory"]["total_gb"] > 0
            assert "hardware_profile" in sys_info

        with urllib.request.urlopen(base + "/api/job/status") as resp:
            st = json.loads(resp.read().decode("utf-8"))
            assert st["status"] in {"idle", "running", "done", "failed", "stopped"}

        with urllib.request.urlopen(base + "/api/outputs") as resp:
            outs = json.loads(resp.read().decode("utf-8"))
            assert isinstance(outs["outputs"], list)

        # POST /api/scan on a temporary artifact
        art_dir = tmp_path / "MINI_ART"
        _write_binary_stl_box(art_dir / "scan3d" / "mini.stl", (100.0, 120.0, 4.0))
        _write_dummy_photo_and_mask(art_dir / "jpg" / "p1.jpg", art_dir / "mask" / "p1.png")
        req = urllib.request.Request(
            base + "/api/scan",
            data=json.dumps({"folder": str(art_dir)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            scan_data = json.loads(resp.read().decode("utf-8"))
            assert len(scan_data["items"]) == 1
            assert scan_data["items"][0]["recommended_mode"] == "thin-2sided"
    finally:
        server.shutdown()
        server.server_close()


def test_export_viewer_obj_from_glb(tmp_path: Path) -> None:
    """Verify binary GLB -> Y-Up viewer OBJ conversion (UV V-flip, centering, usemtl before f)."""
    # Build a minimal valid binary GLB (1 triangle, POSITION + NORMAL + TEXCOORD_0 + indices + tiny JPEG)
    import io

    verts = np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 3.0], [1.0, 3.0, 3.0]], dtype=np.float32)
    norms = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    uvs = np.array([[0.0, 0.25], [1.0, 0.25], [0.0, 0.75]], dtype=np.float32)
    idx = np.array([0, 1, 2], dtype=np.uint16)

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 100, 50)).save(buf, format="JPEG")
    jpg_bytes = buf.getvalue()

    chunks = [verts.tobytes(), norms.tobytes(), uvs.tobytes(), idx.tobytes(), jpg_bytes]
    offsets = []
    bin_blob = bytearray()
    for ch in chunks:
        while len(bin_blob) % 4 != 0:
            bin_blob.append(0)
        offsets.append((len(bin_blob), len(ch)))
        bin_blob.extend(ch)
    while len(bin_blob) % 4 != 0:
        bin_blob.append(0)

    gltf = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ]
            }
        ],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0}],
        "images": [{"bufferView": 4, "mimeType": "image/jpeg"}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offsets[i][0], "byteLength": offsets[i][1]}
            for i in range(5)
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
    }
    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jbytes) % 4 != 0:
        jbytes += b" "
    total_len = 12 + 8 + len(jbytes) + 8 + len(bin_blob)
    glb_path = tmp_path / "sample.glb"
    glb_path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, total_len)
        + struct.pack("<I4s", len(jbytes), b"JSON")
        + jbytes
        + struct.pack("<I4s", len(bin_blob), b"BIN\x00")
        + bytes(bin_blob)
    )

    assert patch_glb_double_sided(glb_path) is True
    assert patch_glb_double_sided(glb_path) is False

    info = export_viewer_obj_from_glb(glb_path)
    obj_p = Path(info["view_obj_path"])
    assert obj_p.is_file()
    assert Path(info["view_mtl_path"]).is_file()
    assert Path(info["view_tex_path"]).is_file()
    lines = obj_p.read_text(encoding="utf-8").splitlines()
    # Default Y-Up matches GLB & Windows 3D Viewer startup view of STL verbatim
    assert any(l.startswith("v 1.000000 2.000000 3.000000") for l in lines)
    # Verify V-flip (0.25 -> 0.75) and usemtl placed directly before faces
    assert any(l.startswith("vt 0.000000 0.750000") for l in lines)
    idx_usemtl = next(i for i, l in enumerate(lines) if l.startswith("usemtl "))
    idx_f = next(i for i, l in enumerate(lines) if l.startswith("f "))
    assert 0 < idx_f - idx_usemtl <= 2

    # Optional match_stl_coords=True recovers exact Z-Up mm STL coordinates
    info_stl = export_viewer_obj_from_glb(glb_path, out_obj_path=tmp_path / "stl_coords.obj", match_stl_coords=True)
    lines_stl = Path(info_stl["view_obj_path"]).read_text(encoding="utf-8").splitlines()
    assert any(l.startswith("v 1000.000000 -3000.000000 2000.000000") for l in lines_stl)



def test_normalize_masks_for_metashape_exif_orientation_and_resize(tmp_path: Path) -> None:
    from PIL import Image
    from core.real_qa import normalize_masks_for_metashape

    photos = tmp_path / "jpg"
    masks = tmp_path / "mask"
    photos.mkdir()
    masks.mkdir()

    # Portrait shot: raw 600x400 with EXIF Orientation=8, mask saved upright 400x600
    jpg = Image.new("RGB", (600, 400), (180, 170, 160))
    exif = jpg.getexif()
    exif[274] = 8
    jpg.save(photos / "DSC001.JPG", exif=exif)

    # Mark top-left corner of upright 400x600 mask white to verify exact inverse rotation direction
    msk = Image.new("L", (400, 600), 0)
    for y in range(60):
        for x in range(40):
            msk.putpixel((x, y), 255)
    msk.save(masks / "DSC001_mask.png")

    # Half-resolution landscape mask
    Image.new("RGB", (600, 400), (120, 120, 120)).save(photos / "DSC002.JPG")
    Image.new("L", (300, 200), 255).save(masks / "DSC002_mask.png")

    out_dir = normalize_masks_for_metashape(photos, masks, tmp_path / "aligned")
    assert out_dir is not None and out_dir == tmp_path / "aligned"

    with Image.open(out_dir / "DSC001_mask.png") as m1, Image.open(out_dir / "DSC002_mask.png") as m2:
        assert m1.size == (600, 400)
        assert m2.size == (600, 400)
        re_up = m1.transpose(Image.Transpose.ROTATE_90)
        assert re_up.getpixel((10, 10)) == 255
        assert re_up.getpixel((380, 580)) == 0
