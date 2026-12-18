"""Unit and integration tests for the Epic Games RealityScan 2.x photogrammetry backend."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from app_ui import _write_override_config
from core.obj_transform import restore_obj_coordinates
from core.realityscan import (
    build_cameras_json_from_xmps,
    compute_pose_visibility_weights_for_rigid,
    filter_tie_points_by_masks,
    parse_rs_xmp_camera,
    stl_to_exact_obj,
    transform_obj_vertices_preserve_uv,
)
from core.silhouette_qa import project_points_metashape
from core.stl_inspector import inspect_stl
from core.system_info import (
    detect_system_info,
    find_realityscan_info,
    resolve_photogrammetry_engine,
)
from main import build_parser


def _write_sample_xmp(path: Path, R_w2c: np.ndarray, C: np.ndarray, f35: float = 36.0) -> None:
    rot_s = " ".join(f"{v:.12g}" for v in R_w2c.ravel())
    pos_s = " ".join(f"{v:.12g}" for v in C.ravel())
    path.write_text(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
        '  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '    <rdf:Description xcr:Version="4" xcr:DistortionModel="brown4t2"\n'
        f'       xcr:FocalLength35mm="{f35}" xcr:PrincipalPointU="0.01" xcr:PrincipalPointV="-0.02"\n'
        '       xcr:InTexturing="1" xmlns:xcr="http://www.capturingreality.com/ns/xcr/1.1#">\n'
        f"      <xcr:Rotation>{rot_s}</xcr:Rotation>\n"
        f"      <xcr:Position>{pos_s}</xcr:Position>\n"
        "      <xcr:DistortionCoeficients>0 0 0 0 0 0</xcr:DistortionCoeficients>\n"
        "    </rdf:Description>\n"
        "  </rdf:RDF>\n"
        "</x:xmpmeta>\n",
        encoding="utf-8",
    )


def test_parse_rs_xmp_camera_exact_projection_parity(tmp_path: Path) -> None:
    # Camera at C=(0, 0, 100) looking toward origin along -Z in world => R_w2c maps world (0,0,0) to +Z_cam
    R_w2c = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    C = np.array([0.0, 0.0, 100.0], dtype=np.float64)
    xmp = tmp_path / "rs_00000.xmp"
    _write_sample_xmp(xmp, R_w2c, C, f35=36.0)

    parsed = parse_rs_xmp_camera(xmp, width=1000, height=800)
    assert parsed is not None
    M_c2w = np.asarray(parsed["transform_c2w"]).reshape(4, 4)
    np.testing.assert_allclose(M_c2w[:3, :3], R_w2c.T, atol=1e-10)
    np.testing.assert_allclose(M_c2w[:3, 3], C, atol=1e-10)
    assert abs(parsed["sensor"]["f"] - 1000.0) < 1e-6
    assert abs(parsed["sensor"]["cx"] - 10.0) < 1e-6
    assert abs(parsed["sensor"]["cy"] - (-20.0)) < 1e-6

    # Project world origin (0,0,0) -> should hit principal point (500 + 10, 400 - 20) = (510, 380)
    u, v, front = project_points_metashape(
        np.array([[0.0, 0.0, 0.0]]),
        M_c2w[:3, :3],
        M_c2w[:3, 3],
        parsed["sensor"],
    )
    assert bool(front[0]) is True
    assert abs(float(u[0]) - 510.0) < 1e-6
    assert abs(float(v[0]) - 380.0) < 1e-6


def test_filter_tie_points_by_masks_removes_background(tmp_path: Path) -> None:
    R_w2c = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    C = np.array([0.0, 0.0, 100.0], dtype=np.float64)
    _write_sample_xmp(tmp_path / "rs_00000.xmp", R_w2c, C, f35=36.0)

    # Mask: center square [350..650, 250..550] white (foreground), rest black (background)
    mask_arr = np.zeros((800, 1000), dtype=np.uint8)
    mask_arr[250:550, 350:650] = 255
    mask_path = tmp_path / "p0_mask.png"
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    records = [
        {
            "index": 0,
            "rs_stem": "rs_00000",
            "rs_filename": "rs_00000.jpg",
            "staged_photo": str(tmp_path / "rs_00000.jpg"),
            "orig_label": "p0",
            "orig_photo": str(tmp_path / "p0.jpg"),
            "orig_mask": str(mask_path),
            "width": 1000,
            "height": 800,
        }
    ]
    cams_json = tmp_path / "cameras.json"
    cam_data, aligned_n = build_cameras_json_from_xmps(records, tmp_path, cams_json)
    assert aligned_n == 1

    # 200 foreground points near origin + 200 background points far to the side (x = 40)
    rng = np.random.default_rng(42)
    fg = rng.uniform(-5.0, 5.0, size=(200, 3))
    bg = rng.uniform(-5.0, 5.0, size=(200, 3)) + np.array([40.0, 0.0, 0.0])
    all_pts = np.vstack([fg, bg])
    ply_p = tmp_path / "tie_points.ply"
    with ply_p.open("w", encoding="utf-8") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(all_pts)}\nproperty double x\nproperty double y\nproperty double z\nend_header\n")
        for x, y, z in all_pts:
            f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")

    kept, removed = filter_tie_points_by_masks(ply_p, cam_data, max_views=4, render_scale=0.5)
    assert kept == 200
    assert removed == 200


def test_stl_to_exact_obj_and_uv_vertex_transform_sub_micron(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=[120.0, 80.0, 40.0])
    stl_p = tmp_path / "part.stl"
    box.export(stl_p)
    orig_m = inspect_stl(stl_p)

    # Apply arbitrary similarity transform T_stl_to_rs -> OBJ -> restore_obj_coordinates -> < 0.001 mm!
    ang = np.radians(37.0)
    R = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = 0.025 * R
    T[:3, 3] = [12.3, -45.6, 7.8]
    t_path = tmp_path / "T_total.npy"
    np.save(t_path, T)

    obj_rs = tmp_path / "part_in_rs.obj"
    nv, nf = stl_to_exact_obj(stl_p, obj_rs, T_4x4=T)
    assert nv == 8 and nf == 12

    out_restored = tmp_path / "part_restored.obj"
    res = restore_obj_coordinates(obj_rs, t_path, out_restored, orig_m, max_bbox_error_mm=0.001, max_centroid_error_mm=0.001)
    assert res["verification"]["max_bbox_size_error_mm"] < 0.001
    assert res["verification"]["centroid_error_mm"] < 0.001

    # Test Shared-UV vertex transform preserves exact `vt ` and `f ` lines
    uv_src = tmp_path / "master_uv.obj"
    uv_src.write_text(
        "v 0.0 0.0 0.0\nv 10.0 0.0 0.0\nv 0.0 10.0 0.0\n"
        "vt 0.123456 0.654321\nvt 0.5 0.5\nvt 0.9 0.1\n"
        "vn 0.0 0.0 1.0\n"
        "usemtl mat0\nf 1/1/1 2/2/1 3/3/1\n",
        encoding="utf-8",
    )
    uv_dst = tmp_path / "pose_uv.obj"
    n_moved = transform_obj_vertices_preserve_uv(uv_src, T, uv_dst)
    assert n_moved == 3
    dst_lines = uv_dst.read_text(encoding="utf-8").splitlines()
    assert "vt 0.123456 0.654321" in dst_lines
    assert "f 1/1/1 2/2/1 3/3/1" in dst_lines


def test_engine_resolution_cli_and_ui_override(tmp_path: Path) -> None:
    fake_rs = tmp_path / "RealityScan.exe"
    fake_rs.write_bytes(b"MZ")
    cfg = {
        "photogrammetry": {"engine": "realityscan"},
        "realityscan": {"executable": str(fake_rs)},
        "metashape": {"executable": str(tmp_path / "missing_ms.exe")},
    }
    rs_p, _ = find_realityscan_info(cfg)
    assert rs_p == fake_rs

    eng, exe = resolve_photogrammetry_engine(cfg)
    assert eng == "realityscan"
    assert exe == fake_rs

    # CLI parser supports --engine realityscan
    parser = build_parser()
    ns = parser.parse_args(["--engine", "realityscan", "--stl", "a.stl", "--photos", "p", "--out", "o"])
    assert ns.engine == "realityscan"

    # UI override config persists photogrammetry.engine
    cfg_out = _write_override_config(tmp_path / "ui_out", {"engine": "realityscan", "texture_size": 4096})
    txt = cfg_out.read_text(encoding="utf-8")
    assert "engine: realityscan" in txt

    # Live host system info includes RealityScan fields
    sys_info = detect_system_info(Path(__file__).resolve().parent.parent)
    assert "realityscan_ok" in sys_info
    assert "realityscan_path" in sys_info
    assert "photogrammetry_engine" in sys_info


def test_compute_pose_visibility_weights_for_rigid(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=[50.0, 50.0, 50.0])
    obj_p = tmp_path / "box.obj"
    box.export(obj_p)
    cams_json = tmp_path / "cameras.json"
    M = np.eye(4)
    M[:3, 3] = [0.0, 0.0, 200.0]  # Camera directly above +Z face
    cams_json.write_text(
        json.dumps({"cameras": [{"aligned": True, "enabled": True, "transform_c2w": M.ravel().tolist()}]}),
        encoding="utf-8",
    )
    vis, deform = compute_pose_visibility_weights_for_rigid(obj_p, cams_json, np.eye(4))
    assert len(vis) == len(box.vertices)
    assert float(np.max(vis)) > 0.4
    assert float(np.max(np.abs(deform))) == 0.0


def test_engine_separated_output_folder_names(tmp_path: Path) -> None:
    from core.batch_manager import resolve_engine_output_dirname, resolve_unique_output_dir

    d_ms = resolve_engine_output_dirname("3d3", engine="metashape")
    d_rs = resolve_engine_output_dirname("3d3", engine="realityscan")
    assert d_ms == "output_3d3_metashape"
    assert d_rs == "output_3d3_realityscan"
    assert d_ms != d_rs

    base = tmp_path / "output_3d3_realityscan"
    # Nothing yet: fresh run gets _r1; resume with nothing to resume keeps the typed name
    r1 = resolve_unique_output_dir(base, resume=False, date_str="20261206")
    assert r1.name == "output_3d3_realityscan_r1_20261206"
    assert resolve_unique_output_dir(base, resume=True) == base

    # A legacy plain folder counts as run 1
    base.mkdir()
    (base / "report.json").write_text("{}", encoding="utf-8")
    assert resolve_unique_output_dir(base, resume=True) == base
    r2 = resolve_unique_output_dir(base, resume=False, date_str="20261206")
    assert r2.name == "output_3d3_realityscan_r2_20261206"
    r2.mkdir()

    # Resume with the plain name -> latest run; with a suffixed name -> that run
    assert resolve_unique_output_dir(base, resume=True) == r2
    assert resolve_unique_output_dir(base, resume=True, date_str="x").name.endswith("_r2_20261206")
    old = tmp_path / "output_3d3_realityscan"
    assert resolve_unique_output_dir(old, resume=True) == r2

    # Later date increments; typing an already-suffixed name never nests suffixes
    r3 = resolve_unique_output_dir(r2, resume=False, date_str="20261207")
    assert r3.name == "output_3d3_realityscan_r3_20261207"
    nested = tmp_path / "output_3d3_realityscan_r2_20261206_r2_20261206"
    nested.mkdir()
    assert resolve_unique_output_dir(nested, resume=True) == nested
    assert resolve_unique_output_dir(nested, resume=False, date_str="20261207").name == "output_3d3_realityscan_r3_20261207"

    # Other artifacts with a longer name are not counted as runs
    (tmp_path / "output_3d3_realityscan_v2").mkdir()
    assert resolve_unique_output_dir(base, resume=False, date_str="20261207").name.endswith("_r3_20261207")


def test_obj_export_xml_emits_uv_layer_for_master_uv(tmp_path: Path) -> None:
    from core.realityscan import _write_obj_export_xml

    uv_xml = _write_obj_export_xml(tmp_path / "uv.xml", export_textures=False, export_uv=True)
    txt = uv_xml.read_text(encoding="utf-8")
    assert 'exportedLayerCount="1"' in txt
    assert 'Layer0 type="5"' in txt

    tex_xml = _write_obj_export_xml(tmp_path / "tex.xml", export_textures=True, texture_layer_index=1)
    txt_tex = tex_xml.read_text(encoding="utf-8")
    assert 'exportedLayerCount="1"' in txt_tex
    assert 'Layer0 type="1" textureLayerIndex="1"' in txt_tex


def test_mask_fringe_detects_chroma_and_underscore_mask_names(tmp_path: Path) -> None:
    from PIL import Image
    from core.batch_manager import _estimate_mask_fringe_metrics

    # Blue chroma studio screen with blue fringe leaking inside mask rim, using `*_mask.png` naming
    p_dir = tmp_path / "jpg"
    m_dir = tmp_path / "mask"
    p_dir.mkdir()
    m_dir.mkdir()

    arr = np.full((200, 200, 3), [20, 70, 230], dtype=np.uint8)  # Royal blue screen
    arr[50:150, 50:150] = [235, 235, 235]  # White cloth interior
    Image.fromarray(arr).save(p_dir / "IMG_001.jpg")

    # Mask extends 6px too far into the blue screen!
    msk = np.zeros((200, 200), dtype=np.uint8)
    msk[44:156, 44:156] = 255
    Image.fromarray(msk).save(m_dir / "IMG_001_mask.png")

    res = _estimate_mask_fringe_metrics(p_dir, m_dir)
    assert res["background_type"] == "blue_chroma"
    assert res["chroma_fringe_pct"] > 10.0


def test_chroma_despill_cleans_blue_and_respects_dark_studio_lock(tmp_path: Path) -> None:
    from PIL import Image
    from core.texture_despill import despill_chroma_fringe_image

    tex = tmp_path / "tex.png"
    arr = np.full((128, 128, 3), [225, 225, 225], dtype=np.uint8)
    arr[10:30, 10:30] = [15, 65, 230]  # Saturated blue screen spill
    arr[70:100, 70:100] = [210, 25, 30]  # Authentic red rose embroidery
    Image.fromarray(arr).save(tex)

    # 1. Ground-truth dark_studio lock MUST preserve authentic blue trim untouched
    r_skip = despill_chroma_fringe_image(tex, bg_mode="auto", bg_info={"bg_type": "dark_studio"})
    assert r_skip["changed"] is False

    # 2. Blue chroma screen MUST clean blue blob while leaving red rose untouched
    r_fix = despill_chroma_fringe_image(
        tex, bg_mode="auto", bg_info={"bg_type": "blue_chroma", "bg_hue_deg": 225.0}
    )
    assert r_fix["changed"] is True
    fixed = np.asarray(Image.open(tex).convert("RGB"))
    # Blue spill replaced with white cloth
    assert int(fixed[20, 20, 0]) > 180
    # Red rose completely intact
    assert int(fixed[85, 85, 0]) > 190 and int(fixed[85, 85, 2]) < 50


def test_auto_qa_discovers_poses_photos_dir_and_allows_expanded_actions(tmp_path: Path) -> None:
    from PIL import Image
    from core.auto_qa_agent import (
        QAAgentConfig,
        _normalize_review_result,
        discover_reference_photo_folders,
    )

    out_dir = tmp_path / "output_demo_realityscan"
    out_dir.mkdir()
    p1 = tmp_path / "input_demo" / "jpg" / "mat-tren"
    p1.mkdir(parents=True)
    Image.new("RGB", (64, 64), (200, 200, 200)).save(p1 / "DSC0001.jpg")
    (out_dir / "report.json").write_text(
        json.dumps({"inputs": {"poses": [{"pose_id": "pose_1", "photos_dir": str(p1)}]}}),
        encoding="utf-8",
    )

    dirs = discover_reference_photo_folders(out_dir, harness_root=tmp_path)
    assert len(dirs) == 1
    assert dirs[0][1].resolve() == p1.resolve()

    cfg = QAAgentConfig(auto_fix=True, max_fix_rounds=3, pass_score_threshold=8.2)
    verdict = _normalize_review_result(
        {
            "status": "AUTO_FIX",
            "score": 6.2,
            "summary_vi": "Lộ ô lưới UV và mờ chữ",
            "vs_reference_photo_vi": "Chữ mờ hơn ảnh gốc",
            "recommended_action": "run_retexture_high_sharpness",
            "criteria_scores": [{"key": "photo_color_fidelity", "score": 6.0, "note_vi": "Mờ"}],
            "defects": [
                {"code": "uv_grid_seams", "severity": "high", "location": "Bottom -Z", "detail": "Lộ ô vuông UV"}
            ],
        },
        cfg,
    )
    assert verdict["status"] == "AUTO_FIX"
    assert verdict["recommended_action"] == "run_retexture_high_sharpness"


def test_strip_rough_mesh_closure_cap_removes_giant_bottom_cap(tmp_path: Path) -> None:
    import open3d as o3d
    from core.realityscan import _strip_rough_mesh_closure_cap

    # Create a fine surface grid (many small triangles, edge ~1.0) plus 2 giant bridging cap triangles (edge ~20.0)
    verts = []
    tris = []
    n = 25
    for y in range(n):
        for x in range(n):
            verts.append([float(x), float(y), 1.0])
    for y in range(n - 1):
        for x in range(n - 1):
            i0 = y * n + x
            tris.append([i0, i0 + 1, i0 + n + 1])
            tris.append([i0, i0 + n + 1, i0 + n])
    # Add 2 giant bottom-cap triangles spanning the entire 24x24 box underneath
    c0, c1, c2, c3 = len(verts), len(verts) + 1, len(verts) + 2, len(verts) + 3
    verts.extend([[0.0, 0.0, 0.0], [24.0, 0.0, 0.0], [24.0, 24.0, 0.0], [0.0, 24.0, 0.0]])
    tris.extend([[c0, c2, c1], [c0, c3, c2]])

    obj_p = tmp_path / "rough_mesh.obj"
    m = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(verts)),
        o3d.utility.Vector3iVector(np.asarray(tris)),
    )
    o3d.io.write_triangle_mesh(str(obj_p), m)

    # Cameras positioned above (+Z hemisphere)
    cam_M = np.eye(4)
    cam_M[:3, 3] = [12.0, 12.0, 80.0]
    cams = {"cameras": [{"aligned": True, "transform_c2w": cam_M.ravel().tolist()} for _ in range(4)]}

    _, n_faces_after = _strip_rough_mesh_closure_cap(obj_p, cams)
    assert n_faces_after == 2 * (n - 1) * (n - 1)


def test_visibility_weights_match_raw_obj_vertex_count_with_uv_seams(tmp_path: Path) -> None:
    """Ensure UV seam splitting NEVER scrambles visibility weight vertex indexing."""
    import trimesh
    from core.realityscan import compute_pose_visibility_weights_for_rigid
    from core.uv_blender import parse_obj_uv_geometry
    from tests.test_multiface_modes import _write_box_with_front_back_uv

    box = trimesh.creation.box(extents=[100.0, 100.0, 140.0]).subdivide()
    obj_p = tmp_path / "seamed_box.obj"
    _write_box_with_front_back_uv(box, obj_p)
    raw_verts, _, f_v, _, _, _ = parse_obj_uv_geometry(obj_p)

    # Top cameras (+Z) vs bottom cameras (-Z)
    def _write_cams(z_val: float, name: str) -> Path:
        M = np.eye(4)
        M[:3, 3] = [0.0, 0.0, z_val]
        p = tmp_path / name
        p.write_text(json.dumps({"cameras": [{"aligned": True, "enabled": True, "transform_c2w": M.ravel().tolist()}]}))
        return p

    c_top = _write_cams(300.0, "cams_top.json")
    c_bot = _write_cams(-300.0, "cams_bot.json")
    w_top, _ = compute_pose_visibility_weights_for_rigid(obj_p, c_top, np.eye(4))
    w_bot, _ = compute_pose_visibility_weights_for_rigid(obj_p, c_bot, np.eye(4))

    assert len(w_top) == len(raw_verts)
    assert len(w_bot) == len(raw_verts)
    # Top (+Z) vertices must have high top visibility & low bottom visibility
    top_mask = raw_verts[:, 2] > 50.0
    bot_mask = raw_verts[:, 2] < -50.0
    assert float(w_top[top_mask].mean()) > float(w_bot[top_mask].mean()) + 0.3
    assert float(w_bot[bot_mask].mean()) > float(w_top[bot_mask].mean()) + 0.3
