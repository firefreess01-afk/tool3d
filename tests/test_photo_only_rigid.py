"""`photo-only-rigid`: rigid artifact textured without an STL scan (geometry from the photos)."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import main as cli
from core import guardrails
from core.batch_manager import build_cli_command, scan_artifact_folder
from core.stl_free_rigid import (
    run_photo_only_rigid_pipeline,
    select_rebuild_cameras,
    similarity_transform_json,
    single_pose_spec,
)


def _img(p: Path, color: int = 128) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (32, 24), color).save(p)


def _cams_json(p: Path, labels, unaligned=()) -> Path:
    cams = [
        {"label": lbl, "aligned": lbl not in unaligned, "enabled": True,
         "transform_c2w": None if lbl in unaligned else np.eye(4).tolist()}
        for lbl in labels
    ]
    p.write_text(json.dumps({"cameras": cams}), encoding="utf-8")
    return p


def test_select_rebuild_cameras_drops_flagged_only_when_enough_remain(tmp_path):
    labels = [f"C{i}" for i in range(20)]
    cj = _cams_json(tmp_path / "cameras.json", labels, unaligned=("C19",))
    assert select_rebuild_cameras({"bad_cameras": []}, cj) is None
    good, bad = select_rebuild_cameras({"bad_cameras": ["C1", "C2", "C19"]}, cj)
    assert bad == ["C1", "C2"]  # unaligned C19 is not "aligned + flagged"
    assert len(good) == 17 and "C1" not in good
    # more than half flagged: the mesh, not the cameras, is suspect -> no rebuild
    assert select_rebuild_cameras({"bad_cameras": labels[:12]}, cj) is None


def test_similarity_transform_json_matches_decomposition(tmp_path):
    a = np.deg2rad(30.0)
    R = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = 2.5 * R
    T[:3, 3] = [1.0, -2.0, 3.0]
    out = similarity_transform_json(T, {"orig_bbox_min": [0, 0, 0], "orig_bbox_max": [1, 2, 3]}, tmp_path / "t.json")
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["scale"] == pytest.approx(2.5)
    assert np.allclose(np.asarray(d["R"]), R)
    assert np.allclose(d["t"], [1.0, -2.0, 3.0])
    assert d["stl_bbox_max"] == [1, 2, 3]


def test_single_pose_spec_lists_every_photo(tmp_path):
    for i in range(3):
        _img(tmp_path / "jpg" / f"IMG{i}.jpg")
    (tmp_path / "jpg" / "notes.txt").write_text("x", encoding="utf-8")
    spec = single_pose_spec({"pose_id": "pose_1", "photos_dir": tmp_path / "jpg", "masks_dir": None})
    assert spec["masks_dir"] is None
    assert spec["members"] == {"IMG0": "pose_1", "IMG1": "pose_1", "IMG2": "pose_1"}


def test_pipeline_rejects_flipped_poses_without_masks(tmp_path):
    poses = [{"pose_id": f"pose_{i}", "photos_dir": tmp_path, "masks_dir": None} for i in (1, 2)]
    with pytest.raises(ValueError, match="masks"):
        run_photo_only_rigid_pipeline(poses, tmp_path / "out", {}, target_size_mm=100.0)


def test_scan_without_stl_single_pose_recommends_photo_only_rigid(tmp_path):
    root = tmp_path / "binh 7001"
    for i in range(3):
        _img(root / "jpg" / f"IMG{i}.jpg")
        _img(root / "mask" / f"IMG{i}_mask.png", 255)
    res = scan_artifact_folder(root)
    assert res.stl_path is None
    assert res.recommended_mode == "photo-only-rigid"
    assert res.valid and not any("Missing .stl" in s for s in res.issues)
    cmd = build_cli_command(res, Path("python"), tmp_path, tmp_path / "out", target_size_mm=155.0)
    assert "--stl" not in cmd
    assert cmd[cmd.index("--target-size-mm") + 1] == "155.0"
    assert "--photos" in cmd and "--masks" in cmd and "--poses" not in cmd


def test_scan_ignore_stl_rigid_keyword_picks_photo_only_rigid(tmp_path):
    root = tmp_path / "gom 12"
    for pose in ("pose_1", "pose_2"):
        for i in range(2):
            _img(root / "jpg" / pose / f"{pose}_IMG{i}.jpg")
            _img(root / "mask" / pose / f"{pose}_IMG{i}_mask.png", 255)
    res = scan_artifact_folder(root, ignore_stl=True)
    assert res.recommended_mode == "photo-only-rigid" and res.valid
    cmd = build_cli_command(res, Path("python"), tmp_path, tmp_path / "out", target_size_mm=80.0)
    assert "--poses" in cmd and "--pose-masks" in cmd


def test_rigid_master_pca_frame_measures_tilted_object_square(tmp_path):
    import open3d as o3d

    from core.stl_free_merge import build_synthetic_master_from_joint_mesh

    cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=0.5, height=1.6, resolution=64, split=24)
    a = np.deg2rad(35.0)  # tilted 35 deg against the camera "up"
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    cyl.rotate(R, center=(0, 0, 0))
    mesh_p = tmp_path / "m.ply"
    o3d.io.write_triangle_mesh(str(mesh_p), cyl)
    cj = tmp_path / "cameras.json"
    up_cam = np.eye(4)
    up_cam[:3, 3] = [0.0, 0.0, 5.0]
    cj.write_text(json.dumps({"cameras": [{"label": "A", "aligned": True, "transform_c2w": up_cam.tolist()}]}),
                  encoding="utf-8")
    info = build_synthetic_master_from_joint_mesh(mesh_p, cj, None, tmp_path, target_size_mm=160.0,
                                                  size_ref="overall", smooth_iterations=0, frame="pca")
    size = sorted(info["joint_mesh"]["size_mm"])
    assert size[2] == pytest.approx(160.0, abs=0.5)  # height along the object axis, not a diagonal
    assert size[0] == pytest.approx(100.0, abs=1.5) and size[1] == pytest.approx(100.0, abs=1.5)
    T = np.load(info["T_pose1_to_master_path"])
    axis_master = T[:3, :3] @ (R @ np.array([0.0, 0.0, 1.0]))
    assert abs(axis_master[2]) / np.linalg.norm(axis_master) > 0.99  # object axis -> +-Z (up)


def test_guardrails_treat_rigid_photo_only_as_photo_only():
    assert "photo-only-rigid" in guardrails.PHOTO_ONLY_TYPES
    assert "photo-only-rigid" not in guardrails.SOFT_OR_THIN_TYPES


def test_cli_routes_single_continuous_pose(tmp_path, monkeypatch):
    for i in range(3):
        _img(tmp_path / "in" / "jpg" / f"IMG{i}.jpg")
        _img(tmp_path / "in" / "mask" / f"IMG{i}_mask.png", 255)
    seen = {}

    def fake_run(**kw):
        seen.update(kw)
        return {"status": "SUCCESS"}

    monkeypatch.setattr(cli, "run_photo_only_rigid_pipeline", fake_run)
    rc = cli.main([
        "--artifact-type", "photo-only-rigid",
        "--photos", str(tmp_path / "in" / "jpg"),
        "--masks", str(tmp_path / "in" / "mask"),
        "--target-size-mm", "155",
        "--out", str(tmp_path / "out"),
    ])
    assert rc == 0
    assert seen["target_size_mm"] == 155.0
    assert len(seen["poses_spec"]) == 1
    assert Path(seen["poses_spec"][0]["masks_dir"]).name == "mask"
