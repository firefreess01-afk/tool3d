"""Unit tests for core.backup_export."""

from __future__ import annotations

import json
import os
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from core.backup_final import psx_missing_photos
from core.backup_export import (
    BackupJobManager,
    collect_project_files,
    discover_backup_projects,
    export_single_project,
    parse_output_folder_name,
    run_backup_batch,
    validate_dest_dir,
)
from core.source_pack import restore


def _touch(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _make_fake_output(root: Path, folder_name: str, artifact_id: str) -> Path:
    od = root / folder_name
    # Deliverables
    _touch(od / f"{artifact_id}_textured.glb", b"glb" * 100)
    _touch(od / f"{artifact_id}_textured_view.obj", b"v 0 0 0\n" * 50)
    _touch(od / f"{artifact_id}_textured_view.mtl", b"newmtl m\n")
    _touch(od / f"{artifact_id}_textured_view.jpg", b"jpg" * 50)
    _touch(od / f"{artifact_id}_textured.obj", b"masterobj" * 200)
    _touch(od / f"{artifact_id}_textured.mtl", b"newmtl m\n")
    _touch(od / f"{artifact_id}_textured.png", b"png" * 200)
    _touch(od / f"qa_6view_{artifact_id}_lit.png", b"qa" * 20)
    _touch(od / "report.json", json.dumps({"status": "SUCCESS", "artifact_type": "rigid-multiface"}).encode("utf-8"))
    _touch(od / "ui_run_config.yaml", b"engine: metashape\n")

    # Blender polish + Agisoft deliverable
    _touch(od / f"{artifact_id}_polish.blend", b"blend" * 30)
    _touch(od / f"{artifact_id}_polish.blend1", b"autobackup" * 30)
    _touch(od / f"{artifact_id}_reexport_after_polish.bat", b"@echo off\n")
    _touch(od / f"{artifact_id}.psx", b"psx" * 10)
    _touch(od / f"{artifact_id}.files" / "project.zip", b"psxdata" * 40)

    # Redundant top-level dirs that MUST be excluded
    _touch(od / "jpg" / "IMG_0001.JPG", b"rawphoto" * 500)
    _touch(od / "input" / "pose1" / "IMG_0001.JPG", b"rawinput" * 500)
    _touch(od / "model" / "scan.stl", b"stl" * 400)
    _touch(od / "_agisoft_backup" / "old.psx", b"old" * 200)
    _touch(od / "_versions" / "v001" / "old.obj", b"ver" * 200)

    # Work files: essential resume files vs scratch caches
    _touch(od / "work" / "state.json", b'{"done": true}')
    _touch(od / "work" / "polish" / f"{artifact_id}_edit_8k.png", b"edit8k" * 60)
    _touch(od / "work" / "blended_page_0.png", b"dupblend" * 60)
    _touch(od / "work" / "pose_1" / "T_ms_to_stl.npy", b"npy" * 10)
    _touch(od / "work" / "pose_1" / "tex_pose_1.png", b"posepng" * 20)
    _touch(od / "work" / "pose_1" / "project.psx", b"posepsx" * 10)
    _touch(od / "work" / "pose_1" / "project.files" / "chunk.zip", b"chunk" * 10)
    _touch(od / "work" / "master_with_uv.obj", b"scratchobj" * 300)
    _touch(od / "work" / "masks_eroded" / "m1.png", b"eroded" * 100)
    return od


def test_parse_output_folder_name():
    p1 = parse_output_folder_name("output_1108-M.953_metashape_r2_20261221")
    assert p1 == {"artifact_id": "1108-M.953", "engine": "metashape", "rev": 2, "date": "20261221"}

    p2 = parse_output_folder_name("output_43-D.21_v3_20261219")
    assert p2 == {"artifact_id": "43-D.21", "engine": "custom", "rev": 3, "date": "20261219"}

    p3 = parse_output_folder_name("output_custom_item")
    assert p3["artifact_id"] == "custom_item" and p3["rev"] == 0


def test_presets_filter_rules(tmp_path: Path):
    od = _make_fake_output(tmp_path, "output_A1_metashape_r1_20261221", "A1")

    inc_cloud, raw_b, kept_cloud = collect_project_files(od, preset="cloud_edit")
    rels_cloud = {r for _, r, _ in inc_cloud}
    assert raw_b > kept_cloud > 0
    assert "A1_textured.glb" in rels_cloud
    assert "A1_polish.blend" in rels_cloud
    assert "work/polish/A1_edit_8k.png" in rels_cloud
    assert "work/pose_1/T_ms_to_stl.npy" in rels_cloud
    assert "work/pose_1/project.files/chunk.zip" in rels_cloud
    # Excluded in cloud_edit
    assert "A1_polish.blend1" not in rels_cloud
    assert "jpg/IMG_0001.JPG" not in rels_cloud
    assert "input/pose1/IMG_0001.JPG" not in rels_cloud
    assert "model/scan.stl" not in rels_cloud
    assert "_agisoft_backup/old.psx" not in rels_cloud
    assert "_versions/v001/old.obj" not in rels_cloud
    assert "work/master_with_uv.obj" not in rels_cloud
    assert "work/masks_eroded/m1.png" not in rels_cloud
    assert "work/blended_page_0.png" not in rels_cloud  # deduped when work/polish has PNG
    assert "A1.psx" not in rels_cloud
    assert "A1_textured.obj" not in rels_cloud

    inc_rev, _, _ = collect_project_files(od, preset="review_edit")
    rels_rev = {r for _, r, _ in inc_rev}
    assert "A1.psx" in rels_rev
    assert "A1.files/project.zip" in rels_rev
    assert "A1_textured.obj" not in rels_rev

    inc_full, _, _ = collect_project_files(od, preset="final_edit")
    rels_full = {r for _, r, _ in inc_full}
    assert "A1_textured.obj" in rels_full
    assert "A1_textured.png" in rels_full
    assert "A1.psx" in rels_full

    inc_post, _, _ = collect_project_files(od, preset="post_edit")
    rels_post = {r for _, r, _ in inc_post}
    assert "A1_textured.glb" in rels_post
    assert "A1_textured.obj" in rels_post
    assert "A1_textured.png" in rels_post
    assert "A1_polish.blend" in rels_post
    assert "A1_reexport_after_polish.bat" in rels_post
    assert "work/polish/A1_edit_8k.png" in rels_post
    assert "work/pose_1/tex_pose_1.png" in rels_post
    assert "A1.psx" not in rels_post
    assert "A1.files/project.zip" not in rels_post
    assert "work/pose_1/project.files/chunk.zip" not in rels_post
    assert "jpg/IMG_0001.JPG" not in rels_post

    inc_deliv, _, _ = collect_project_files(od, preset="deliver_only")
    rels_deliv = {r for _, r, _ in inc_deliv}
    assert "A1_textured.glb" in rels_deliv
    assert "A1_textured_view.obj" in rels_deliv
    assert "report.json" in rels_deliv
    assert "A1_polish.blend" not in rels_deliv
    assert "work/state.json" not in rels_deliv


def test_final_edit_keeps_photos_and_source_data(tmp_path: Path):
    ws = tmp_path / "ws"
    od = _make_fake_output(ws, "output_A1_metashape_r2_20261221", "A1")
    _touch(od / "work" / "nguon" / "output_A1_r1" / "work" / "pose_1" / "tex_pose_1.obj", b"src")
    _touch(od / "work" / "cach_dung_r2" / "ghep.py", b"print()")
    _touch(od / "work" / "pose_1" / "tex_pose_1.obj", b"scratch")
    (od / "work" / "joint_input" / "jpg").mkdir(parents=True)
    os.link(od / "jpg" / "IMG_0001.JPG", od / "work" / "joint_input" / "jpg" / "IMG_0001.JPG")
    (od / "model" / "A1_textured.glb").write_bytes((od / "A1_textured.glb").read_bytes())
    _touch(od / "model" / "A1_textured_natural.glb", b"variant only here")

    rels = {r for _, r, _ in collect_project_files(od, preset="final_edit")[0]}
    assert {"jpg/IMG_0001.JPG", "input/pose1/IMG_0001.JPG", "A1.psx", "A1.files/project.zip", "A1_polish.blend",
            "work/polish/A1_edit_8k.png", "work/pose_1/project.files/chunk.zip", "work/cach_dung_r2/ghep.py",
            "work/nguon/output_A1_r1/work/pose_1/tex_pose_1.obj", "model/A1_textured_natural.glb"} <= rels
    assert not rels & {"model/A1_textured.glb", "work/pose_1/tex_pose_1.obj", "work/master_with_uv.obj",
                       "work/masks_eroded/m1.png", "_agisoft_backup/old.psx", "work/joint_input/jpg/IMG_0001.JPG"}

    for mode in ("zip_store", "folder"):
        res = export_single_project(od, tmp_path / mode, preset="final_edit", mode=mode)
        assert res["status"] == "exported" and not res["warning"]
        into = tmp_path / f"may_khac_{mode}"
        out = restore(Path(res["dest_path"]), into)
        assert (out / "work/joint_input/jpg/IMG_0001.JPG").read_bytes() == b"rawphoto" * 500


def test_psx_photos_outside_output_are_reported(tmp_path: Path):
    od = _make_fake_output(tmp_path / "ws", "output_A1_metashape_r1_20261221", "A1")
    frame = od / "A1.files" / "0" / "0" / "frame.zip"
    frame.parent.mkdir(parents=True)
    with zipfile.ZipFile(frame, "w") as zf:
        zf.writestr("doc.xml", '<photo path="../../../jpg/IMG_0001.JPG"/><photo path="../../../../goc/IMG_0002.JPG"/>')
    _touch(tmp_path / "ws" / "goc" / "IMG_0002.JPG")
    assert [Path(p).name for p in psx_missing_photos(od)] == ["IMG_0002.JPG"]
    assert "1 ảnh" in export_single_project(od, tmp_path / "d", preset="final_edit")["warning"]


def test_final_version_table_beats_newest(tmp_path: Path):
    for ver in ("r1_20261221", "r2_20261222", "p1_20261223"):
        _make_fake_output(tmp_path, f"output_B-2(1)_metashape_{ver}", "B")
    latest = lambda: [p["folder_name"] for p in discover_backup_projects(tmp_path)["projects"] if p["is_latest"]]
    assert latest() == ["output_B-2(1)_metashape_p1_20261223"]
    (tmp_path / "BAN_CHOT.md").write_text(
        "| Hiện vật | Bản chốt |\n|---|---|\n| Khăn B-2(1) (hoa sen) | `r2_20261222` | tốt |\n", encoding="utf-8")
    assert latest() == ["output_B-2(1)_metashape_r2_20261222"]


def test_final_table_can_keep_two_versions_of_one_artifact(tmp_path: Path):
    for ver in ("r1_20261221", "r2_20261222", "p1_20261222", "r3_20261223"):
        _make_fake_output(tmp_path, f"output_G-7_metashape_{ver}", "G")
    (tmp_path / "BAN_CHOT.md").write_text(
        "| Hiện vật | Bản chốt |\n|---|---|\n| Gùi G-7 | `r2_20261222` | scan |\n| Gùi G-7 | `p1_20261222` | ảnh |\n",
        encoding="utf-8")
    scan = discover_backup_projects(tmp_path)
    kept = [(p["folder_name"][-11:], p["final_rank"]) for p in scan["projects"] if p["is_latest"]]
    assert sorted(kept, key=lambda k: k[1]) == [("r2_20261222", 1), ("p1_20261222", 2)]
    assert scan["summary"]["unique_artifacts"] == 1 and scan["summary"]["older_version_folders"] == 2


def test_discover_groups_latest_version(tmp_path: Path):
    _make_fake_output(tmp_path, "output_43-D.21_metashape_r1_20261218", "43-D.21")
    _make_fake_output(tmp_path, "output_43-D.21_metashape_r3_20261219", "43-D.21")
    _make_fake_output(tmp_path, "output_99_metashape_r1_20261221", "99")

    scan = discover_backup_projects(tmp_path, preset="cloud_edit")
    assert scan["summary"]["total_folders"] == 3
    assert scan["summary"]["unique_artifacts"] == 2
    assert scan["summary"]["older_version_folders"] == 1

    by_name = {p["folder_name"]: p for p in scan["projects"]}
    assert by_name["output_43-D.21_metashape_r3_20261219"]["is_latest"] is True
    assert by_name["output_43-D.21_metashape_r1_20261218"]["is_latest"] is False
    assert by_name["output_99_metashape_r1_20261221"]["is_latest"] is True


def test_made_date_from_report_and_fallback(tmp_path: Path):
    ws = tmp_path / "ws"
    od = _make_fake_output(ws, "output_T1_metashape_r1_20261221", "T1")
    made = datetime(2026, 12, 21, 16, 4, 5, tzinfo=timezone.utc)
    (od / "report.json").write_text(
        json.dumps({"status": "SUCCESS", "completed_at": made.isoformat(), "total_elapsed_sec": 253.62}), encoding="utf-8"
    )
    (od / "work" / "state.json").write_text('{"resumed_count": 3}', encoding="utf-8")
    # No date in report.json -> date of the newest deliverable, flagged as approximate
    od2 = _make_fake_output(ws, "output_T2_metashape_r1_20261221", "T2")
    old = datetime(2026, 11, 5, 9, 30).timestamp()
    for fp in od2.glob("*_textured.*"):
        os.utime(fp, (old, old))

    by_name = {p["folder_name"]: p for p in discover_backup_projects(ws)["projects"]}
    p1, p2 = by_name[od.name], by_name[od2.name]
    assert p1["made_at_str"] == made.astimezone().strftime("%d/%m/%Y %H:%M")
    assert (p1["made_source"], p1["made_elapsed_sec"], p1["made_resumed"]) == ("report", 253.6, True)
    assert p2["made_at_str"] == "05/11/2026 09:30"
    assert (p2["made_source"], p2["made_elapsed_sec"], p2["made_resumed"]) == ("file", None, False)

    dest = tmp_path / "dest"
    res = run_backup_batch(ws, dest, preset="deliver_only", mode="folder")
    assert {r["made_at_str"] for r in res["results"]} == {p1["made_at_str"], p2["made_at_str"]}
    manifest = json.loads((dest / od.name / "BACKUP_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["made_at"] == p1["made_at"]


def test_export_zip_store_and_folder_incremental(tmp_path: Path):
    workspace = tmp_path / "ws"
    od = _make_fake_output(workspace, "output_X1_metashape_r1_20261221", "X1")

    # 1) zip_store mode + smart fast compression + portable .bat + incremental skip
    dest_zip = tmp_path / "dest_zip"
    r1 = export_single_project(od, dest_zip, preset="post_edit", mode="zip_store")
    assert r1["status"] == "exported"
    zpath = Path(r1["dest_path"])
    assert zpath.is_file()
    with zipfile.ZipFile(zpath, "r") as zf:
        by_name = {info.filename: info for info in zf.infolist()}
        assert f"{od.name}/BACKUP_MANIFEST.json" in by_name
        assert f"{od.name}/X1_textured.glb" in by_name
        assert f"{od.name}/X1_textured.obj" in by_name
        # Binary files stay ZIP_STORED, text meshes/manifests use fast ZIP_DEFLATED
        assert by_name[f"{od.name}/X1_textured.glb"].compress_type == zipfile.ZIP_STORED
        assert by_name[f"{od.name}/X1_textured.obj"].compress_type == zipfile.ZIP_DEFLATED
        bat_txt = zf.read(f"{od.name}/X1_reexport_after_polish.bat").decode("utf-8")
        assert "%~dp0" in bat_txt and "-m core.blender_polish reexport" in bat_txt

    r2 = export_single_project(od, dest_zip, preset="post_edit", mode="zip_store")
    assert r2["status"] == "skipped_up_to_date"
    assert r2["copied_files"] == 0

    # 2) folder mode + portable .bat + incremental skip
    dest_dir = tmp_path / "dest_dir"
    f1 = export_single_project(od, dest_dir, preset="post_edit", mode="folder")
    assert f1["status"] == "exported"
    assert (dest_dir / od.name / "BACKUP_MANIFEST.json").is_file()
    assert (dest_dir / od.name / "X1_textured.glb").is_file()
    assert "%~dp0" in (dest_dir / od.name / "X1_reexport_after_polish.bat").read_text(encoding="utf-8")

    f2 = export_single_project(od, dest_dir, preset="post_edit", mode="folder")
    assert f2["status"] == "skipped_up_to_date"
    assert f2["copied_files"] == 0


def test_export_cancel_leaves_no_part_file(tmp_path: Path):
    workspace = tmp_path / "ws"
    od = _make_fake_output(workspace, "output_C1_metashape_r1_20261221", "C1")
    dest = tmp_path / "dest"
    cancel = threading.Event()
    cancel.set()

    res = export_single_project(od, dest, preset="cloud_edit", mode="zip_store", cancel_event=cancel)
    assert res["status"] == "cancelled"
    assert not list(dest.glob("*.part"))
    assert not list(dest.glob("*.zip"))


def test_validate_dest_dir_guards(tmp_path: Path):
    ws = tmp_path / "ws"
    od = _make_fake_output(ws, "output_A1_metashape_r1_20261221", "A1")

    ok_empty, _ = validate_dest_dir(ws, "   ")
    assert not ok_empty

    ok_root, _ = validate_dest_dir(ws, ws)
    assert not ok_root

    ok_inside, _ = validate_dest_dir(ws, od / "sub_backup")
    assert not ok_inside

    f = tmp_path / "not_a_dir.txt"
    f.write_text("hi", encoding="utf-8")
    ok_file, _ = validate_dest_dir(ws, f)
    assert not ok_file

    ok_good, err = validate_dest_dir(ws, tmp_path / "backup_out")
    assert ok_good and err == ""


def test_backup_job_manager_end_to_end(tmp_path: Path):
    ws = tmp_path / "ws"
    _make_fake_output(ws, "output_J1_metashape_r1_20261221", "J1")
    dest = tmp_path / "backup_dest"

    mgr = BackupJobManager(ws)
    ok, err = mgr.start(dest_dir=str(dest), preset="deliver_only", mode="zip_store", latest_only=True)
    assert ok and err == ""

    deadline = time.time() + 10.0
    while time.time() < deadline:
        st = mgr.snapshot()
        if not st["running"] and st["status"] != "idle":
            break
        time.sleep(0.05)

    st = mgr.snapshot()
    assert st["status"] == "done"
    assert st["done_count"] == 1
    assert (dest / "BACKUP_INDEX.json").is_file()
    assert mgr.is_allowed_open_dir(dest) is True
