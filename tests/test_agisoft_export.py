"""Editable Agisoft hand-off project: source discovery, photo links, manifest, backup, driver."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from core import agisoft_export as ax


def _pose_dir(d: Path, photos: list[Path], bad: list[str] | None = None, scale: float = 2.0) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "project.psx").write_text("<document/>", encoding="utf-8")
    cams = [
        {"label": p.stem, "photo_path": str(p), "aligned": True, "enabled": True, "transform_c2w": None}
        for p in photos
    ]
    (d / "cameras.json").write_text(json.dumps({"cameras": cams}), encoding="utf-8")
    T = np.eye(4)
    T[:3, :3] *= scale
    T[:3, 3] = [1.0, 2.0, 3.0]
    np.save(str(d / "T_ms_to_stl.npy"), T)
    (d / "camera_iou.json").write_text(json.dumps({"bad_cameras": bad or []}), encoding="utf-8")
    return d


def _photos(folder: Path, names: list[str], content: bytes = b"jpg") -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for n in names:
        p = folder / n
        p.write_bytes(content + n.encode())
        out.append(p)
    return out


def _out_dir(tmp_path: Path) -> tuple[Path, Path]:
    out = tmp_path / "output_X_metashape_r1"
    out.mkdir(parents=True)
    obj = out / "X_metashape_r1_textured.obj"
    obj.write_text("v 0 0 0\n", encoding="utf-8")
    return out, obj


def _report(at: str | None, obj: Path, poses: list[str] | None = None, engine: str = "metashape") -> dict:
    rep = {
        "photogrammetry_engine": engine,
        "outputs": {"final_obj": str(obj)},
        "stage1_stl_reference": {"orig_bbox_min": [0, 0, 0], "orig_bbox_max": [10, 20, 30]},
    }
    if at:
        rep["artifact_type"] = at
    else:
        rep["stage3_registration"] = {}
    if poses:
        rep["poses_alignment_and_registration"] = [{"pose_id": p} for p in poses]
    return rep


def test_project_name_strips_textured_suffix():
    assert ax.project_name_for(Path("8305-13_metashape_r3_20261212_textured.obj")) == "8305-13_metashape_r3_20261212"
    assert ax.project_name_for(Path("model.obj")) == "model"


def test_discover_joint_rigid_multiface(tmp_path):
    out, obj = _out_dir(tmp_path)
    ph = _photos(tmp_path / "in", ["a.jpg", "b.jpg"])
    _pose_dir(out / "work" / "pose_joint", ph, bad=["b"])
    found = ax.discover_export_sources(out, _report("rigid-multiface", obj, ["pose_joint"]))
    assert found["supported"], found
    (src,) = found["sources"]
    assert src["label"] == "Tất cả tư thế"
    assert src["bad_cameras"] == ["b"]
    assert np.allclose(np.asarray(src["T_ms_to_stl"])[:3, 3], [1, 2, 3])
    assert found["expected_bbox_max"] == [10, 20, 30]


def test_discover_per_pose_and_single_rigid(tmp_path):
    out, obj = _out_dir(tmp_path)
    ph = _photos(tmp_path / "in", ["a.jpg"])
    _pose_dir(out / "work" / "pose_1", ph)
    _pose_dir(out / "work" / "pose_2", ph)
    found = ax.discover_export_sources(out, _report("thin-2sided", obj, ["pose_1", "pose_2"]))
    assert [s["label"] for s in found["sources"]] == ["Tư thế 1 (pose_1)", "Tư thế 2 (pose_2)"]

    out2, obj2 = _out_dir(tmp_path / "single")
    _pose_dir(out2 / "work", ph)
    found2 = ax.discover_export_sources(out2, _report(None, obj2))
    assert found2["supported"] and found2["artifact_type"] == "rigid"


@pytest.mark.parametrize("pose_dir", ["pose_merged", "pose_dots"])
def test_discover_photo_only_rigid_uses_merged_or_dots(tmp_path, pose_dir):
    out, obj = _out_dir(tmp_path)
    ph = _photos(tmp_path / "in", ["a.jpg"])
    _pose_dir(out / "work" / pose_dir, ph)
    np.save(str(out / "work" / "T_ms_to_stl.npy"), np.eye(4))
    found = ax.discover_export_sources(out, _report("photo-only-rigid", obj))
    assert found["supported"], found
    assert found["sources"][0]["pose_id"] == pose_dir


@pytest.mark.parametrize(
    "at,engine,expect",
    [("photo-only-soft", "metashape", "photo-only-soft"), ("rigid-multiface", "realityscan", "realityscan")],
)
def test_discover_unsupported(tmp_path, at, engine, expect):
    out, obj = _out_dir(tmp_path)
    found = ax.discover_export_sources(out, _report(at, obj, ["pose_1"], engine=engine))
    assert not found["supported"]
    assert expect in found["reason"]


def test_discover_missing_project_is_reported(tmp_path):
    out, obj = _out_dir(tmp_path)
    found = ax.discover_export_sources(out, _report("rigid-multiface", obj, ["pose_joint"]))
    assert not found["supported"]
    assert "project.psx" in found["reason"]


def test_link_photos_hardlinks_and_prefixes_name_clashes(tmp_path):
    ph1 = _photos(tmp_path / "p1", ["DSC1.JPG", "DSC2.JPG"], b"one")
    ph2 = _photos(tmp_path / "p2", ["DSC1.JPG"], b"two")
    srcs = [
        {"pose_id": "pose_1", "cameras_json": str(_pose_dir(tmp_path / "w1", ph1) / "cameras.json")},
        {"pose_id": "pose_2", "cameras_json": str(_pose_dir(tmp_path / "w2", ph2) / "cameras.json")},
    ]
    jpg = tmp_path / "out" / "jpg"
    path_map, stats = ax.link_photos(srcs, jpg)
    assert sorted(p.name for p in jpg.iterdir()) == ["DSC1.JPG", "DSC2.JPG", "pose_2_DSC1.JPG"]
    assert stats["linked"] + stats["copied"] == 3
    assert (jpg / "pose_2_DSC1.JPG").read_bytes() == ph2[0].read_bytes()
    assert path_map[os.path.normcase(os.path.abspath(ph2[0]))].endswith("pose_2_DSC1.JPG")
    # second export reuses the links instead of duplicating them
    _, stats2 = ax.link_photos(srcs, jpg)
    assert stats2["reused"] == 3 and len(list(jpg.iterdir())) == 3


def test_link_photos_uses_restored_jpg_when_originals_are_gone(tmp_path):
    out = tmp_path / "output_X"
    (out / "jpg").mkdir(parents=True)
    (out / "jpg" / "DSC1.JPG").write_bytes(b"photo")
    cams = tmp_path / "cameras.json"
    cams.write_text(json.dumps({"cameras": [{"photo_path": "X:/may_cu/DSC1.JPG"}, {"photo_path": "X:/may_cu/DSC2.JPG"}]}),
                    encoding="utf-8")
    path_map, stats = ax.link_photos([{"cameras_json": str(cams), "pose_id": "pose_1"}], out / "jpg")
    assert [Path(p).name for p in path_map.values()] == ["DSC1.JPG"]
    assert stats["reused"] == 1 and stats["missing"] == 1


def test_manifest_and_merge_flag(tmp_path):
    out, obj = _out_dir(tmp_path)
    ph = _photos(tmp_path / "in", ["a.jpg"])
    _pose_dir(out / "work" / "pose_1", ph, bad=["a"])
    _pose_dir(out / "work" / "pose_2", ph)
    found = ax.discover_export_sources(out, _report("rigid-multiface", obj, ["pose_1", "pose_2"]))
    man = ax.build_manifest(out, found, {}, {"build_dense": True})
    assert Path(man["out_psx"]).name == "X_metashape_r1.psx"
    assert Path(man["jpg_dir"]) == (out / "jpg").resolve()
    assert man["merge_chunks"] is True and man["build_dense"] is True
    assert man["chunks"][0]["bad_cameras"] == ["a"]
    assert man["final_model"]["expected_bbox_min"] == [0, 0, 0]


def _fake_project(out_psx: Path) -> None:
    out_psx.write_text("<document/>", encoding="utf-8")
    (out_psx.with_suffix(".files") / "0").mkdir(parents=True, exist_ok=True)
    (out_psx.with_suffix(".files") / "0" / "chunk.zip").write_bytes(b"x")


def test_backup_replaces_untouched_export_but_keeps_manual_edits(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    psx = tmp_path / "X.psx"
    _fake_project(psx)
    ax.write_export_stamp(psx, work)
    assert ax.backup_existing_project(psx, work) is None
    assert not psx.exists() and not psx.with_suffix(".files").exists()

    _fake_project(psx)
    ax.write_export_stamp(psx, work)
    later = time.time() + 5
    os.utime(psx.with_suffix(".files") / "0" / "chunk.zip", (later, later))  # operator saved in Metashape
    bak = ax.backup_existing_project(psx, work)
    assert bak is not None and (bak / "X.psx").is_file() and (bak / "X.files").is_dir()
    assert not psx.exists()


def test_export_driver_runs_script_and_stamps(tmp_path, monkeypatch):
    out, obj = _out_dir(tmp_path)
    ph = _photos(tmp_path / "in", ["a.jpg"])
    _pose_dir(out / "work" / "pose_joint", ph)
    rep = _report("rigid-multiface", obj, ["pose_joint"])
    exe = tmp_path / "metashape.exe"
    exe.write_bytes(b"")
    calls = []

    def fake_run(metashape_exe, script_path, script_args, timeout_seconds, logger):
        calls.append(script_args)
        man = json.loads(Path(script_args[1]).read_text(encoding="utf-8"))
        _fake_project(Path(man["out_psx"]))
        Path(script_args[3]).write_text(json.dumps({"final_model": {"bbox_error_mm": 0.0}}), encoding="utf-8")

    import core.orchestrator as orch

    monkeypatch.setattr(orch, "_run_metashape_script", fake_run)
    res = ax.export_agisoft_project(out, {"agisoft_project": {"export": True}}, report=rep, metashape_exe=exe)
    assert res["exported"], res
    assert Path(res["project_psx"]).name == "X_metashape_r1.psx"
    assert (out / "jpg" / "a.jpg").is_file()
    assert (out / "work" / ax.STAMP_NAME).is_file()
    assert res["final_model"]["bbox_error_mm"] == 0.0

    # re-export right away: the untouched project is replaced, no backup folder
    res2 = ax.export_agisoft_project(out, {"agisoft_project": {"export": True}}, report=rep, metashape_exe=exe)
    assert res2["exported"] and res2["backup_of_previous"] is None
    assert len(calls) == 2

    off = ax.export_agisoft_project(out, {"agisoft_project": {"export": False}}, report=rep, metashape_exe=exe)
    assert off["exported"] is False and len(calls) == 2


def test_export_driver_never_raises(tmp_path):
    out, obj = _out_dir(tmp_path)
    res = ax.export_agisoft_project(out, {}, report=_report("rigid-multiface", obj, ["pose_joint"]))
    assert res["exported"] is False


def test_panel_override_maps_agisoft_options(tmp_path):
    import yaml

    from app_ui import _write_override_config

    p = _write_override_config(tmp_path / "out", {"export_agisoft": False, "agisoft_dense": True})
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert cfg["agisoft_project"] == {**cfg["agisoft_project"], "export": False, "build_dense": True}


def test_export_finds_files_after_harness_folder_moved(tmp_path):
    old = Path("Z:/cu/stl-tex-harness")
    out = tmp_path / "output_A_r2"
    photo = tmp_path / "output_A_r1" / "work" / "jpg" / "DSC1.JPG"
    photo.parent.mkdir(parents=True)
    photo.write_bytes(b"x")
    out.mkdir()
    obj = out / "A_textured.obj"
    obj.write_text("v 0 0 0\n", encoding="utf-8")
    assert ax.relocate(old / "output_A_r2" / obj.name, tmp_path) == obj
    cams = out / "cameras.json"
    ph = str(old / "output_A_r1/work/jpg/DSC1.JPG")
    cams.write_text(json.dumps({"cameras": [{"photo_path": ph}]}), encoding="utf-8")
    path_map, stats = ax.link_photos([{"cameras_json": str(cams), "pose_id": "pose_1"}], out / "jpg")
    assert stats["missing"] == 0 and (out / "jpg" / "DSC1.JPG").is_file()
    assert list(path_map) == [ax._norm(ph)]


def test_merged_chunk_gets_masks_of_every_pose(monkeypatch):
    """mergeChunks leaves one mask set per pose with only the first active; all must end up in it."""
    import importlib.util
    import sys
    import types

    monkeypatch.setitem(sys.modules, "Metashape", types.ModuleType("Metashape"))
    spec = importlib.util.spec_from_file_location("ms_export_project_test", ax.EXPORT_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cams = [types.SimpleNamespace(name=n, mask=None) for n in "abc"]
    cams[0].mask = "mask-a"

    class MaskSet:
        def __init__(self, items):
            self.items_ = items

        def keys(self):
            return [c for c, _ in self.items_]

        def __getitem__(self, cam):
            return next(m for c, m in self.items_ if c is cam)

    chunk = types.SimpleNamespace(cameras=cams, mask_sets=[MaskSet([(cams[0], "mask-a")]), MaskSet([(cams[1], "mask-b")])])
    assert mod.join_mask_sets(chunk) == 0
    assert [c.mask for c in cams] == ["mask-a", "mask-b", None]  # c never had a mask
