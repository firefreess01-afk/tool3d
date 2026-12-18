"""Tests for core.versioning, core.metrics, core.guardrails and core.safe_fix (no GPU / license needed)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core import guardrails, versioning
from core.metrics import compare_metrics, get_metrics
from core.safe_fix import run_guarded_fix

OBJ_TEXT = "mtllib demo_textured.mtl\nv 0 0 0\nv 100 0 0\nv 0 50 0\nv 0 0 20\nvt 0 0\nf 1/1 2/1 3/1\nf 1/1 3/1 4/1\n"


def _make_output(root: Path, artifact_type: str = "rigid-multiface", iou: float = 0.97) -> Path:
    d = root / "output_demo"
    d.mkdir(parents=True, exist_ok=True)
    (d / "demo_textured.obj").write_text(OBJ_TEXT, encoding="utf-8")
    (d / "demo_textured.mtl").write_text("newmtl m\nmap_Kd demo_textured.png\n", encoding="utf-8")
    tex = np.full((64, 64, 3), (180, 150, 120), dtype=np.uint8)
    tex[:8] = (20, 20, 20)  # some dark texels
    Image.fromarray(tex).save(d / "demo_textured.png")
    (d / "demo_textured.glb").write_bytes(b"glTF" + b"\x00" * 32)
    Image.new("RGB", (32, 32), (255, 0, 0)).save(d / "qa_6view_demo.png")  # QA render: not tracked
    report = {
        "status": "SUCCESS",
        "artifact_type": artifact_type,
        "photogrammetry_engine": "metashape",
        "poses_alignment_and_registration": [
            {"pose_id": "pose_1", "align": {"aligned_ratio": 1.0}, "registration": {"global_silhouette_iou": iou}},
        ],
        "stage4_texture_projection": {"uv_blend_reports": [{"painted_ratio": 0.99}]},
        "stage5_verification": {
            "face_count": 2,
            "verification": {"passed": True, "max_bbox_size_error_mm": 1e-6, "tolerance_bbox_mm": 0.01},
        },
    }
    (d / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return d


# ---------------------------------------------------------------- versioning


def test_snapshot_tracks_deliverables_and_skips_qa(tmp_path: Path) -> None:
    d = _make_output(tmp_path)
    m = versioning.snapshot_outputs(d, label="baseline")
    paths = {e["path"] for e in m["files"]}
    assert m["version"] == "v001" and m["is_baseline"]
    assert {"demo_textured.obj", "demo_textured.png", "demo_textured.mtl", "demo_textured.glb", "report.json"} <= paths
    assert "qa_6view_demo.png" not in paths


def test_snapshot_reuses_when_unchanged_and_dedups_blobs(tmp_path: Path) -> None:
    d = _make_output(tmp_path)
    versioning.snapshot_outputs(d, label="a")
    again = versioning.snapshot_outputs(d, label="b")
    assert again["reused"] and again["version"] == "v001"

    Image.new("RGB", (64, 64), (1, 2, 3)).save(d / "demo_textured.png")
    m2 = versioning.snapshot_outputs(d, label="c")
    assert m2["version"] == "v002"
    blobs = list((d / "_versions" / "blobs").iterdir())
    # 5 tracked files in v001 + only the changed texture added for v002
    assert len(blobs) == 6
    assert versioning.diff_versions(d, 1, 2)["changed"] == ["demo_textured.png"]


def test_rollback_restores_bytes_and_is_undoable(tmp_path: Path) -> None:
    d = _make_output(tmp_path)
    original = (d / "demo_textured.png").read_bytes()
    versioning.snapshot_outputs(d, label="baseline")
    Image.new("RGB", (64, 64), (9, 9, 9)).save(d / "demo_textured.png")
    damaged = (d / "demo_textured.png").read_bytes()

    res = versioning.rollback(d, "v001")
    assert (d / "demo_textured.png").read_bytes() == original
    assert res["restored_files"] == ["demo_textured.png"]
    # The damaged state was snapshotted first, so we can go back to it.
    versioning.rollback(d, res["pre_rollback_snapshot"])
    assert (d / "demo_textured.png").read_bytes() == damaged


def test_hash_cache_never_trusts_racy_or_small_entries(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(versioning, "_CACHE_MIN_BYTES", 1)  # exercise the cache on tiny test files
    f = tmp_path / "big.bin"
    f.write_bytes(b"A" * 100)
    cache: dict = {}
    sha_a = versioning._hash_with_cache(f, "big.bin", cache)
    st = f.stat()
    # Same size, same mtime, different content (two writes in one timestamp tick):
    f.write_bytes(b"B" * 100)
    import os

    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert versioning._hash_with_cache(f, "big.bin", cache) != sha_a  # racy entry -> re-hashed
    # An entry hashed well after the last modification is trusted.
    cache["big.bin"]["hashed_at_ns"] = st.st_mtime_ns + 10 * versioning._RACY_WINDOW_NS
    cache["big.bin"]["sha256"] = "cached"
    assert versioning._hash_with_cache(f, "big.bin", cache) == "cached"


def test_rollback_unknown_version_raises(tmp_path: Path) -> None:
    d = _make_output(tmp_path)
    with pytest.raises(versioning.VersioningError):
        versioning.rollback(d, "v009")


def test_prune_keeps_baseline_and_gcs_blobs(tmp_path: Path) -> None:
    d = _make_output(tmp_path)
    for i in range(5):
        Image.new("RGB", (64, 64), (i * 10, 0, 0)).save(d / "demo_textured.png")
        versioning.snapshot_outputs(d, label=f"s{i}", keep_last=0)
    removed = versioning.prune_versions(d, keep_last=2)
    names = [v["version"] for v in versioning.list_versions(d)]
    assert names == ["v001", "v004", "v005"]
    assert removed == ["v002", "v003"]
    referenced = set()
    for v in names:
        referenced |= {e["sha256"] for e in json.loads((d / "_versions" / v / "manifest.json").read_text())["files"]}
    assert {b.name for b in (d / "_versions" / "blobs").iterdir()} == referenced


# ---------------------------------------------------------------- metrics


def test_get_metrics_reads_report_and_texture(tmp_path: Path) -> None:
    d = _make_output(tmp_path)
    m = get_metrics(d)
    assert m["artifact_type"] == "rigid-multiface"
    assert m["registration"][0]["silhouette_iou"] == pytest.approx(0.97)
    assert m["geometry"]["verification_passed"] is True
    assert m["texture"]["painted_ratio"] == pytest.approx(0.99)
    assert m["texture_stats"]["dark_pct"] == pytest.approx(12.5, abs=0.5)
    assert m["files"]["master_obj"]["path"].endswith("demo_textured.obj")
    assert m["overall"] == "warn"  # 12.5% dark texels > 8% threshold


def test_get_metrics_without_report_fails_cleanly(tmp_path: Path) -> None:
    d = tmp_path / "empty"
    d.mkdir()
    m = get_metrics(d)
    assert m["overall"] == "fail"
    assert {c["key"] for c in m["checks"]} >= {"report", "master_obj"}


def test_metrics_prefers_post_warp_audit(tmp_path: Path) -> None:
    d = _make_output(tmp_path, artifact_type="soft-deformable", iou=0.66)
    rep = json.loads((d / "report.json").read_text())
    rg = rep["poses_alignment_and_registration"][0]["registration"]
    rg["silhouette_audit_pre_warp"] = {"median_iou": 0.65}
    rg["silhouette_audit"] = {"median_iou": 0.956, "min_iou": 0.9}
    (d / "report.json").write_text(json.dumps(rep))
    row = get_metrics(d, include_texture_stats=False)["registration"][0]
    assert row["silhouette_iou"] == pytest.approx(0.956) and row["post_warp"] is True


def test_compare_metrics_flags_regressions(tmp_path: Path) -> None:
    good = get_metrics(_make_output(tmp_path / "a", iou=0.97))
    bad = get_metrics(_make_output(tmp_path / "b", iou=0.80))
    cmp = compare_metrics(good, bad)
    assert cmp["regressed"]
    assert "silhouette_iou:pose_1" in cmp["regressions"]
    assert not compare_metrics(good, good)["regressed"]


# ---------------------------------------------------------------- guardrails


def test_check_action_whitelist_and_bounds() -> None:
    assert guardrails.check_action("run_despill_fringe", {"strength": 0.5}, "rigid") == {"bg_mode": "auto", "strength": 0.5}
    with pytest.raises(guardrails.GuardrailViolation):
        guardrails.check_action("rm_rf", {}, "rigid")
    with pytest.raises(guardrails.GuardrailViolation):
        guardrails.check_action("run_despill_fringe", {"strength": 5}, "rigid")
    with pytest.raises(guardrails.GuardrailViolation):
        guardrails.check_action("run_despill_fringe", {"bg_mode": "red"}, "rigid")
    with pytest.raises(guardrails.GuardrailViolation):
        guardrails.check_action("run_delight", {"unexpected": 1}, "rigid")


@pytest.mark.parametrize("atype", sorted(guardrails.SOFT_OR_THIN_TYPES))
def test_close_holes_blocked_on_cloth(atype: str) -> None:
    with pytest.raises(guardrails.GuardrailViolation):
        guardrails.check_action("run_close_holes", {}, atype)


@pytest.mark.parametrize("action", sorted(guardrails.RETEXTURE_ACTIONS))
@pytest.mark.parametrize("atype", sorted(guardrails.PHOTO_ONLY_TYPES))
def test_retexture_blocked_without_stl(action: str, atype: str) -> None:
    with pytest.raises(guardrails.GuardrailViolation):
        guardrails.check_action(action, {}, atype)


def test_handoff_limits() -> None:
    assert guardrails.check_mask_erode("photo-only-thin", 6) == 6
    with pytest.raises(guardrails.GuardrailViolation):
        guardrails.check_mask_erode("photo-only-thin", 7)
    assert guardrails.check_mask_erode("rigid", 20) == 20
    assert guardrails.check_wb_clamp(-0.04) == -0.04
    with pytest.raises(guardrails.GuardrailViolation):
        guardrails.check_wb_clamp(0.05)


def test_obj_fingerprint_and_retexture_tolerance(tmp_path: Path) -> None:
    p = tmp_path / "a.obj"
    p.write_text(OBJ_TEXT, encoding="utf-8")
    fp = guardrails.obj_geometry_fingerprint(p, chunk_lines=2)
    assert fp["vertex_count"] == 4
    assert fp["bbox_max"] == [100.0, 50.0, 20.0]
    moved = dict(fp, bbox_max=[100.02, 50.0, 20.0])
    assert guardrails.verify_geometry_preserved("run_retexture_high_sharpness", "rigid", None, None, fp, fp)["ok"]
    assert not guardrails.verify_geometry_preserved("run_retexture_high_sharpness", "rigid", None, None, fp, moved)["ok"]


# ---------------------------------------------------------------- safe_fix


def test_guarded_fix_keeps_texture_improvement(tmp_path: Path) -> None:
    d = _make_output(tmp_path)

    def _brighten(_params: dict) -> bool:
        Image.new("RGB", (64, 64), (180, 150, 120)).save(d / "demo_textured.png")
        return True

    res = run_guarded_fix(d, "run_delight", {}, "rigid-multiface", _brighten)
    assert res["ok"] and res["kept"] and not res["rolled_back"]
    assert "texture_dark_pct" in res["comparison"]["improvements"]
    assert [v["label"] for v in versioning.list_versions(d)] == ["before_run_delight", "after_run_delight"]


def test_guarded_fix_rolls_back_when_master_geometry_touched(tmp_path: Path) -> None:
    d = _make_output(tmp_path)
    tex_before = (d / "demo_textured.png").read_bytes()

    def _bad(_params: dict) -> bool:
        Image.new("RGB", (64, 64), (0, 0, 255)).save(d / "demo_textured.png")
        (d / "demo_textured.obj").write_text(OBJ_TEXT.replace("v 100 0 0", "v 101 0 0"), encoding="utf-8")
        return True

    res = run_guarded_fix(d, "run_despill_fringe", {}, "rigid-multiface", _bad)
    assert not res["ok"] and res["rolled_back"]
    assert (d / "demo_textured.obj").read_text(encoding="utf-8") == OBJ_TEXT
    assert (d / "demo_textured.png").read_bytes() == tex_before


def test_guarded_fix_rolls_back_on_failure_and_blocks_disallowed(tmp_path: Path) -> None:
    d = _make_output(tmp_path, artifact_type="thin-2sided")
    tex_before = (d / "demo_textured.png").read_bytes()

    def _crash(_params: dict) -> bool:
        (d / "demo_textured.png").write_bytes(b"partial")
        raise RuntimeError("Blender crashed")

    res = run_guarded_fix(d, "run_delight", {}, "thin-2sided", _crash)
    assert res["rolled_back"] and (d / "demo_textured.png").read_bytes() == tex_before

    called = []
    blocked = run_guarded_fix(d, "run_close_holes", {}, "thin-2sided", lambda p: called.append(p) or True)
    assert blocked["blocked"] and not called
