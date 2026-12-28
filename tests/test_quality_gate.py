import json
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import app_ui
from core import night_queue, quality_gate as qg
from core.state import PipelineState

GOOD = {"views": 6, "iou": 0.97, "ncc": 0.85, "far": 0.0, "sharp": 0.68, "shift": 1.0, "tint": 0.03, "tiles": 200}


@pytest.fixture(autouse=True)
def _disarm():
    yield
    qg.arm({})


def _judge(pose=None, mode="rigid", poses=None, **metrics):
    m = {"artifact_type": mode, "checks": [], "registration": [], **metrics}
    return qg.judge(m, {"poses": poses or {"pose_1": {**GOOD, **(pose or {})}}}, dict(qg.DEFAULTS))


@pytest.mark.parametrize("pose, word", [
    ({}, None), ({"iou": 0.3}, "khối"), ({"ncc": 0.52}, "họa tiết không giống"), ({"far": 0.38}, "lệch chỗ"),
    ({"sharp": 0.4}, "mờ"), ({"tint": 0.4}, "màu"),
])
def test_each_photo_measure_gives_its_own_reason(pose, word):
    bad, _ = _judge(pose)
    assert (bad == []) if word is None else (len(bad) == 1 and word in bad[0])


def test_soft_back_pose_is_not_judged_but_mentioned():
    poses = {"pose_1": GOOD, "pose_2": {**GOOD, "iou": 0.3}}
    bad, notes = _judge(mode="soft-deformable", poses=poses)
    assert bad == [] and "pose_2" in notes[0]
    assert _judge(mode="thin-2sided", poses=poses)[0]


def test_without_photos_the_outline_from_the_report_is_used():
    m = {"artifact_type": "rigid", "checks": [], "registration": [{"pose": "pose_1", "aligned_ratio": 0.7, "silhouette_iou": 0.6}]}
    bad, notes = qg.judge(m, {"ok": False, "reason": "x"}, dict(qg.DEFAULTS))
    assert len(bad) == 2 and "Chưa so được" in notes[0]


def test_bad_stage_stops_only_when_armed_and_resume_goes_past_it(tmp_path):
    st = PipelineState.load_or_create(tmp_path, tmp_path / "a.stl", tmp_path, tmp_path)
    st.mark_stage_done("stage2_align", {"aligned_ratio": 0.2})
    qg.arm({"quality_gate": {"enabled": True}})
    st.mark_stage_done("stage2_align", {"aligned_ratio": 0.95})
    st.mark_stage_done("stage3_register_pose_joint", {"silhouette_audit": {"median_iou": 0.0}})  # the pipeline has its own way out
    with pytest.raises(qg.QualityStop, match="20%"):
        st.mark_stage_done("stage2_align_pose_2", {"aligned_ratio": 0.2})
    with pytest.raises(qg.QualityStop, match="Khớp khối"):
        st.mark_stage_done("stage3", {"silhouette_audit": {"median_iou": 0.28}})
    again = PipelineState.load_or_create(tmp_path, tmp_path / "a.stl", tmp_path, tmp_path, resume=True)
    assert again.is_stage_done("stage2_align_pose_2")


def test_empty_masks_stop_the_build(tmp_path):
    ph, mk = tmp_path / "jpg", tmp_path / "mask"
    ph.mkdir(), mk.mkdir()
    for i in range(10):
        Image.new("RGB", (60, 40)).save(ph / f"{i}.jpg")
        a = np.zeros((40, 60), np.uint8)
        a[10:20, 10:30] = 255 if i >= 4 else 0
        Image.fromarray(a).save(mk / f"{i}_mask.png")
    qg.check_masks([(ph, mk)])  # not armed
    qg.arm({"quality_gate": {"enabled": True}})
    with pytest.raises(qg.QualityStop, match="4/10"):
        qg.check_masks([(ph, mk)])
    qg.check_masks([(ph, None)])


def test_unfinished_queue_continues_only_the_half_done_item(tmp_path):
    body = {"resume": False, "items": [{"artifact_id": k} for k in "abc"]}
    night_queue.start(tmp_path, body)
    night_queue.began(tmp_path, 0, tmp_path / "output_a")
    night_queue.mark(tmp_path, 0)
    night_queue.began(tmp_path, 1, tmp_path / "output_b")
    left = night_queue.pending(tmp_path)
    assert left["names"] == ["b", "c"] and left["body"]["resume"] is False
    assert left["body"]["items"][0]["resume_dir"].endswith("output_b") and "resume_dir" not in left["body"]["items"][1]
    night_queue.mark(tmp_path, 1), night_queue.mark(tmp_path, 2)
    assert night_queue.pending(tmp_path) is None


def _run_queue(monkeypatch, tmp_path, codes, free=500.0, verdicts=None):
    """Chay hang doi that cua panel, chi thay lenh dung bang ma tra ve cho san."""
    import threading
    import urllib.request

    from tests.test_batch_and_ui import _write_binary_stl_box, _write_dummy_photo_and_mask

    root = tmp_path / "harness"
    root.mkdir()
    (root / "config.yaml").write_text("quality_gate: {enabled: true}\n", encoding="utf-8")
    items = []
    for name in codes:
        d = tmp_path / "in" / name
        _write_binary_stl_box(d / "a.stl", (100.0, 90.0, 80.0))
        _write_dummy_photo_and_mask(d / "jpg" / "1.jpg", d / "mask" / "1.png")
        items.append({"artifact_id": name, "root_dir": str(d), "mode": "rigid"})
    monkeypatch.setattr(app_ui, "HARNESS_ROOT", root)
    monkeypatch.setattr(app_ui, "JOBS", app_ui.JobManager())
    monkeypatch.setattr(night_queue, "free_gb", lambda p: free)
    ran = []

    def fake(self, cmd, cwd, timeout_sec=0):
        if "core.quality_gate" in cmd:
            v = (verdicts or {}).get(Path(cmd[-1]).name.split("_")[1], "ok")
            qg.save(Path(cmd[-1]), v, [] if v == "ok" else ["texture mờ"])
            return 0
        if any(str(c).endswith("main.py") for c in cmd):
            name = Path(cmd[cmd.index("--out") + 1]).name.split("_")[1]
            ran.append(name)
            if codes[name] == "boom":
                raise OSError("hỏng")
            if codes[name] == 3:
                qg.save(Path(cmd[cmd.index("--out") + 1]), "stopped", ["Mask rỗng"])
            return codes[name]
        return 0

    monkeypatch.setattr(app_ui.JobManager, "_run_subprocess", fake)
    srv = app_ui.create_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}/api/run/batch", method="POST",
                                     data=json.dumps({"items": items, "render_qa": False, "export_blend_polish": False}).encode(),
                                     headers={"Content-Type": "application/json"})
        assert json.load(urllib.request.urlopen(req))["started"]
        for _ in range(200):
            if not app_ui.JOBS.is_running():
                break
            time.sleep(0.05)
    finally:
        srv.shutdown()
    return ran, {r["artifact_id"]: r["status"] for r in app_ui.JOBS.last_records}, root


def test_queue_survives_a_broken_item_and_marks_doubtful_ones(tmp_path, monkeypatch):
    ran, st, root = _run_queue(monkeypatch, tmp_path, {"A": 0, "B": "boom", "C": 3, "D": 1, "E": 0}, verdicts={"E": "review"})
    assert ran == list("ABCDE")
    assert st == {"A": "SUCCESS", "B": "FAILED", "C": "NEEDS_REVIEW", "D": "FAILED", "E": "NEEDS_REVIEW"}
    assert night_queue.pending(root) is None
    assert "Mask rỗng" in (root / "batch_summary.csv").read_text(encoding="utf-8-sig")


def test_queue_stops_before_the_disk_is_full_and_can_continue(tmp_path, monkeypatch):
    ran, st, root = _run_queue(monkeypatch, tmp_path, {"A": 0, "B": 0}, free=12.0)
    assert ran == [] and st == {} and night_queue.pending(root)["names"] == ["A", "B"]
