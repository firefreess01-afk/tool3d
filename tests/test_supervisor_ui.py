"""Phase 4: final human approval bound to the judged version, outputs summary, supervisor tab + endpoints."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

import app_ui
from core import agent_tools, versioning
from tests.test_agent_tools import _box


def _finish(tmp_path: Path, verdict: str = "accept") -> Path:
    box, _, _ = _box(tmp_path)
    r = box.dispatch("finish_review", {"out_dir": "output_demo", "verdict": verdict, "summary": "Các check đạt."})
    assert r["ok"]
    return tmp_path / "output_demo"


def _report(od: Path) -> dict:
    return json.loads((od / agent_tools.SUPERVISOR_DIRNAME / "supervisor_report.json").read_text(encoding="utf-8"))


def test_finish_review_pins_judged_version(tmp_path: Path) -> None:
    od = _finish(tmp_path)
    rep = _report(od)
    latest = versioning.list_versions(od)[-1]
    assert rep["final_version"] == latest["version"] and latest["label"] == "supervisor_final"


def test_final_approve_records_decision(tmp_path: Path) -> None:
    od = _finish(tmp_path)
    judged = _report(od)["final_version"]
    r = app_ui._final_approve(od, "approved", "ok màu")
    assert r == {"ok": True, "human_approval": "approved", "version": judged}
    rep = _report(od)
    assert rep["human_approval"] == "approved" and rep["approved_version"] == judged and rep["approval_note"] == "ok màu"
    # no new version was created by the check itself
    assert versioning.list_versions(od)[-1]["version"] == judged


def test_final_approve_refused_after_files_changed(tmp_path: Path) -> None:
    od = _finish(tmp_path)
    Image.new("RGB", (64, 64), (10, 200, 10)).save(od / "demo_textured.png")
    with pytest.raises(ValueError, match="review lại"):
        app_ui._final_approve(od, "approved")
    assert _report(od)["human_approval"] == "pending"


def test_final_approve_input_errors(tmp_path: Path) -> None:
    od = _finish(tmp_path)
    with pytest.raises(ValueError):
        app_ui._final_approve(od, "maybe")
    (od / agent_tools.SUPERVISOR_DIRNAME / "supervisor_report.json").unlink()
    with pytest.raises(ValueError, match="Chưa có báo cáo"):
        app_ui._final_approve(od, "approved")


def test_outputs_summary_includes_supervisor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _finish(tmp_path, verdict="needs_review")
    monkeypatch.setattr(app_ui, "HARNESS_ROOT", tmp_path)
    item = next(o for o in app_ui._collect_outputs_summary() if o["name"] == "output_demo")
    assert item["supervisor"]["verdict"] == "needs_review"
    assert item["supervisor"]["human_approval"] == "pending"


def test_supervisor_log_lines_update_progress_step() -> None:
    jm = app_ui.JobManager()
    jm.job_kind = "supervisor"
    jm.init_steps([("supervise", "Claude giám sát & hậu kỳ")])
    jm.append_log('[Supervisor] Gọi tool `get_metrics` {"out_dir": "output_x"}')
    assert "get_metrics" in jm.current_stage
    jm.append_log("[Supervisor] ⏸ Chờ duyệt #a1: apply_fix — re-texture")
    assert "chờ người duyệt" in jm.current_stage


def _post(base: str, path: str, body: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_parse_target_size() -> None:
    assert app_ui._parse_target_size("rigid", None) is None  # STL gives the scale
    assert app_ui._parse_target_size("photo-only-thin", "315") == 315.0
    for bad in (None, "", "abc", 5, 9000):
        with pytest.raises(ValueError):
            app_ui._parse_target_size("photo-only-thin", bad)


def test_run_endpoints_require_size_for_photo_only() -> None:
    server = app_ui.create_server("127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        items = [{"artifact_id": "9351", "root_dir": "x", "mode": "photo-only-thin"}]
        code, data = _post(base, "/api/run/batch", {"items": items})
        assert code == 400 and "9351" in data["error"] and "kích thước" in data["error"]
        with urllib.request.urlopen(base + "/") as resp:
            html = resp.read().decode("utf-8")
        assert 'id="singleSizeMm"' in html and "target_size_mm: PHOTO_ONLY.has(mode)" in html
    finally:
        server.shutdown()
        server.server_close()


def test_supervisor_tab_and_endpoints() -> None:
    server = app_ui.create_server("127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(base + "/") as resp:
            html = resp.read().decode("utf-8")
        for marker in ('id="tab-supervisor"', "function runSupervisor", "function finalApprove", "/api/supervisor/final-approve"):
            assert marker in html
        # empty paths must not resolve to the harness folder ("" -> ".")
        code, data = _post(base, "/api/supervisor/final-approve", {"out_dir": "", "decision": "approved"})
        assert code == 400 and "error" in data
        code, _ = _post(base, "/api/versions/rollback", {"out_dir": "", "version": "v001"})
        assert code == 400
        for body in ({"kind": "review", "out_dir": ""}, {"kind": "review", "out_dir": "core"}, {"kind": "build", "input_dir": ""}):
            code, _ = _post(base, "/api/supervisor/run", body)
            assert code == 400, body
        code, _ = _post(base, "/api/supervisor/decide", {"id": "nope", "approve": True})
        assert code == 404
        with urllib.request.urlopen(base + "/api/supervisor/pending") as resp:
            assert json.loads(resp.read().decode("utf-8")) == {"pending": []}
    finally:
        server.shutdown()
        server.server_close()
