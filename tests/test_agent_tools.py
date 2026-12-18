"""Tests for core.agent_tools (tool schemas, validation, approval, budgets, audit) with a fake executor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from core import agent_tools, versioning
from core.agent_tools import Budget, ToolBox, validate_schema
from tests.test_versioning_guardrails import _make_output


class FakeExecutor:
    def __init__(self, root: Path, fix_effect=None) -> None:
        self.root = root
        self.fix_calls: list[tuple[str, dict]] = []
        self.pipeline_calls: list[dict] = []
        self.fix_effect = fix_effect

    def run_fix(self, out_dir: Path, action: str, params: dict[str, Any]) -> bool:
        self.fix_calls.append((action, params))
        if self.fix_effect:
            self.fix_effect(out_dir)
        return True

    def run_pipeline(self, input_dir, mode, engine, resume, mask_erode_px, target_size_mm=None) -> dict[str, Any]:
        self.pipeline_calls.append(
            {"input_dir": str(input_dir), "mode": mode, "engine": engine, "erode": mask_erode_px, "size": target_size_mm}
        )
        out = _make_output(self.root / "_new", artifact_type=mode)
        dest = self.root / "output_new"
        out.rename(dest)
        return {"ok": True, "out_dir": str(dest), "exit_code": 0}


def _box(tmp_path: Path, approve: bool = False, **kw) -> tuple[ToolBox, FakeExecutor, list]:
    _make_output(tmp_path)  # -> tmp_path/output_demo
    ex = FakeExecutor(tmp_path, kw.pop("fix_effect", None))
    asked: list = []

    def approver(tool, args, reason):
        asked.append((tool, reason))
        return approve

    box = ToolBox(tmp_path, ex, approver=approver, audit_path=tmp_path / "audit.jsonl", **kw)
    return box, ex, asked


def _brighten(out_dir: Path) -> None:
    Image.new("RGB", (64, 64), (180, 150, 120)).save(out_dir / "demo_textured.png")


def test_definitions_are_well_formed(tmp_path: Path) -> None:
    box, _, _ = _box(tmp_path)
    defs = box.definitions()
    names = [d["name"] for d in defs]
    assert len(names) == len(set(names)) == 12
    for d in defs:
        s = d["input_schema"]
        assert s["type"] == "object" and s["additionalProperties"] is False
        assert set(s["required"]) <= set(s["properties"])
        assert len(d["description"]) > 30
        json.dumps(d)  # serializable


def test_validate_schema_rejects_bad_input() -> None:
    schema = agent_tools._obj({"n": {"type": "integer", "minimum": 1}, "e": {"type": "string", "enum": ["a"]}}, ["n"])
    validate_schema({"n": 2, "e": "a"}, schema)
    for bad in ({}, {"n": 0}, {"n": True}, {"n": 1, "e": "b"}, {"n": 1, "x": 1}):
        with pytest.raises(agent_tools.ToolInputError):
            validate_schema(bad, schema)


def test_observe_tools(tmp_path: Path) -> None:
    box, _, _ = _box(tmp_path)
    lo = box.dispatch("list_outputs", {})
    assert lo["ok"] and lo["outputs"][0]["out_dir"] == "output_demo"
    gm = box.dispatch("get_metrics", {"out_dir": "output_demo"})
    assert gm["ok"] and gm["metrics"]["artifact_type"] == "rigid-multiface"
    assert box.dispatch("list_versions", {"out_dir": "output_demo"})["versions"] == []


def test_out_dir_must_stay_inside_harness(tmp_path: Path) -> None:
    box, _, _ = _box(tmp_path)
    for bad in ("..", "../output_demo", str(tmp_path.parent), "work", "output_missing"):
        r = box.dispatch("get_metrics", {"out_dir": bad})
        assert not r["ok"] and "Tham số không hợp lệ" in r["error"], bad


def test_unknown_tool_and_bad_args_return_errors(tmp_path: Path) -> None:
    box, _, _ = _box(tmp_path)
    assert "Không có tool" in box.dispatch("delete_everything", {})["error"]
    r = box.dispatch("apply_fix", {"out_dir": "output_demo", "action": "rm_rf", "rationale": "x"})
    assert not r["ok"] and "không thuộc" in r["error"]


def test_apply_texture_fix_runs_without_approval_and_versions(tmp_path: Path) -> None:
    box, ex, asked = _box(tmp_path, fix_effect=_brighten)
    r = box.dispatch("apply_fix", {"out_dir": "output_demo", "action": "run_delight", "rationale": "bóng đổ mặt bên"})
    assert r["ok"] and r["kept"] and not asked
    assert ex.fix_calls == [("run_delight", {})]
    assert [v["label"] for v in versioning.list_versions(tmp_path / "output_demo")] == ["before_run_delight", "after_run_delight"]


def test_retexture_needs_approval_and_consumes_gpu_budget(tmp_path: Path) -> None:
    box, ex, asked = _box(tmp_path, approve=False)
    args = {"out_dir": "output_demo", "action": "run_retexture_high_sharpness", "rationale": "texture mờ"}
    r = box.dispatch("apply_fix", args)
    assert r.get("denied") and not ex.fix_calls and asked
    assert box.budget.gpu_jobs == 0  # denied calls do not consume GPU budget


def test_guardrail_block_reaches_model(tmp_path: Path) -> None:
    box, ex, _ = _box(tmp_path)
    rep = tmp_path / "output_demo" / "report.json"
    data = json.loads(rep.read_text())
    data["artifact_type"] = "thin-2sided"
    rep.write_text(json.dumps(data))
    r = box.dispatch("apply_fix", {"out_dir": "output_demo", "action": "run_close_holes", "rationale": "lỗ"})
    assert not r["ok"] and r["error"].startswith("Guardrail") and not ex.fix_calls


def test_fix_budget_and_stop_flag(tmp_path: Path) -> None:
    stop = {"v": False}
    box, ex, _ = _box(tmp_path, budget=Budget(max_fix_calls=1), stop_flag=lambda: stop["v"])
    a = {"out_dir": "output_demo", "action": "run_view_obj_export", "rationale": "glb"}
    assert box.dispatch("apply_fix", a)["ok"]
    assert "Hết ngân sách" in box.dispatch("apply_fix", a)["error"]
    stop["v"] = True
    assert "dừng" in box.dispatch("list_outputs", {})["error"]


def test_run_pipeline_requires_approval_and_size_for_photo_only(tmp_path: Path) -> None:
    inp = tmp_path / "input_9351"
    inp.mkdir()
    box, ex, asked = _box(tmp_path, approve=True)
    r = box.dispatch("run_pipeline", {"input_dir": str(inp), "mode": "photo-only-thin", "rationale": "khăn"})
    assert not r["ok"] and "target_size_mm" in r["error"] and not ex.pipeline_calls
    r = box.dispatch(
        "run_pipeline",
        {"input_dir": str(inp), "mode": "photo-only-thin", "target_size_mm": 315.0, "mask_erode_px": 9, "rationale": "khăn"},
    )
    assert not r["ok"] and "Guardrail" in r["error"]  # erode > 6 px on photo-only
    r = box.dispatch(
        "run_pipeline",
        {"input_dir": str(inp), "mode": "photo-only-thin", "target_size_mm": 315.0, "mask_erode_px": 4, "rationale": "khăn"},
    )
    assert r["ok"] and r["out_dir"] == "output_new" and "checks" in r
    assert ex.pipeline_calls[-1]["size"] == 315.0 and asked
    assert versioning.list_versions(tmp_path / "output_new")[0]["label"] == "pipeline_output"


def test_review_and_finish_write_reports_and_audit(tmp_path: Path) -> None:
    box, _, _ = _box(tmp_path)
    box.dispatch("request_human_review", {"out_dir": "output_demo", "reason": "IoU thấp", "questions": ["Chụp lại?"]})
    r = box.dispatch("finish_review", {"out_dir": "output_demo", "verdict": "needs_review", "summary": "IoU tư thế 2 thấp"})
    assert r["ok"] and r["human_approval"] == "pending"
    sup = tmp_path / "output_demo" / agent_tools.SUPERVISOR_DIRNAME
    rep = json.loads((sup / "supervisor_report.json").read_text(encoding="utf-8"))
    assert rep["verdict"] == "needs_review" and rep["human_approval"] == "pending"
    assert json.loads((sup / "review_request.json").read_text(encoding="utf-8"))["status"] == "pending"
    lines = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["tool"] for x in lines] == ["request_human_review", "finish_review"]
    # supervisor files are not deliverables: not tracked by snapshots
    assert all(not e["path"].startswith("_supervisor") for e in versioning.snapshot_outputs(tmp_path / "output_demo", "x")["files"])


def test_rollback_tool_needs_approval(tmp_path: Path) -> None:
    box, _, asked = _box(tmp_path, approve=True, fix_effect=_brighten)
    box.dispatch("apply_fix", {"out_dir": "output_demo", "action": "run_delight", "rationale": "x"})
    r = box.dispatch("rollback_version", {"out_dir": "output_demo", "version": "v001", "rationale": "so sánh"})
    assert r["ok"] and r["rollback"]["restored_version"] == "v001" and asked[-1][0] == "rollback_version"
