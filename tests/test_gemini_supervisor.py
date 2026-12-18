"""Gemini supervisor backend, read-only evaluation mode and Phase 5 scoring (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from core import agent_tools, gemini_supervisor, supervisor_eval
from core.agent_tools import ToolBox
from core.claude_supervisor import SupervisorConfig, run_supervisor
from core.gemini_supervisor import GeminiSupervisor, function_declarations, to_gemini_schema
from tests.test_agent_tools import FakeExecutor, _box
from tests.test_versioning_guardrails import _make_output

KEY = "test-key-123"


def call(name: str, **args: Any) -> dict[str, Any]:
    return {"functionCall": {"name": name, "args": args}, "thoughtSignature": f"sig-{name}"}


def resp(*parts: dict[str, Any], finish: str = "STOP") -> tuple[int, dict[str, Any]]:
    return 200, {
        "candidates": [{"content": {"role": "model", "parts": list(parts)}, "finishReason": finish}],
        "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10, "thoughtsTokenCount": 5},
    }


class FakeTransport:
    def __init__(self, *responses: tuple[int, dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float):
        self.calls.append({"url": url, "payload": json.loads(json.dumps(payload)), "headers": dict(headers)})
        return self.responses.pop(0)


def _sup(tmp_path: Path, transport: FakeTransport, **kw) -> GeminiSupervisor:
    box, _, _ = _box(tmp_path)
    cfg = SupervisorConfig(provider="gemini", **kw)
    return GeminiSupervisor(KEY, box, cfg, transport=transport, sleep=lambda s: transport.calls.append({"slept": s}))


def test_schema_conversion() -> None:
    s = to_gemini_schema(agent_tools._obj({"n": {"type": "integer", "minimum": 1, "maxLength": 3}, "t": {"type": "array", "items": {"type": "string", "maxLength": 9}}}, ["n"]))
    assert s == {"type": "OBJECT", "properties": {"n": {"type": "INTEGER", "minimum": 1}, "t": {"type": "ARRAY", "items": {"type": "STRING"}}}, "required": ["n"]}
    decls = {d["name"]: d for d in function_declarations(ToolBox(Path("."), FakeExecutor(Path("."))).definitions())}
    assert "parameters" not in decls["list_outputs"]  # parameter-less tool
    assert "additionalProperties" not in json.dumps(decls)


def test_loop_runs_tools_and_replays_model_turns(tmp_path: Path) -> None:
    t = FakeTransport(
        resp({"text": "Đo trước.", "thought": True}, call("get_metrics", out_dir="output_demo", include_texture_stats=False)),
        resp(call("finish_review", out_dir="output_demo", verdict="accept", summary="Các check đạt.")),
        resp({"text": "Xong."}),
    )
    sup = _sup(tmp_path, t)
    res = sup.run("review output_demo", expected_outputs=["output_demo"])
    assert res.status == "done" and res.finished == {"output_demo": "accept"} and res.turns == 3
    # key in header only
    assert all(KEY not in c["url"] and c["headers"]["x-goog-api-key"] == KEY for c in t.calls)
    # model turn replayed unchanged (thoughtSignature), followed by a functionResponse turn
    second = t.calls[1]["payload"]["contents"]
    assert second[1]["role"] == "model" and second[1]["parts"][1]["thoughtSignature"] == "sig-get_metrics"
    fr = second[2]["parts"][0]["functionResponse"]
    assert second[2]["role"] == "user" and fr["name"] == "get_metrics" and fr["response"]["ok"] is True
    # tools frozen across requests
    assert t.calls[0]["payload"]["tools"] == t.calls[2]["payload"]["tools"]
    assert res.usage["input_tokens"] == 300 and res.cost_usd == 0.0


def test_retries_429_with_server_delay(tmp_path: Path) -> None:
    rate = (429, {"error": {"message": "quota", "details": [{"retryDelay": "7s"}]}})
    t = FakeTransport(rate, resp({"text": "ok"}))
    res = _sup(tmp_path, t).run("x")
    assert res.status == "done"
    assert {"slept": 7.0} in t.calls


def test_429_exhausted_and_auth_errors(tmp_path: Path) -> None:
    rate = (429, {"error": {"message": "quota exceeded per day"}})
    res = _sup(tmp_path, FakeTransport(rate, rate), gemini_max_retries=1).run("x")
    assert res.status == "api_error" and "hạn mức" in res.error
    bad = (400, {"error": {"message": "API key not valid. Please pass a valid API key."}})
    res = _sup(tmp_path / "b", FakeTransport(bad)).run("x")
    assert res.status == "auth_error"


def test_safety_block_and_malformed_call(tmp_path: Path) -> None:
    res = _sup(tmp_path, FakeTransport(resp(finish="SAFETY"))).run("x")
    assert res.status == "refused"
    t = FakeTransport(resp(finish="MALFORMED_FUNCTION_CALL"), resp({"text": "ok"}))
    res = _sup(tmp_path / "m", t).run("x")
    assert res.status == "done"
    last = t.calls[1]["payload"]["contents"]
    assert last[-1]["role"] == "user" and "gọi lại" in last[-1]["parts"][-1]["text"]  # merged into the user turn


def test_nudge_then_budget_by_price(tmp_path: Path) -> None:
    t = FakeTransport(resp({"text": "Tôi nghĩ ổn."}), resp({"text": "vẫn chưa"}))
    res = _sup(tmp_path, t).run("x", expected_outputs=["output_demo"])
    assert res.status == "done" and len(t.calls) == 2 and "finish_review" in t.calls[1]["payload"]["contents"][-1]["parts"][-1]["text"]
    t = FakeTransport(resp(call("list_outputs")), resp({"text": "x"}))
    res = _sup(tmp_path / "p", t, gemini_price_per_mtok={"input": 1e6, "output": 0}, max_cost_usd=1.0).run("x")
    assert res.status == "budget_exceeded" and len(t.calls) == 1


def test_run_supervisor_gemini_without_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    _make_output(tmp_path)
    res = run_supervisor(tmp_path, FakeExecutor(tmp_path), agent_tools.deny_all, "review", lambda m: None, provider="gemini", out_dir="output_demo")
    assert res.status == "auth_error" and "GEMINI_API_KEY" in res.error


def test_read_only_toolbox_has_no_mutating_tools_and_writes_nothing_to_output(tmp_path: Path) -> None:
    _make_output(tmp_path)
    box = ToolBox(tmp_path, FakeExecutor(tmp_path), read_only=True, report_dir=tmp_path / "rep")
    assert not set(box.names()) & agent_tools.MUTATING_TOOLS and "finish_review" in box.names()
    assert box.dispatch("apply_fix", {"out_dir": "output_demo", "action": "run_delight", "rationale": "x"})["ok"] is False
    r = box.dispatch("finish_review", {"out_dir": "output_demo", "verdict": "reject", "summary": "x"})
    assert r["ok"] and (tmp_path / "rep" / "output_demo" / "supervisor_report.json").is_file()
    od = tmp_path / "output_demo"
    assert not (od / agent_tools.SUPERVISOR_DIRNAME).exists() and not (od / "_versions").exists()


# ---------------------------------------------------------------- Phase 5 eval


def test_load_eval_set_validates(tmp_path: Path) -> None:
    p = tmp_path / "s.yaml"
    p.write_text("items:\n  - out_dir: output_a\n    expected: accept\n", encoding="utf-8")
    assert supervisor_eval.load_eval_set(p) == [{"out_dir": "output_a", "expected": ["accept"], "confirmed": False, "source": ""}]
    p.write_text("items:\n  - out_dir: output_a\n    expected: [great]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        supervisor_eval.load_eval_set(p)


def test_repo_eval_set_is_valid() -> None:
    items = supervisor_eval.load_eval_set(Path(__file__).resolve().parents[1] / supervisor_eval.DEFAULT_SET)
    assert items and all(it["out_dir"].startswith("output") for it in items)


def test_score_counts_false_accepts() -> None:
    rows = [
        {"out_dir": "a", "expected": ["accept"], "verdict": "accept", "confirmed": True},
        {"out_dir": "b", "expected": ["needs_review", "reject"], "verdict": "accept", "confirmed": True},
        {"out_dir": "c", "expected": ["accept"], "verdict": "needs_review", "confirmed": False},
        {"out_dir": "d", "expected": ["reject"], "verdict": None, "confirmed": True},
    ]
    s = supervisor_eval.score(rows)
    assert (s["correct"], s["judged"], s["false_accept"], s["false_alarm"], s["no_verdict"]) == (1, 3, ["b"], ["c"], ["d"])
    assert s["passed"] is False and s["unconfirmed_answers"] == ["c"]
    md = supervisor_eval.render_markdown(rows, s, "gemini")
    assert "DUYỆT NHẦM" in md and "báo động thừa" in md


def test_run_eval_end_to_end_read_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    od = _make_output(tmp_path)
    before = sorted(p.name for p in od.iterdir())
    t = FakeTransport(
        resp(call("get_metrics", out_dir="output_demo", include_texture_stats=False)),
        resp(call("finish_review", out_dir="output_demo", verdict="accept", summary="Đạt.")),
        resp({"text": "Xong."}),
    )
    items = [{"out_dir": "output_demo", "expected": ["accept"], "confirmed": True, "source": ""},
             {"out_dir": "output_missing", "expected": ["reject"], "confirmed": True, "source": ""}]
    eval_dir, rows, summary = supervisor_eval.run_eval(tmp_path, items, "gemini", {}, log=lambda m: None, client=t)
    assert rows[0]["verdict"] == "accept" and rows[0]["summary"] == "Đạt."
    assert rows[1]["verdict"] is None and summary["correct"] == 1
    tools_offered = {d["name"] for d in t.calls[0]["payload"]["tools"][0]["functionDeclarations"]}
    assert not tools_offered & agent_tools.MUTATING_TOOLS
    assert "ĐÁNH GIÁ" in t.calls[0]["payload"]["contents"][0]["parts"][0]["text"]
    assert sorted(p.name for p in od.iterdir()) == before  # output folder untouched
    assert (eval_dir / "eval_report.md").is_file() and (eval_dir / "eval_report.json").is_file()
