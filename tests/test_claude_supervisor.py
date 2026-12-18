"""Tests for core.claude_supervisor with a scripted fake Anthropic client (no network, no API key)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import pytest
from PIL import Image

from core.agent_tools import Budget, ToolBox
from core.claude_supervisor import BETAS, MODEL, ClaudeSupervisor, SupervisorConfig, task_message
from tests.test_agent_tools import FakeExecutor, _brighten
from tests.test_versioning_guardrails import _make_output


def _usage(i: int = 1000, o: int = 200) -> NS:
    return NS(input_tokens=i, output_tokens=o, cache_read_input_tokens=0, cache_creation_input_tokens=0)


def _resp(*blocks: NS, stop: str = "tool_use", usage: NS | None = None, details: NS | None = None) -> NS:
    return NS(content=list(blocks), stop_reason=stop, usage=usage or _usage(), stop_details=details)


def tool(tid: str, name: str, **inp: Any) -> NS:
    return NS(type="tool_use", id=tid, name=name, input=inp)


def text(t: str) -> NS:
    return NS(type="text", text=t)


class FakeClient:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw: Any) -> Any:
        self.calls.append({**kw, "messages": list(kw["messages"])})  # snapshot of the history at call time
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _sup(tmp_path: Path, responses: list[Any], approve: bool = False, **cfg_kw: Any):
    _make_output(tmp_path)
    ex = FakeExecutor(tmp_path, _brighten)
    tb = ToolBox(tmp_path, ex, approver=lambda *_: approve, **cfg_kw.pop("tb_kw", {}))
    client = FakeClient(responses)
    sup = ClaudeSupervisor(client, tb, SupervisorConfig(**cfg_kw), run_dir=tmp_path / "_run")
    return sup, client, ex


def test_full_review_flow_and_request_shape(tmp_path: Path) -> None:
    sup, client, ex = _sup(
        tmp_path,
        [
            _resp(NS(type="thinking", thinking="Đo trước."), tool("t1", "get_metrics", out_dir="output_demo")),
            _resp(tool("t2", "apply_fix", out_dir="output_demo", action="run_delight", rationale="dark_pct 12.5%")),
            _resp(tool("t3", "finish_review", out_dir="output_demo", verdict="accept", summary="Đã khử bóng, các check đạt.")),
            _resp(text("Xong."), stop="end_turn"),
        ],
    )
    res = sup.run(task_message("review", out_dir="output_demo"), expected_outputs=["output_demo"])
    assert res.status == "done" and res.finished == {"output_demo": "accept"} and res.turns == 4
    assert ex.fix_calls == [("run_delight", {})]
    first = client.calls[0]
    assert first["model"] == MODEL and first["betas"] == BETAS and first["fallbacks"] == "default"
    assert first["thinking"] == {"type": "adaptive", "display": "updates"}
    assert first["output_config"] == {"effort": "high"} and first["cache_control"] == {"type": "ephemeral"}
    # system + tools frozen, history append-only across the whole run (thinking + cache prefix rule)
    for prev, nxt in zip(client.calls, client.calls[1:]):
        assert nxt["system"] == prev["system"] and nxt["tools"] is prev["tools"]
        assert nxt["messages"][: len(prev["messages"])] == prev["messages"]
    # tool results answer every tool_use id
    tr = client.calls[1]["messages"][-1]["content"][0]
    assert tr["type"] == "tool_result" and tr["tool_use_id"] == "t1" and "is_error" not in tr
    assert res.cost_usd == pytest.approx((4000 * 4 + 800 * 20) / 1e6)
    assert (tmp_path / "_run" / "transcript.json").is_file() and (tmp_path / "_run" / "result.json").is_file()


def test_tool_errors_are_flagged_and_loop_continues(tmp_path: Path) -> None:
    sup, client, ex = _sup(
        tmp_path,
        [
            _resp(tool("t1", "apply_fix", out_dir="output_demo", action="run_retexture_high_sharpness", rationale="mờ")),
            _resp(tool("t2", "get_metrics", out_dir="../etc")),
            _resp(text("Dừng."), stop="end_turn"),
        ],
    )
    res = sup.run("x")
    denied = client.calls[1]["messages"][-1]["content"][0]
    bad_path = client.calls[2]["messages"][-1]["content"][0]
    assert denied["is_error"] and "không cho phép" in denied["content"][0]["text"]
    assert bad_path["is_error"] and not ex.fix_calls and res.status == "done"


def test_images_are_attached_only_from_harness(tmp_path: Path) -> None:
    sup, _, _ = _sup(tmp_path, [])
    inside = tmp_path / "output_demo" / "qa_strict_lit.png"
    Image.new("RGB", (3000, 1500), (10, 200, 30)).save(inside)
    outside = tmp_path.parent / "secret.png"
    Image.new("RGB", (10, 10)).save(outside)
    sup.tb.dispatch = lambda name, args: {"ok": True, "images": [str(inside), str(outside)]}  # type: ignore[method-assign]
    out = sup._tool_result(tool("t9", "render_qa_views", out_dir="output_demo"))
    imgs = [c for c in out["content"] if c["type"] == "image"]
    assert len(imgs) == 1 and imgs[0]["source"]["media_type"] == "image/jpeg"
    import base64
    import io

    w, h = Image.open(io.BytesIO(base64.b64decode(imgs[0]["source"]["data"]))).size
    assert max(w, h) <= 1568


def test_nudges_once_when_finish_review_missing(tmp_path: Path) -> None:
    sup, client, _ = _sup(tmp_path, [_resp(text("Có vẻ ổn."), stop="end_turn"), _resp(text("Ok."), stop="end_turn")])
    res = sup.run("x", expected_outputs=["output_demo"])
    assert "finish_review" in client.calls[1]["messages"][-1]["content"]
    assert res.status == "done" and res.finished == {} and len(client.calls) == 2


def test_refusal_stop_and_cost_cap(tmp_path: Path) -> None:
    sup, _, _ = _sup(tmp_path, [_resp(stop="refusal", details=NS(category="cyber", explanation="n/a"))])
    assert sup.run("x").status == "refused"

    stop = {"v": False}
    sup2, c2, _ = _sup(tmp_path / "b", [_resp(tool("t1", "list_outputs"))], tb_kw={"stop_flag": lambda: stop["v"]})
    stop["v"] = True
    assert sup2.run("x").status == "stopped" and not c2.calls

    big = _usage(i=2_000_000, o=0)
    sup3, c3, _ = _sup(tmp_path / "c", [_resp(tool("t1", "list_outputs"), usage=big), _resp(text("x"), stop="end_turn")], max_cost_usd=1.0)
    r3 = sup3.run("x")
    assert r3.status == "budget_exceeded" and len(c3.calls) == 1


def test_truncated_tool_call_is_answered(tmp_path: Path) -> None:
    sup, client, ex = _sup(
        tmp_path,
        [_resp(tool("t1", "apply_fix", out_dir="output_demo"), stop="max_tokens"), _resp(text("ok"), stop="end_turn")],
    )
    sup.run("x")
    tr = client.calls[1]["messages"][-1]["content"][0]
    assert tr["tool_use_id"] == "t1" and tr["is_error"] and not ex.fix_calls


def test_api_errors_end_cleanly(tmp_path: Path) -> None:
    import anthropic
    import httpx2

    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    err = anthropic.AuthenticationError("invalid x-api-key", response=httpx2.Response(401, request=req), body=None)
    sup, _, _ = _sup(tmp_path, [err])
    res = sup.run("x")
    assert res.status == "auth_error" and "ant auth login" in res.error


def test_config_from_yaml_section() -> None:
    c = SupervisorConfig.from_config({"supervisor": {"effort": "xhigh", "max_turns": 5, "budget": {"max_gpu_jobs": 1}, "junk": 1}})
    assert c.effort == "xhigh" and c.max_turns == 5 and c.budget == Budget(max_gpu_jobs=1)


def test_approval_broker_round_trip() -> None:
    import app_ui

    broker = app_ui.ApprovalBroker()
    jm = app_ui.JobManager()
    approver = broker.make_approver(jm, timeout_sec=10)
    out: dict[str, bool] = {}
    th = threading.Thread(target=lambda: out.setdefault("ok", approver("run_pipeline", {"mode": "rigid"}, "GPU")))
    th.start()
    for _ in range(50):
        if broker.pending():
            break
        time.sleep(0.05)
    pend = broker.pending()
    assert pend and pend[0]["tool"] == "run_pipeline" and "event" not in pend[0]
    assert broker.decide(pend[0]["id"], True)
    th.join(5)
    assert out["ok"] is True and broker.pending() == []
    assert not broker.decide("nope", True)
