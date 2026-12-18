"""Claude supervisor: an agent loop that reviews and post-processes artifacts through core.agent_tools.

Claude (claude-opus-5-5) plans, calls tools, reads results (numbers + images) and decides the next
step. Everything it can do is a ToolBox tool: path checks, guardrails, human approval, budgets,
snapshots and auto-rollback are enforced there, not in the prompt.

Design notes
  * Manual loop (not the SDK tool runner) so every call passes through ToolBox.dispatch
    (approval can block for minutes) and the Stop button / budgets end the loop cleanly.
  * The conversation is append-only and `system` / `tools` never change inside a run:
    thinking blocks and the prompt cache both depend on a byte-identical prefix.
  * Server-side refusal fallback is enabled (`fallbacks="default"`).
  * Images (QA renders, reference photos) are downscaled to JPEG before sending.

Credentials: `ant auth login` (preferred) or ANTHROPIC_API_KEY (environment or .env).

Provider: `supervisor.provider` in config.yaml (claude | gemini) or `--provider`; the Gemini loop
lives in core.gemini_supervisor and shares this module's prompt, config and result types.

CLI (console approvals, no Web Panel needed):
    python -m core.claude_supervisor review output_3d3
    python -m core.claude_supervisor review output_3d3 --provider gemini
    python -m core.claude_supervisor build "D:/input/9351" --mode photo-only-thin --size-mm 315
    python -m core.claude_supervisor triage
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from core.agent_tools import Budget, ToolBox

MODEL = "claude-opus-5-5"
BETAS = ["server-side-fallback-2026-07-01", "thinking-display-updates-2026-08-18"]
# USD per million tokens for claude-opus-5-5 (input, output, cache read, 5-min cache write).
PRICE_PER_MTOK = {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0}
RUNS_DIRNAME = "_supervisor_runs"

SYSTEM_PROMPT = """\
You are the post-production supervisor of a museum 3D digitization studio. Artifacts (ceramics, \
embroidered textiles, pillows, bags, handkerchiefs) are photographed, reconstructed with \
Metashape or RealityScan, textured at 8K onto the scanned STL geometry, and exported as a \
master OBJ (millimetres, archival) and a web GLB. Your job is to verify each output, fix what \
the available tools can fix, and hand a clear, honest verdict to the human reviewer, who \
approves every final deliverable.

How the studio works
- Artifact modes: rigid (one pose), rigid-multiface (rigid, flipped 2+ times), thin-2sided \
(embroidery, paper; front/back must not bleed through), soft-deformable (pillows, bags; poses \
are non-rigidly warped onto the STL), photo-only-rigid, photo-only-soft and photo-only-thin (no STL; geometry \
rebuilt from photos, size from target_size_mm).
- The master geometry IS the scanned STL. It must never change (bbox error < 0.01 mm; 0.5 mm \
for photo-only). Texture fixes never touch it; the tools verify this and roll back otherwise.
- Colour fidelity rule: one luminance curve plus a neutral white balance within ±4 %. Hue and \
saturation must not drift. A fix that makes the texture "prettier" but less faithful to the \
reference photos is a regression.
- Silhouette IoU: >= 0.90 good, 0.85-0.90 marginal, < 0.85 failed registration. For \
soft-deformable poses the relevant IoU is the post-warp audit (metrics mark it post_warp=true); \
a low pre-warp value alone is expected for deformed poses.
- painted_ratio < 0.95 means visible untextured patches. texture dark_pct above ~8 % usually \
means baked-in shadows or black table bleed at the edges.

How to work
1. Start with get_metrics (and list_outputs for a triage task). Numbers are the ground truth; \
images explain them and catch what numbers miss (shadows, halos, colour casts, seams, holes).
2. Before judging appearance, look at render_qa_views together with get_reference_photos. \
Compare specific regions; describe what you see concretely.
3. Fix only with a concrete reason tied to a number or a visible defect, one apply_fix at a \
time, smallest effective fix first (texture-only fixes before GPU re-texture). Read the \
result: if a fix was rolled back, do not repeat the same action; try one different approach \
at most, otherwise escalate. Do not fix something that already passes.
4. GPU work (run_pipeline, re-texture) and rollbacks need human approval; a denial is a \
decision, not an error. Adapt or escalate; never retry the same request.
5. Use request_human_review when a defect has no suitable tool (e.g. registration failure, \
missing photos, geometry problems), when evidence conflicts, or when you are unsure. \
Escalating honestly is better than an optimistic verdict.
6. End every output you were asked about with exactly one finish_review call:
   - accept: all hard checks pass and nothing visibly wrong against the reference photos;
   - needs_review: something a person must look at (list it in issues);
   - reject: the output cannot be fixed by post-processing (re-shoot or re-build needed).
   Never claim an improvement the metrics do not show.
7. Budgets are limited (tool calls, fixes, GPU jobs). Do not call tools you do not need.

Write the finish_review summary, issues and human-review questions in Vietnamese, concise and \
specific (which pose, which side, which metric, which number). Keep notes between tool calls \
short."""


@dataclass
class SupervisorConfig:
    provider: str = "claude"  # claude | gemini
    model: str = MODEL
    effort: str = "high"
    max_tokens: int = 16000
    max_turns: int = 40
    max_cost_usd: float = 5.0
    send_images: bool = True
    image_max_side: int = 1568
    image_jpeg_quality: int = 85
    approval_timeout_sec: int = 1800
    budget: Budget = field(default_factory=Budget)
    # Gemini backend (core.gemini_supervisor)
    gemini_model: str = "gemini-3.5-flash"
    gemini_price_per_mtok: dict[str, float] = field(default_factory=lambda: {"input": 0.0, "output": 0.0})  # 0 = free tier
    gemini_max_retries: int = 4
    gemini_max_wait_sec: float = 90.0
    gemini_timeout_sec: float = 300.0

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> "SupervisorConfig":
        s = dict((cfg or {}).get("supervisor", {}) or {})
        b = s.pop("budget", {}) or {}
        known = {k: v for k, v in s.items() if k in cls.__dataclass_fields__ and k != "budget"}
        out = cls(**known)
        out.budget = Budget(**{k: int(v) for k, v in b.items() if k in ("max_gpu_jobs", "max_fix_calls", "max_calls")})
        return out


@dataclass
class SupervisorResult:
    status: str  # done | stopped | refused | budget_exceeded | max_turns | api_error | auth_error
    turns: int = 0
    finished: dict[str, str] = field(default_factory=dict)  # out_dir -> verdict
    final_text: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    run_dir: str = ""
    error: str = ""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def encode_image(path: Path, max_side: int, quality: int) -> dict[str, Any]:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(buf.getvalue()).decode("ascii")},
    }


def task_message(kind: str, **kw: Any) -> str:
    """Kick-off message for a run. Kept short: the system prompt carries the method."""
    note = f"\nGhi chú của người vận hành: {kw['note']}" if kw.get("note") else ""
    if kind == "review":
        return (
            f"Kiểm định và hậu kỳ output `{kw['out_dir']}`: đo, xem ảnh đối chiếu với ảnh gốc, sửa những gì "
            f"sửa được, rồi kết luận bằng finish_review.{note}"
        )
    if kind == "build":
        size = f", target_size_mm={kw['target_size_mm']}" if kw.get("target_size_mm") else ""
        mode = f", mode đề xuất `{kw['mode']}`" if kw.get("mode") else ""
        return (
            f"Dựng hiện vật từ thư mục đầu vào `{kw['input_dir']}`{mode}{size}. Dùng inspect_input để xác nhận "
            f"chế độ, chạy run_pipeline, rồi kiểm định và hậu kỳ output tạo ra và kết luận bằng finish_review.{note}"
        )
    if kind == "eval_review":
        return (
            f"Chế độ ĐÁNH GIÁ (chỉ chấm, không sửa): kiểm định output `{kw['out_dir']}` bằng số đo và ảnh đối chiếu với "
            f"ảnh gốc. Phiên này không có tool sửa; nếu thấy lỗi sửa được, ghi đề xuất sửa vào issues. Kết luận bằng "
            f"finish_review.{note}"
        )
    if kind == "triage":
        return (
            "Rà soát tất cả output bằng list_outputs. Với mỗi output chưa có kết luận giám sát, kiểm định, sửa nếu "
            f"cần và kết luận bằng finish_review. Ưu tiên output đang fail.{note}"
        )
    raise ValueError(f"Unknown task kind: {kind}")


# ---------------------------------------------------------------------------
# supervisor
# ---------------------------------------------------------------------------


class ClaudeSupervisor:
    def __init__(
        self,
        client: Any,
        toolbox: ToolBox,
        config: SupervisorConfig | None = None,
        log: Callable[[str], None] | None = None,
        run_dir: Path | None = None,
    ) -> None:
        self.client = client
        self.tb = toolbox
        self.cfg = config or SupervisorConfig()
        self.log = log or (lambda _m: None)
        self.run_dir = run_dir
        self.messages: list[dict[str, Any]] = []
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        self.finished: dict[str, str] = {}
        self._tools = toolbox.definitions()  # frozen for the whole run (cache + thinking prefix)

    # ------------------------------------------------------------ accounting

    def cost_usd(self) -> float:
        u, p = self.usage, PRICE_PER_MTOK
        return round(
            (
                u["input_tokens"] * p["input"]
                + u["output_tokens"] * p["output"]
                + u["cache_read_input_tokens"] * p["cache_read"]
                + u["cache_creation_input_tokens"] * p["cache_write"]
            )
            / 1_000_000,
            4,
        )

    def _add_usage(self, resp: Any) -> None:
        u = _get(resp, "usage")
        for k in self.usage:
            self.usage[k] += int(_get(u, k, 0) or 0)

    # ------------------------------------------------------------ API call

    def _create(self) -> Any:
        return self.client.beta.messages.create(
            model=self.cfg.model,
            max_tokens=self.cfg.max_tokens,
            betas=BETAS,
            fallbacks="default",
            thinking={"type": "adaptive", "display": "updates"},
            output_config={"effort": self.cfg.effort},
            cache_control={"type": "ephemeral"},
            system=SYSTEM_PROMPT,
            tools=self._tools,
            messages=self.messages,
        )

    # ------------------------------------------------------------ tool results

    def _tool_result(self, block: Any) -> dict[str, Any]:
        name, args, tid = _get(block, "name"), dict(_get(block, "input") or {}), _get(block, "id")
        res = self.tb.dispatch(name, args)
        if name == "finish_review" and res.get("ok"):
            self.finished[str(args.get("out_dir"))] = str(args.get("verdict"))
        images = [Path(p) for p in res.get("images", []) if isinstance(p, str)]
        text = json.dumps(res, ensure_ascii=False, default=str)
        if len(text) > 20000:
            text = text[:20000] + ' ... [cắt bớt]"'
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        if self.cfg.send_images:
            for p in images:
                try:
                    if p.is_file() and p.resolve().is_relative_to(self.tb.harness_root):
                        content.append(encode_image(p, self.cfg.image_max_side, self.cfg.image_jpeg_quality))
                        content.append({"type": "text", "text": f"(ảnh: {p.name})"})
                except Exception as exc:  # unreadable image must not break the loop
                    content.append({"type": "text", "text": f"(không đọc được ảnh {p.name}: {exc})"})
        out = {"type": "tool_result", "tool_use_id": tid, "content": content}
        if not res.get("ok"):
            out["is_error"] = True
        return out

    # ------------------------------------------------------------ loop

    def run(self, task: str, expected_outputs: list[str] | None = None) -> SupervisorResult:
        import anthropic

        self.messages.append({"role": "user", "content": task})
        result = SupervisorResult(status="max_turns")
        nudged = False
        self.log(f"[Claude] Bắt đầu phiên giám sát ({self.cfg.model}, effort={self.cfg.effort})")

        for turn in range(1, self.cfg.max_turns + 1):
            result.turns = turn
            if self.tb.stop_flag():
                result.status = "stopped"
                break
            if self.cost_usd() >= self.cfg.max_cost_usd:
                result.status = "budget_exceeded"
                result.error = f"Chi phí ước tính {self.cost_usd():.2f} USD đạt giới hạn {self.cfg.max_cost_usd} USD"
                break
            try:
                resp = self._create()
            except anthropic.AuthenticationError as exc:
                result.status, result.error = "auth_error", f"Chưa đăng nhập Anthropic: chạy `ant auth login` hoặc đặt ANTHROPIC_API_KEY ({exc})"
                break
            except anthropic.PermissionDeniedError as exc:
                result.status, result.error = "auth_error", f"Tài khoản không có quyền dùng {self.cfg.model}: {exc}"
                break
            except anthropic.RateLimitError as exc:
                result.status, result.error = "api_error", f"Bị giới hạn tốc độ sau khi SDK đã thử lại: {exc}"
                break
            except anthropic.APIStatusError as exc:
                result.status, result.error = "api_error", f"API lỗi {exc.status_code}: {exc.message} (request {getattr(exc, 'request_id', '')})"
                break
            except anthropic.APIConnectionError as exc:
                result.status, result.error = "api_error", f"Mất kết nối tới API: {exc}"
                break

            self._add_usage(resp)
            content = list(_get(resp, "content") or [])
            self.messages.append({"role": "assistant", "content": content})  # unchanged: keeps thinking/fallback blocks valid
            for b in content:
                bt = _get(b, "type")
                if bt == "thinking" and _get(b, "thinking"):
                    self.log(f"[Claude] … {_get(b, 'thinking')}")
                elif bt == "text" and _get(b, "text"):
                    result.final_text = _get(b, "text")
                    self.log(f"[Claude] {result.final_text}")
                elif bt == "fallback":
                    self.log(f"[Claude] Model dự phòng tiếp quản: {_get(_get(b, 'to'), 'model')}")

            stop = _get(resp, "stop_reason")
            tool_uses = [b for b in content if _get(b, "type") == "tool_use"]
            if stop == "refusal":
                det = _get(resp, "stop_details")
                result.status = "refused"
                result.error = f"Claude từ chối (category={_get(det, 'category')}): {_get(det, 'explanation')}"
                break
            if stop == "pause_turn":
                continue
            if tool_uses and stop == "tool_use":
                results = [self._tool_result(b) for b in tool_uses]  # sequential: GPU work must not overlap
                self.messages.append({"role": "user", "content": results})
                self._save_transcript()
                continue
            if stop == "max_tokens":
                if tool_uses:  # a truncated tool call cannot be executed; answer it so the history stays valid
                    self.messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "tool_result", "tool_use_id": _get(b, "id"), "is_error": True, "content": "Lệnh gọi bị cắt do hết max_tokens; hãy gọi lại ngắn gọn hơn."}
                                for b in tool_uses
                            ],
                        }
                    )
                else:
                    self.messages.append({"role": "user", "content": "Tiếp tục."})
                continue
            # end_turn
            missing = [o for o in (expected_outputs or []) if o not in self.finished]
            if missing and not nudged:
                nudged = True
                self.messages.append(
                    {"role": "user", "content": f"Chưa có finish_review cho: {', '.join(missing)}. Hãy kết luận từng output bằng finish_review."}
                )
                continue
            result.status = "done"
            break

        result.finished = dict(self.finished)
        result.usage = dict(self.usage)
        result.cost_usd = self.cost_usd()
        result.run_dir = str(self.run_dir or "")
        self.log(
            f"[Claude] Kết thúc: {result.status} | {result.turns} lượt | kết luận {result.finished or '-'} | "
            f"~{result.cost_usd:.3f} USD ({self.usage['input_tokens']:,} in / {self.usage['output_tokens']:,} out / "
            f"{self.usage['cache_read_input_tokens']:,} cache)"
            + (f" | {result.error}" if result.error else "")
        )
        self._save_transcript(result)
        return result

    # ------------------------------------------------------------ persistence

    def _save_transcript(self, result: SupervisorResult | None = None) -> None:
        if self.run_dir is None:
            return

        def _plain(x: Any) -> Any:
            if hasattr(x, "model_dump"):
                x = x.model_dump(mode="json", exclude_none=True)
            if isinstance(x, dict):
                if x.get("type") == "image":
                    return {"type": "image", "omitted": True}
                return {k: _plain(v) for k, v in x.items()}
            if isinstance(x, list):
                return [_plain(v) for v in x]
            return x

        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            (self.run_dir / "transcript.json").write_text(
                json.dumps(_plain(self.messages), ensure_ascii=False, indent=1, default=str), encoding="utf-8"
            )
            if result is not None:
                (self.run_dir / "result.json").write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass


# ---------------------------------------------------------------------------
# wiring helpers (shared by app_ui and the CLI)
# ---------------------------------------------------------------------------


def new_run_dir(harness_root: Path) -> Path:
    d = Path(harness_root) / RUNS_DIRNAME / datetime.now().strftime("%Y%m%d_%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    return d


def make_client() -> Any:
    """Anthropic client using the standard credential chain (ant auth login profile, or ANTHROPIC_API_KEY / .env)."""
    import anthropic

    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    except ImportError:
        pass
    return anthropic.Anthropic()


def run_supervisor(
    harness_root: Path,
    executor: Any,
    approver: Callable[[str, dict[str, Any], str], bool],
    kind: str,
    log: Callable[[str], None],
    stop_flag: Callable[[], bool] = lambda: False,
    config: dict[str, Any] | None = None,
    client: Any = None,
    provider: str | None = None,
    read_only: bool = False,
    run_dir: Path | None = None,
    **task_kw: Any,
) -> SupervisorResult:
    """Run one supervisor session.

    ``provider`` overrides ``config.supervisor.provider``. For "claude", ``client`` is an Anthropic
    client; for "gemini" it is an optional transport (tests). ``read_only`` offers no tools that change
    deliverables and writes reports under the run folder (evaluation, see core.supervisor_eval).
    """
    scfg = SupervisorConfig.from_config(config)
    if provider:
        scfg.provider = provider
    run_dir = Path(run_dir) if run_dir else new_run_dir(harness_root)
    run_dir.mkdir(parents=True, exist_ok=True)
    tb = ToolBox(
        harness_root,
        executor,
        approver=approver,
        log=log,
        budget=scfg.budget,
        audit_path=run_dir / "audit.jsonl",
        stop_flag=stop_flag,
        read_only=read_only,
        report_dir=(run_dir / "reports") if read_only else None,
    )
    sup: Any
    if scfg.provider == "gemini":
        from core.gemini_supervisor import GeminiSupervisor, resolve_api_key

        key = resolve_api_key(Path(harness_root))
        if not key:
            res = SupervisorResult(
                status="auth_error",
                run_dir=str(run_dir),
                error="Chưa có Gemini API key: đặt GEMINI_API_KEY trong .env hoặc nhập key ở tab Auto-QA.",
            )
            log(f"[Gemini] {res.error}")
            return res
        sup = GeminiSupervisor(key, tb, scfg, log=log, run_dir=run_dir, transport=client)
    elif scfg.provider == "claude":
        sup = ClaudeSupervisor(client or make_client(), tb, scfg, log=log, run_dir=run_dir)
    else:
        raise ValueError(f"supervisor.provider không hợp lệ: {scfg.provider} (claude | gemini)")
    expected = [Path(task_kw["out_dir"]).name] if kind in ("review", "eval_review") else None
    (run_dir / "task.json").write_text(
        json.dumps({"kind": kind, "provider": scfg.provider, "read_only": read_only, **task_kw}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return sup.run(task_message(kind, **task_kw), expected_outputs=expected)


def _console_approver(tool: str, args: dict[str, Any], reason: str) -> bool:
    print(f"\n=== Cần duyệt: {tool} — {reason}\n{json.dumps(args, ensure_ascii=False, indent=2)}")
    try:
        return input("Cho phép? [y/N] ").strip().lower() in {"y", "yes", "c", "co", "có"}
    except EOFError:
        return False


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m core.claude_supervisor")
    sub = ap.add_subparsers(dest="kind", required=True)
    r = sub.add_parser("review")
    r.add_argument("out_dir")
    b = sub.add_parser("build")
    b.add_argument("input_dir")
    b.add_argument("--mode")
    b.add_argument("--size-mm", type=float)
    sub.add_parser("triage")
    for p in (r, b, sub.choices["triage"]):
        p.add_argument("--note", default="")
        p.add_argument("--provider", choices=["claude", "gemini"], help="Mặc định theo config.yaml → supervisor.provider")
    a = ap.parse_args(argv)

    harness_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(harness_root))
    import app_ui  # noqa: E402 - heavy import only for the CLI
    from core.state import load_config

    jm = app_ui.JobManager()
    jm.append_log = lambda line: print(line.rstrip(), flush=True)  # type: ignore[method-assign]
    kw: dict[str, Any] = {"note": a.note}
    if a.kind == "review":
        kw["out_dir"] = a.out_dir
    elif a.kind == "build":
        kw.update(input_dir=a.input_dir, mode=a.mode, target_size_mm=a.size_mm)
    res = run_supervisor(
        harness_root,
        app_ui.JobExecutor(jm),
        _console_approver,
        a.kind,
        log=lambda m: print(m, flush=True),
        config=load_config(harness_root / "config.yaml"),
        provider=a.provider,
        **kw,
    )
    print(json.dumps(asdict(res), ensure_ascii=False, indent=2))
    return 0 if res.status == "done" else 1


if __name__ == "__main__":
    sys.exit(_main())
