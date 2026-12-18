"""Gemini backend for the supervisor: the same ToolBox, prompt and stop rules as the Claude loop.

Uses the Gemini REST API (``generateContent`` with function calling) through stdlib urllib, like
the existing Auto-QA Gemini client, so no new dependency is needed.

Notes
  * The model's turn is appended to the history exactly as returned: Gemini thinking models attach
    ``thoughtSignature`` to parts and expect them back unchanged on the next request.
  * Tool schemas are converted to the OpenAPI subset Gemini accepts; argument limits that are
    dropped there (maxLength, additionalProperties, ...) are still enforced by ToolBox.dispatch.
  * Free tier: requests are rate limited (429). The client waits (server ``retryDelay`` when
    given) and retries a few times; a daily-quota 429 ends the run with a clear message.
    On the free tier Google may use submitted content to improve its products.
  * Key: GEMINI_API_KEY (environment or .env), else the key saved in the Auto-QA tab
    (.qa_agent_config.json). Sent as the ``x-goog-api-key`` header, never in the URL or logs.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from core.agent_tools import ToolBox
from core.claude_supervisor import SYSTEM_PROMPT, SupervisorConfig, SupervisorResult, encode_image

API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = "gemini-3.5-flash"
_SCHEMA_KEYS = ("type", "description", "enum", "properties", "required", "items", "minimum", "maximum")
_BLOCKED = {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY"}

# transport(url, payload, headers, timeout) -> (http_status, json_body)
Transport = Callable[[str, dict[str, Any], dict[str, str], float], tuple[int, dict[str, Any]]]


class GeminiAPIError(RuntimeError):
    def __init__(self, status: int, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


def urllib_transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8", errors="replace") or "{}")
        except ValueError:
            body = {}
        return exc.code, body


def to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """JSON-Schema subset used by ToolBox -> Gemini OpenAPI-style Schema."""
    out: dict[str, Any] = {}
    for k in _SCHEMA_KEYS:
        if k not in schema:
            continue
        v = schema[k]
        if k == "type":
            out["type"] = str(v).upper()
        elif k == "properties":
            out["properties"] = {name: to_gemini_schema(sub) for name, sub in v.items()}
        elif k == "items":
            out["items"] = to_gemini_schema(v)
        elif k == "required":
            if v:
                out["required"] = list(v)
        else:
            out[k] = v
    return out


def function_declarations(definitions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    decls = []
    for d in definitions:
        decl: dict[str, Any] = {"name": d["name"], "description": d["description"]}
        schema = d.get("input_schema") or {}
        if schema.get("properties"):  # parameter-less functions omit `parameters`
            decl["parameters"] = to_gemini_schema(schema)
        decls.append(decl)
    return decls


def _error_message(body: dict[str, Any]) -> str:
    err = body.get("error") or {}
    return str(err.get("message") or json.dumps(body, ensure_ascii=False)[:300])


def _retry_delay(body: dict[str, Any]) -> float | None:
    for d in (body.get("error") or {}).get("details") or []:
        m = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(d.get("retryDelay", "")))
        if m:
            return float(m.group(1))
    return None


def resolve_api_key(harness_root: Path) -> str:
    import os

    try:
        from dotenv import load_dotenv

        load_dotenv(Path(harness_root) / ".env", override=False)
    except ImportError:
        pass
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    from core.auto_qa_agent import load_qa_config

    return load_qa_config(Path(harness_root)).effective_gemini_key()


class GeminiSupervisor:
    def __init__(
        self,
        api_key: str,
        toolbox: ToolBox,
        config: SupervisorConfig | None = None,
        log: Callable[[str], None] | None = None,
        run_dir: Path | None = None,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = api_key
        self.tb = toolbox
        self.cfg = config or SupervisorConfig(provider="gemini")
        self.model = self.cfg.gemini_model or DEFAULT_MODEL
        self.log = log or (lambda _m: None)
        self.run_dir = run_dir
        self.transport = transport or urllib_transport
        self.sleep = sleep
        self.contents: list[dict[str, Any]] = []
        self.usage = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cached_tokens": 0}
        self.finished: dict[str, str] = {}
        self._tools = [{"functionDeclarations": function_declarations(toolbox.definitions())}]  # frozen for the run

    # ------------------------------------------------------------ accounting

    def cost_usd(self) -> float:
        p = self.cfg.gemini_price_per_mtok or {}
        u = self.usage
        billed_out = u["output_tokens"] + u["thinking_tokens"]
        return round((u["input_tokens"] * float(p.get("input", 0)) + billed_out * float(p.get("output", 0))) / 1_000_000, 4)

    def _add_usage(self, resp: dict[str, Any]) -> None:
        um = resp.get("usageMetadata") or {}
        self.usage["input_tokens"] += int(um.get("promptTokenCount") or 0)
        self.usage["output_tokens"] += int(um.get("candidatesTokenCount") or 0)
        self.usage["thinking_tokens"] += int(um.get("thoughtsTokenCount") or 0)
        self.usage["cached_tokens"] += int(um.get("cachedContentTokenCount") or 0)

    # ------------------------------------------------------------ API call

    def _request(self) -> dict[str, Any]:
        return {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": self.contents,
            "tools": self._tools,
            "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
            "generationConfig": {"maxOutputTokens": int(self.cfg.max_tokens)},
        }

    def _create(self) -> dict[str, Any]:
        url = f"{API_BASE}/{self.model}:generateContent"
        headers = {"x-goog-api-key": self.api_key}
        attempts = max(1, int(self.cfg.gemini_max_retries) + 1)
        for attempt in range(1, attempts + 1):
            try:
                status, body = self.transport(url, self._request(), headers, float(self.cfg.gemini_timeout_sec))
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                status, body = 0, {"error": {"message": f"Mất kết nối: {exc}"}}
            if status == 200:
                return body
            retryable = status in (0, 429, 500, 502, 503, 504)
            if not retryable or attempt == attempts or self.tb.stop_flag():
                raise GeminiAPIError(status, _error_message(body), _retry_delay(body))
            wait = min(_retry_delay(body) or 10.0 * attempt, float(self.cfg.gemini_max_wait_sec))
            self.log(f"[Gemini] HTTP {status}, chờ {wait:.0f}s rồi thử lại ({attempt}/{attempts - 1})")
            self.sleep(wait)
        raise GeminiAPIError(0, "unreachable")

    # ------------------------------------------------------------ tool results

    def _tool_parts(self, call: dict[str, Any]) -> list[dict[str, Any]]:
        name, args = call.get("name", ""), dict(call.get("args") or {})
        res = self.tb.dispatch(name, args)
        if name == "finish_review" and res.get("ok"):
            self.finished[str(args.get("out_dir"))] = str(args.get("verdict"))
        text = json.dumps(res, ensure_ascii=False, default=str)
        if len(text) > 20000:
            res = {"ok": res.get("ok"), "truncated": text[:20000]}
        fr: dict[str, Any] = {"name": name, "response": json.loads(json.dumps(res, default=str))}
        if call.get("id"):
            fr["id"] = call["id"]
        parts: list[dict[str, Any]] = [{"functionResponse": fr}]
        if self.cfg.send_images:
            for p in (Path(x) for x in res.get("images", []) if isinstance(x, str)):
                try:
                    if p.is_file() and p.resolve().is_relative_to(self.tb.harness_root):
                        src = encode_image(p, self.cfg.image_max_side, self.cfg.image_jpeg_quality)["source"]
                        parts.append({"inlineData": {"mimeType": src["media_type"], "data": src["data"]}})
                        parts.append({"text": f"(ảnh: {p.name})"})
                except Exception as exc:  # unreadable image must not break the loop
                    parts.append({"text": f"(không đọc được ảnh {p.name}: {exc})"})
        return parts

    def _say(self, text: str) -> None:
        """Add a user text; merges into the last user turn so roles keep alternating."""
        if self.contents and self.contents[-1]["role"] == "user":
            self.contents[-1]["parts"].append({"text": text})
        else:
            self.contents.append({"role": "user", "parts": [{"text": text}]})

    # ------------------------------------------------------------ loop

    def run(self, task: str, expected_outputs: list[str] | None = None) -> SupervisorResult:
        self.contents.append({"role": "user", "parts": [{"text": task}]})
        result = SupervisorResult(status="max_turns")
        nudged = False
        retries_empty = 0
        self.log(f"[Gemini] Bắt đầu phiên giám sát ({self.model})")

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
            except GeminiAPIError as exc:
                if exc.status in (400, 401, 403) and ("API key" in str(exc) or "API_KEY" in str(exc) or exc.status in (401, 403)):
                    result.status, result.error = "auth_error", f"Gemini API key không hợp lệ hoặc không có quyền: {exc}"
                elif exc.status == 429:
                    result.status, result.error = "api_error", f"Hết hạn mức Gemini (gói miễn phí giới hạn theo phút/ngày): {exc}"
                else:
                    result.status, result.error = "api_error", f"Gemini API lỗi {exc.status}: {exc}"
                break

            self._add_usage(resp)
            block = (resp.get("promptFeedback") or {}).get("blockReason")
            cands = resp.get("candidates") or []
            if block or not cands:
                result.status, result.error = "refused", f"Gemini chặn yêu cầu (blockReason={block or 'không có candidate'})"
                break
            cand = cands[0]
            finish = cand.get("finishReason", "")
            content = cand.get("content") or {}
            parts = list(content.get("parts") or [])
            if parts:
                self.contents.append({"role": "model", "parts": parts})  # unchanged: keeps thoughtSignature valid
            for p in parts:
                if p.get("text") and p.get("thought"):
                    self.log(f"[Gemini] … {p['text']}")
                elif p.get("text"):
                    result.final_text = p["text"]
                    self.log(f"[Gemini] {p['text']}")
            calls = [p["functionCall"] for p in parts if p.get("functionCall")]

            if finish in _BLOCKED:
                result.status, result.error = "refused", f"Gemini dừng vì bộ lọc an toàn (finishReason={finish})"
                break
            if calls and finish != "MAX_TOKENS":
                tool_parts: list[dict[str, Any]] = []
                for c in calls:  # sequential: GPU work must not overlap
                    tool_parts.extend(self._tool_parts(c))
                self.contents.append({"role": "user", "parts": tool_parts})
                self._save_transcript()
                continue
            if calls or finish in ("MAX_TOKENS", "MALFORMED_FUNCTION_CALL") or not parts:
                retries_empty += 1
                if retries_empty > 3:
                    result.status, result.error = "api_error", f"Gemini trả về lượt không dùng được nhiều lần (finishReason={finish})"
                    break
                if calls:  # a truncated call cannot be executed; answer each so the history stays valid
                    self.contents.append(
                        {
                            "role": "user",
                            "parts": [
                                {"functionResponse": {"name": c.get("name", ""), "response": {"ok": False, "error": "Lệnh gọi bị cắt do hết maxOutputTokens; hãy gọi lại ngắn gọn hơn."}}}
                                for c in calls
                            ],
                        }
                    )
                else:
                    self._say("Lệnh gọi tool trước bị lỗi định dạng hoặc bị cắt; hãy gọi lại đúng tên và tham số." if finish != "STOP" else "Tiếp tục.")
                continue
            # STOP without tool calls
            missing = [o for o in (expected_outputs or []) if o not in self.finished]
            if missing and not nudged:
                nudged = True
                self._say(f"Chưa có finish_review cho: {', '.join(missing)}. Hãy kết luận từng output bằng finish_review.")
                continue
            result.status = "done"
            break

        result.finished = dict(self.finished)
        result.usage = dict(self.usage)
        result.cost_usd = self.cost_usd()
        result.run_dir = str(self.run_dir or "")
        self.log(
            f"[Gemini] Kết thúc: {result.status} | {result.turns} lượt | kết luận {result.finished or '-'} | "
            f"~{result.cost_usd:.3f} USD ({self.usage['input_tokens']:,} in / {self.usage['output_tokens']:,} out / "
            f"{self.usage['thinking_tokens']:,} thinking)"
            + (f" | {result.error}" if result.error else "")
        )
        self._save_transcript(result)
        return result

    # ------------------------------------------------------------ persistence

    def _save_transcript(self, result: SupervisorResult | None = None) -> None:
        if self.run_dir is None:
            return

        def _plain(x: Any) -> Any:
            if isinstance(x, dict):
                if "inlineData" in x:
                    return {"inlineData": "omitted"}
                return {k: ("…" if k == "thoughtSignature" else _plain(v)) for k, v in x.items()}
            if isinstance(x, list):
                return [_plain(v) for v in x]
            return x

        from dataclasses import asdict

        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            (self.run_dir / "transcript.json").write_text(json.dumps(_plain(self.contents), ensure_ascii=False, indent=1), encoding="utf-8")
            if result is not None:
                (self.run_dir / "result.json").write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass
