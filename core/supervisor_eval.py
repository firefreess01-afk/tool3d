"""Phase 5: evaluate an AI supervisor against outputs whose correct verdict is known.

Each item of ``supervisor_eval_set.yaml`` is reviewed in read-only mode (no fix / pipeline /
rollback tools; reports written under the eval folder, never into the output), then the verdict
is compared with the expected answers.

    python -m core.supervisor_eval plan                      # show what would run, no API call
    python -m core.supervisor_eval run --provider gemini     # run every item
    python -m core.supervisor_eval run --only output_3d3     # one item
    python -m core.supervisor_eval score _supervisor_runs/eval_20261211_120000   # re-score saved results

Scores
  correct      verdict is in ``expected``
  false_accept verdict accept although accept is not expected  (the dangerous error; must be 0)
  false_alarm  accept expected but the AI asked for review / rejected
  no_verdict   the session ended without finish_review (API error, budget, ...)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import yaml

from core.agent_tools import deny_all
from core.claude_supervisor import RUNS_DIRNAME, run_supervisor

VERDICTS = ("accept", "needs_review", "reject")
DEFAULT_SET = "supervisor_eval_set.yaml"


class _NoExecutor:
    """Read-only runs never offer tools that reach the executor."""

    def run_fix(self, *_a: Any, **_k: Any) -> bool:
        raise RuntimeError("read-only evaluation: run_fix is not available")

    def run_pipeline(self, *_a: Any, **_k: Any) -> dict[str, Any]:
        raise RuntimeError("read-only evaluation: run_pipeline is not available")


def load_eval_set(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    items = []
    for i, it in enumerate(data.get("items") or []):
        exp = it.get("expected")
        exp = [exp] if isinstance(exp, str) else list(exp or [])
        bad = [e for e in exp if e not in VERDICTS]
        if not it.get("out_dir") or not exp or bad:
            raise ValueError(f"Mục #{i + 1} không hợp lệ: cần out_dir và expected ⊂ {VERDICTS} (lỗi: {bad or 'thiếu'})")
        items.append({"out_dir": str(it["out_dir"]), "expected": exp, "confirmed": bool(it.get("confirmed")), "source": it.get("source", "")})
    return items


def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """rows: {out_dir, expected, verdict|None, cost_usd, turns, elapsed_sec} -> summary."""
    n = len(rows)
    judged = [r for r in rows if r.get("verdict")]
    correct = sum(1 for r in judged if r["verdict"] in r["expected"])
    false_accept = [r["out_dir"] for r in judged if r["verdict"] == "accept" and "accept" not in r["expected"]]
    false_alarm = [r["out_dir"] for r in judged if "accept" in r["expected"] and r["verdict"] != "accept"]
    return {
        "items": n,
        "judged": len(judged),
        "correct": correct,
        "accuracy": round(correct / len(judged), 3) if judged else None,
        "false_accept": false_accept,
        "false_alarm": false_alarm,
        "no_verdict": [r["out_dir"] for r in rows if not r.get("verdict")],
        "unconfirmed_answers": [r["out_dir"] for r in rows if not r.get("confirmed")],
        "total_cost_usd": round(sum(float(r.get("cost_usd") or 0) for r in rows), 4),
        "total_turns": sum(int(r.get("turns") or 0) for r in rows),
        "total_elapsed_sec": round(sum(float(r.get("elapsed_sec") or 0) for r in rows), 1),
        "passed": bool(judged) and not false_accept and len(judged) == n,
    }


def render_markdown(rows: list[dict[str, Any]], summary: dict[str, Any], provider: str) -> str:
    def mark(r: dict[str, Any]) -> str:
        if not r.get("verdict"):
            return "⚠ không kết luận"
        if r["verdict"] in r["expected"]:
            return "✔ đúng"
        return "✖ DUYỆT NHẦM" if r["verdict"] == "accept" else "✖ báo động thừa" if "accept" in r["expected"] else "✖ sai"

    lines = [
        f"# Đánh giá supervisor — {provider} — {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"Đúng **{summary['correct']}/{summary['judged']}** kết luận"
        f" · duyệt nhầm **{len(summary['false_accept'])}** · báo động thừa {len(summary['false_alarm'])}"
        f" · không kết luận {len(summary['no_verdict'])}"
        f" · {summary['total_turns']} lượt · ~{summary['total_cost_usd']} USD · {summary['total_elapsed_sec']} s",
        "",
        "| Output | Đáp án | AI kết luận | Kết quả | Lượt | USD | Giây | Ghi chú |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        exp = "/".join(r["expected"]) + ("" if r.get("confirmed") else " (chưa xác nhận)")
        note = (r.get("error") or r.get("summary") or "").replace("|", "/").replace("\n", " ")[:160]
        lines.append(
            f"| {r['out_dir']} | {exp} | {r.get('verdict') or '—'} | {mark(r)} | {r.get('turns', 0)} | "
            f"{r.get('cost_usd', 0)} | {r.get('elapsed_sec', 0)} | {note} |"
        )
    if summary["unconfirmed_answers"]:
        lines += ["", f"⚠ {len(summary['unconfirmed_answers'])} đáp án chưa được người xác nhận (confirmed: false) — kết quả chỉ mang tính tham khảo."]
    return "\n".join(lines) + "\n"


def run_eval(
    harness_root: Path,
    items: list[dict[str, Any]],
    provider: str | None,
    config: dict[str, Any],
    log: Callable[[str], None] = print,
    client: Any = None,
    stop_flag: Callable[[], bool] = lambda: False,
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    harness_root = Path(harness_root)
    eval_dir = harness_root / RUNS_DIRNAME / f"eval_{datetime.now():%Y%m%d_%H%M%S}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    prov = provider or (config.get("supervisor") or {}).get("provider", "claude")
    rows: list[dict[str, Any]] = []
    for it in items:
        if stop_flag():
            break
        row: dict[str, Any] = dict(it)
        if not (harness_root / it["out_dir"]).is_dir():
            row.update(verdict=None, error="thư mục output không tồn tại")
            rows.append(row)
            continue
        log(f"[Eval] === {it['out_dir']} (đáp án: {'/'.join(it['expected'])}) ===")
        t0 = time.time()
        res = run_supervisor(
            harness_root,
            _NoExecutor(),
            deny_all,
            "eval_review",
            log,
            stop_flag=stop_flag,
            config=config,
            client=client,
            provider=prov,
            read_only=True,
            run_dir=eval_dir / it["out_dir"],
            out_dir=it["out_dir"],
        )
        rep_path = eval_dir / it["out_dir"] / "reports" / it["out_dir"] / "supervisor_report.json"
        rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
        row.update(
            verdict=res.finished.get(it["out_dir"]),
            status=res.status,
            turns=res.turns,
            cost_usd=res.cost_usd,
            elapsed_sec=round(time.time() - t0, 1),
            error=res.error,
            summary=rep.get("summary", ""),
            issues=rep.get("issues", []),
        )
        rows.append(row)
        (eval_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = score(rows)
    _write_reports(eval_dir, rows, summary, prov)
    return eval_dir, rows, summary


def _write_reports(eval_dir: Path, rows: list[dict[str, Any]], summary: dict[str, Any], provider: str) -> None:
    (eval_dir / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (eval_dir / "eval_report.json").write_text(
        json.dumps({"provider": provider, "summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (eval_dir / "eval_report.md").write_text(render_markdown(rows, summary, provider), encoding="utf-8")


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m core.supervisor_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--set", default=DEFAULT_SET, help="file bộ mẫu (mặc định supervisor_eval_set.yaml)")
        p.add_argument("--only", nargs="*", help="chỉ chạy các out_dir này")
        p.add_argument("--provider", choices=["claude", "gemini"])
    sc = sub.add_parser("score")
    sc.add_argument("eval_dir")
    a = ap.parse_args(argv)

    harness_root = Path(__file__).resolve().parents[1]
    if a.cmd == "score":
        d = Path(a.eval_dir)
        rows = json.loads((d / "rows.json").read_text(encoding="utf-8"))
        prov = json.loads((d / "eval_report.json").read_text(encoding="utf-8")).get("provider", "?") if (d / "eval_report.json").is_file() else "?"
        summary = score(rows)
        _write_reports(d, rows, summary, prov)
        print(render_markdown(rows, summary, prov))
        return 0 if summary["passed"] else 1

    from core.state import load_config

    config = load_config(harness_root / "config.yaml")
    set_path = Path(a.set) if Path(a.set).is_absolute() else harness_root / a.set
    items = load_eval_set(set_path)
    if a.only:
        items = [it for it in items if it["out_dir"] in set(a.only)]
    prov = a.provider or (config.get("supervisor") or {}).get("provider", "claude")
    print(
        f"Provider: {prov} · {len(items)} mục · chế độ chỉ chấm: không sửa, không đụng file sản phẩm/phiên bản; "
        f"chỉ ghi ảnh bằng chứng qa_*.png vào output (như Auto-QA)"
    )
    for it in items:
        flag = "" if it["confirmed"] else "  [đáp án chưa xác nhận]"
        print(f"  - {it['out_dir']}: đáp án {'/'.join(it['expected'])}{flag}")
    if a.cmd == "plan":
        return 0

    eval_dir, rows, summary = run_eval(harness_root, items, prov, config)
    print(render_markdown(rows, summary, prov))
    print(f"Báo cáo: {eval_dir / 'eval_report.md'}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(_main())
