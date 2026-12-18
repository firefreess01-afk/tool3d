"""Run one automated post-processing fix with snapshot -> guard -> measure -> keep-or-rollback.

    result = run_guarded_fix(out_dir, "run_delight", {}, artifact_type, run_fn, log)

``run_fn(params) -> bool`` performs the actual work (subprocess, Blender, ...).
Any of these triggers an automatic rollback to the pre-fix snapshot:
  * run_fn returns False or raises (partial writes are undone),
  * master geometry changed (guardrails.verify_geometry_preserved),
  * a hard metric regression (geometry, silhouette IoU, overall status got worse).
Soft regressions (texture darkness / saturation drift) are kept but reported, so a
human or the supervisor can decide.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from core import guardrails, versioning
from core.metrics import compare_metrics, get_metrics

HARD_REGRESSION_PREFIXES = ("geometry_vs_stl", "silhouette_iou", "overall")


def _master_obj(output_dir: Path) -> Path | None:
    objs = [p for p in sorted(output_dir.glob("*.obj")) if not p.stem.lower().endswith(("_view", "_watertight"))]
    return objs[0] if objs else None


def run_guarded_fix(
    output_dir: Path,
    action: str,
    params: dict[str, Any] | None,
    artifact_type: str,
    run_fn: Callable[[dict[str, Any]], bool],
    log: Callable[[str], None] | None = None,
    include_texture_stats: bool = True,
) -> dict[str, Any]:
    log = log or (lambda _m: None)
    output_dir = Path(output_dir).resolve()
    result: dict[str, Any] = {"action": action, "ok": False, "kept": False, "rolled_back": False}

    try:
        norm = guardrails.check_action(action, params, artifact_type)
    except guardrails.GuardrailViolation as exc:
        log(f"[Guardrail] Chặn `{action}`: {exc}")
        result["blocked"] = str(exc)
        return result
    result["params"] = norm

    before = get_metrics(output_dir, include_texture_stats=include_texture_stats)
    snap = versioning.snapshot_outputs(output_dir, label=f"before_{action}", reason=f"auto fix {action}", metrics=before)
    result["snapshot"] = snap["version"]
    log(f"[Version] Đã lưu {snap['version']} trước `{action}`" + (" (không đổi so với bản trước)" if snap.get("reused") else ""))

    master = _master_obj(output_dir)
    master_rel = master.relative_to(output_dir).as_posix() if master else None
    sha_before = next((e["sha256"] for e in snap["files"] if e["path"] == master_rel), None) if master_rel else None
    fp_before = guardrails.obj_geometry_fingerprint(master) if (master and action in guardrails.RETEXTURE_ACTIONS) else None

    def _rollback(why: str) -> None:
        log(f"[Version] Quay lại {snap['version']}: {why}")
        rb = versioning.rollback(output_dir, snap["version"])
        result["rolled_back"] = True
        result["rollback"] = rb
        result["rollback_reason"] = why

    try:
        ok = bool(run_fn(norm))
    except Exception as exc:  # noqa: BLE001 - any failure must leave deliverables intact
        log(f"[SafeFix] `{action}` lỗi: {exc}")
        ok = False
    if not ok:
        _rollback("bước sửa không hoàn tất")
        return result

    master_after = output_dir / master_rel if master_rel else None
    sha_after = versioning._sha256_file(master_after) if (master_after and master_after.is_file()) else None
    fp_after = (
        guardrails.obj_geometry_fingerprint(master_after)
        if (master_after and master_after.is_file() and action in guardrails.RETEXTURE_ACTIONS)
        else None
    )
    geo = guardrails.verify_geometry_preserved(action, artifact_type, sha_before, sha_after, fp_before, fp_after)
    result["geometry_check"] = geo
    if not geo["ok"]:
        _rollback(f"vi phạm bất biến hình học: {geo['detail']}")
        return result

    after = get_metrics(output_dir, include_texture_stats=include_texture_stats)
    cmp = compare_metrics(before, after)
    result["comparison"] = cmp
    hard = [r for r in cmp["regressions"] if r.startswith(HARD_REGRESSION_PREFIXES)]
    if hard:
        _rollback(f"số đo xấu đi: {', '.join(hard)}")
        return result

    soft = [r for r in cmp["regressions"] if r not in hard]
    if soft:
        log(f"[SafeFix] Cảnh báo `{action}`: {', '.join(soft)} thay đổi vượt ngưỡng — giữ kết quả, cần người xem.")
        result["needs_review"] = soft
    post = versioning.snapshot_outputs(output_dir, label=f"after_{action}", reason=f"auto fix {action}", metrics=after)
    versioning.attach_metrics(output_dir, snap["version"], {"after_version": post["version"], **cmp}, key="outcome")
    result.update(ok=True, kept=True, after_version=post["version"])
    log(f"[Version] Giữ kết quả `{action}` -> {post['version']} (cải thiện: {', '.join(cmp['improvements']) or 'không rõ'})")
    return result
