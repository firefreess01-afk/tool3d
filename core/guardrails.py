"""Hard safety rules for automated post-processing (enforced in code, not in prompts).

Any automated caller (Auto-QA Agent today, an LLM supervisor tomorrow) must go through
:func:`check_action` before running a fix, and :func:`verify_geometry_preserved` after it.

Rules encoded here come from HANDOFF_GUIDE.md section 6:
  * Master geometry is the scanned STL: texture-only fixes must not change the master OBJ
    at all, and re-texture fixes must keep its bounding box within tolerance (< 0.01 mm).
  * Never close holes on cloth / thin / soft artifacts (creates flat membranes).
  * photo-only modes: mask erode <= 6 px.
  * Colour fixes: neutral white-balance clamp <= +/-4 %.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


class GuardrailViolation(ValueError):
    """Raised when an action or its parameters violate a hard rule."""


SOFT_OR_THIN_TYPES = frozenset({"soft-deformable", "thin-2sided", "photo-only-soft", "photo-only-thin"})
PHOTO_ONLY_TYPES = frozenset({"photo-only-rigid", "photo-only-soft", "photo-only-thin"})

# Actions that may only rewrite texture / derived files; the master OBJ must stay byte-identical.
TEXTURE_ONLY_ACTIONS = frozenset({"run_delight", "run_despill_fringe", "run_view_obj_export"})
# Actions that regenerate the master OBJ from the STL; geometry must stay within tolerance.
RETEXTURE_ACTIONS = frozenset({"run_erode_and_retexture", "run_retexture_high_sharpness"})
# Actions that write a *new* file next to the master and never touch it.
SIDECAR_ACTIONS = frozenset({"run_close_holes"})

GEOMETRY_TOLERANCE_MM = 0.01
PHOTO_ONLY_GEOMETRY_TOLERANCE_MM = 0.5  # matches stage5 tolerance used by stl_free_orchestrator
PHOTO_ONLY_MAX_ERODE_PX = 6
MAX_ERODE_PX = 24
MAX_WB_CLAMP = 0.04


@dataclass(frozen=True)
class ParamSpec:
    kind: str  # "int" | "float" | "choice" | "bool"
    default: Any
    lo: float | None = None
    hi: float | None = None
    choices: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActionPolicy:
    params: dict[str, ParamSpec] = field(default_factory=dict)
    blocked_types: frozenset[str] = frozenset()
    reason_blocked: str = ""


ACTION_POLICIES: dict[str, ActionPolicy] = {
    "run_delight": ActionPolicy(),
    "run_despill_fringe": ActionPolicy(
        params={
            "bg_mode": ParamSpec("choice", "auto", choices=("auto", "blue", "green")),
            "strength": ParamSpec("float", 0.92, lo=0.3, hi=0.95),
        }
    ),
    "run_erode_and_retexture": ActionPolicy(
        params={"bump_erode_px": ParamSpec("int", 8, lo=1, hi=16)},
        blocked_types=PHOTO_ONLY_TYPES,
        reason_blocked="chế độ photo-only không có STL nên không hỗ trợ re-texture Stage 4 tự động",
    ),
    "run_retexture_high_sharpness": ActionPolicy(
        blocked_types=PHOTO_ONLY_TYPES,
        reason_blocked="chế độ photo-only không có STL nên không hỗ trợ re-texture Stage 4 tự động",
    ),
    "run_close_holes": ActionPolicy(
        blocked_types=SOFT_OR_THIN_TYPES,
        reason_blocked="Không bịt lỗ trên hiện vật vải / mỏng / mềm (tạo màng phẳng sai hình học)",
    ),
    "run_view_obj_export": ActionPolicy(),
}


def _coerce(name: str, spec: ParamSpec, value: Any) -> Any:
    if value is None:
        return spec.default
    try:
        if spec.kind == "int":
            v: Any = int(value)
        elif spec.kind == "float":
            v = float(value)
            if not np.isfinite(v):
                raise ValueError
        elif spec.kind == "bool":
            v = bool(value)
        elif spec.kind == "choice":
            v = str(value).strip().lower()
            if v not in spec.choices:
                raise GuardrailViolation(f"Tham số `{name}`={value!r} không hợp lệ; chỉ nhận {list(spec.choices)}")
            return v
        else:  # pragma: no cover - programming error
            raise GuardrailViolation(f"Kiểu tham số không hỗ trợ: {spec.kind}")
    except (TypeError, ValueError) as exc:
        raise GuardrailViolation(f"Tham số `{name}`={value!r} không đúng kiểu {spec.kind}") from exc
    if spec.lo is not None and v < spec.lo:
        raise GuardrailViolation(f"Tham số `{name}`={v} nhỏ hơn giới hạn {spec.lo}")
    if spec.hi is not None and v > spec.hi:
        raise GuardrailViolation(f"Tham số `{name}`={v} vượt giới hạn {spec.hi}")
    return v


def check_action(action: str, params: dict[str, Any] | None, artifact_type: str) -> dict[str, Any]:
    """Validate an automated fix request. Returns the normalized parameters or raises GuardrailViolation."""
    params = dict(params or {})
    pol = ACTION_POLICIES.get(action)
    if pol is None:
        raise GuardrailViolation(f"Hành động `{action}` không nằm trong danh sách cho phép")
    at = (artifact_type or "unknown").strip().lower()
    if at in pol.blocked_types:
        raise GuardrailViolation(f"`{action}` bị chặn cho `{at}`: {pol.reason_blocked}")
    unknown = set(params) - set(pol.params)
    if unknown:
        raise GuardrailViolation(f"`{action}` không nhận tham số {sorted(unknown)}")
    out = {name: _coerce(name, spec, params.get(name)) for name, spec in pol.params.items()}
    return out


def check_mask_erode(artifact_type: str, erode_px: int) -> int:
    at = (artifact_type or "").strip().lower()
    limit = PHOTO_ONLY_MAX_ERODE_PX if at in PHOTO_ONLY_TYPES else MAX_ERODE_PX
    e = int(erode_px)
    if e < 0 or e > limit:
        raise GuardrailViolation(f"mask_erode_px={e} vượt giới hạn {limit}px cho `{at or 'unknown'}`")
    return e


def check_wb_clamp(gain_delta: float) -> float:
    g = float(gain_delta)
    if abs(g) > MAX_WB_CLAMP + 1e-9:
        raise GuardrailViolation(f"Cân bằng trắng {g:+.3f} vượt giới hạn ±{MAX_WB_CLAMP:.0%} (quy tắc bảo toàn sắc độ)")
    return g


def geometry_tolerance_mm(artifact_type: str) -> float:
    return PHOTO_ONLY_GEOMETRY_TOLERANCE_MM if (artifact_type or "").lower() in PHOTO_ONLY_TYPES else GEOMETRY_TOLERANCE_MM


def obj_geometry_fingerprint(obj_path: Path, chunk_lines: int = 500_000) -> dict[str, Any]:
    """Stream an OBJ and return vertex count, bbox and centroid (works on 700 MB files without loading faces)."""
    obj_path = Path(obj_path)
    n = 0
    vmin = np.full(3, np.inf)
    vmax = np.full(3, -np.inf)
    vsum = np.zeros(3, dtype=np.float64)
    buf: list[str] = []

    def _flush() -> None:
        nonlocal n, vmin, vmax, vsum
        if not buf:
            return
        arr = np.loadtxt(buf, dtype=np.float64, usecols=(1, 2, 3), ndmin=2)
        n += arr.shape[0]
        vmin = np.minimum(vmin, arr.min(axis=0))
        vmax = np.maximum(vmax, arr.max(axis=0))
        vsum += arr.sum(axis=0)
        buf.clear()

    with open(obj_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                buf.append(line)
                if len(buf) >= chunk_lines:
                    _flush()
    _flush()
    if n == 0:
        return {"vertex_count": 0, "bbox_min": None, "bbox_max": None, "centroid": None}
    return {
        "vertex_count": n,
        "bbox_min": vmin.tolist(),
        "bbox_max": vmax.tolist(),
        "centroid": (vsum / n).tolist(),
    }


def verify_geometry_preserved(
    action: str,
    artifact_type: str,
    before_sha256: str | None,
    after_sha256: str | None,
    before_fp: dict[str, Any] | None = None,
    after_fp: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check the master OBJ after a fix. Returns {"ok": bool, "detail": str, ...}."""
    if action in TEXTURE_ONLY_ACTIONS or action in SIDECAR_ACTIONS:
        if before_sha256 is None:
            return {"ok": True, "detail": "Không có Master OBJ để so sánh"}
        ok = before_sha256 == after_sha256
        return {
            "ok": ok,
            "detail": "Master OBJ giữ nguyên byte-for-byte" if ok else "Master OBJ bị thay đổi bởi bước sửa chỉ-texture",
        }
    if action in RETEXTURE_ACTIONS:
        if not before_fp or not after_fp or before_fp.get("bbox_min") is None or after_fp.get("bbox_min") is None:
            return {"ok": False, "detail": "Thiếu dữ liệu hình học để kiểm tra sau re-texture"}
        tol = geometry_tolerance_mm(artifact_type)
        b0 = np.array(before_fp["bbox_max"]) - np.array(before_fp["bbox_min"])
        b1 = np.array(after_fp["bbox_max"]) - np.array(after_fp["bbox_min"])
        c0 = (np.array(before_fp["bbox_max"]) + np.array(before_fp["bbox_min"])) / 2
        c1 = (np.array(after_fp["bbox_max"]) + np.array(after_fp["bbox_min"])) / 2
        size_err = float(np.max(np.abs(b1 - b0)))
        center_err = float(np.max(np.abs(c1 - c0)))
        ok = size_err <= tol and center_err <= tol
        return {
            "ok": ok,
            "detail": f"bbox size err={size_err:.6f} mm, center err={center_err:.6f} mm (tol {tol} mm)",
            "size_err_mm": size_err,
            "center_err_mm": center_err,
            "tolerance_mm": tol,
        }
    return {"ok": False, "detail": f"Không có quy tắc kiểm tra hình học cho `{action}`"}
