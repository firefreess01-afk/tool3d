"""Tool layer for an LLM supervisor (provider-neutral).

Every capability the supervisor may use is a :class:`ToolSpec` with a JSON-Schema input,
a handler, and a policy (needs human approval? consumes GPU budget?). The schemas are
emitted by :meth:`ToolBox.definitions` in the ``{name, description, input_schema}`` shape
used by tool-calling APIs; :meth:`ToolBox.dispatch` validates arguments, enforces path
safety / approval / budgets, runs the handler and returns a JSON-safe result. Every call
is appended to an audit log.

Heavy work (photogrammetry runs, Blender/Metashape fixes) goes through an injected
:class:`Executor` so this module does not depend on the web server and can be tested
with a fake.

Tools
  observe: list_outputs, inspect_input, get_metrics, render_qa_views, get_reference_photos,
           list_versions, diff_versions
  act:     apply_fix, run_pipeline
  manage:  rollback_version, request_human_review, finish_review
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

from core import guardrails, versioning
from core.metrics import get_metrics
from core.safe_fix import run_guarded_fix

SUPERVISOR_DIRNAME = "_supervisor"
ARTIFACT_TYPES = ["rigid", "rigid-multiface", "thin-2sided", "soft-deformable", "photo-only-rigid", "photo-only-soft", "photo-only-thin"]
FIX_ACTIONS = sorted(guardrails.ACTION_POLICIES)
MASTER_RENDER_MAX_MB = 300  # above this, render the decimated *_view.obj instead (Open3D load time)
MUTATING_TOOLS = frozenset({"apply_fix", "run_pipeline", "rollback_version"})


# ---------------------------------------------------------------------------
# executor protocol (implemented by app_ui.JobExecutor; faked in tests)
# ---------------------------------------------------------------------------


class Executor(Protocol):
    def run_fix(self, out_dir: Path, action: str, params: dict[str, Any]) -> bool:
        """Perform one fix action in place. Snapshot/guard/rollback is done by the caller."""

    def run_pipeline(
        self,
        input_dir: Path,
        mode: str,
        engine: str | None,
        resume: bool,
        mask_erode_px: int | None,
        target_size_mm: float | None = None,
    ) -> dict[str, Any]:
        """Run main.py for one artifact. Returns {"ok": bool, "out_dir": str, "exit_code": int}."""


Approver = Callable[[str, dict[str, Any], str], bool]


def deny_all(_tool: str, _args: dict[str, Any], _reason: str) -> bool:
    return False


# ---------------------------------------------------------------------------
# minimal JSON-Schema validation (subset used by our tool schemas)
# ---------------------------------------------------------------------------


class ToolInputError(ValueError):
    pass


_PY_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
}


def validate_schema(value: Any, schema: dict[str, Any], path: str = "input") -> None:
    t = schema.get("type")
    if t:
        ok = isinstance(value, _PY_TYPES[t]) and not (t in ("integer", "number") and isinstance(value, bool))
        if not ok:
            raise ToolInputError(f"{path}: cần kiểu {t}, nhận {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise ToolInputError(f"{path}: giá trị {value!r} không thuộc {schema['enum']}")
    if t in ("integer", "number"):
        if "minimum" in schema and value < schema["minimum"]:
            raise ToolInputError(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ToolInputError(f"{path}: {value} > maximum {schema['maximum']}")
    if t == "string" and "maxLength" in schema and len(value) > schema["maxLength"]:
        raise ToolInputError(f"{path}: chuỗi dài hơn {schema['maxLength']} ký tự")
    if t == "object":
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in value:
                raise ToolInputError(f"{path}: thiếu trường bắt buộc `{req}`")
        if schema.get("additionalProperties") is False:
            extra = set(value) - set(props)
            if extra:
                raise ToolInputError(f"{path}: trường không hợp lệ {sorted(extra)}")
        for k, v in value.items():
            if k in props:
                validate_schema(v, props[k], f"{path}.{k}")
    if t == "array":
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ToolInputError(f"{path}: quá {schema['maxItems']} phần tử")
        if "items" in schema:
            for i, v in enumerate(value):
                validate_schema(v, schema["items"], f"{path}[{i}]")


def _obj(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required or [], "additionalProperties": False}


_OUT_DIR = {
    "type": "string",
    "maxLength": 260,
    "description": "Tên thư mục output (vd. `output_3d3`) hoặc đường dẫn tuyệt đối tới nó, nằm trong thư mục harness.",
}
_VERSION = {"type": "string", "maxLength": 16, "description": "Mã phiên bản, vd. `v003`."}


# ---------------------------------------------------------------------------
# toolbox
# ---------------------------------------------------------------------------


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    kind: str  # observe | act | manage
    needs_approval: Callable[[dict[str, Any]], str | None] = lambda _a: None  # returns reason when approval needed
    gpu_cost: Callable[[dict[str, Any]], int] = lambda _a: 0


@dataclass
class Budget:
    max_gpu_jobs: int = 3
    max_fix_calls: int = 8
    max_calls: int = 60
    gpu_jobs: int = 0
    fix_calls: int = 0
    calls: int = 0


@dataclass
class ToolBox:
    harness_root: Path
    executor: Executor
    approver: Approver = deny_all
    log: Callable[[str], None] = lambda _m: None
    budget: Budget = field(default_factory=Budget)
    audit_path: Path | None = None
    stop_flag: Callable[[], bool] = lambda: False
    # Evaluation mode: tools that change deliverables or versions are not offered at all, and
    # review/finish reports go to ``report_dir/<output name>/`` instead of the output folder.
    # (render_qa_views / get_reference_photos still write their qa_* images, as Auto-QA does.)
    read_only: bool = False
    report_dir: Path | None = None

    def __post_init__(self) -> None:
        self.harness_root = Path(self.harness_root).resolve()
        self._lock = threading.Lock()
        self.audit: list[dict[str, Any]] = []
        specs = self._build_specs()
        if self.read_only:
            specs = [t for t in specs if t.name not in MUTATING_TOOLS]
        self._tools: dict[str, ToolSpec] = {t.name: t for t in specs}

    # ------------------------------------------------------------ public API

    def definitions(self) -> list[dict[str, Any]]:
        return [{"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def dispatch(self, name: str, args: dict[str, Any] | None) -> dict[str, Any]:
        args = dict(args or {})
        started = datetime.now(timezone.utc)
        result: dict[str, Any]
        try:
            result = self._dispatch(name, args)
        except ToolInputError as exc:
            result = {"ok": False, "error": f"Tham số không hợp lệ: {exc}"}
        except guardrails.GuardrailViolation as exc:
            result = {"ok": False, "error": f"Guardrail: {exc}"}
        except versioning.VersioningError as exc:
            result = {"ok": False, "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - a tool error must reach the model, not crash the loop
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        rec = {
            "at": started.isoformat(),
            "tool": name,
            "args": args,
            "ok": bool(result.get("ok")),
            "error": result.get("error"),
            "elapsed_sec": round((datetime.now(timezone.utc) - started).total_seconds(), 2),
        }
        self.audit.append(rec)
        if self.audit_path is not None:
            try:
                self.audit_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.audit_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            except OSError:
                pass
        return result

    # ------------------------------------------------------------ internals

    def _dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        spec = self._tools.get(name)
        if spec is None:
            return {"ok": False, "error": f"Không có tool `{name}`. Tool hợp lệ: {self.names()}"}
        if self.stop_flag():
            return {"ok": False, "error": "Người dùng đã yêu cầu dừng phiên giám sát."}
        validate_schema(args, spec.input_schema)
        with self._lock:
            if self.budget.calls >= self.budget.max_calls:
                return {"ok": False, "error": f"Hết ngân sách {self.budget.max_calls} lượt gọi tool cho phiên này."}
            gpu = spec.gpu_cost(args)
            if gpu and self.budget.gpu_jobs + gpu > self.budget.max_gpu_jobs:
                return {"ok": False, "error": f"Hết ngân sách GPU ({self.budget.max_gpu_jobs} job nặng / phiên)."}
            if name == "apply_fix" and self.budget.fix_calls >= self.budget.max_fix_calls:
                return {"ok": False, "error": f"Hết ngân sách {self.budget.max_fix_calls} lần sửa / phiên."}
            self.budget.calls += 1
        reason = spec.needs_approval(args)
        if reason:
            self.log(f"[Supervisor] Chờ duyệt `{name}`: {reason}")
            if not self.approver(name, args, reason):
                return {"ok": False, "denied": True, "error": f"Người duyệt không cho phép `{name}` ({reason})."}
        with self._lock:
            self.budget.gpu_jobs += gpu
            if name == "apply_fix":
                self.budget.fix_calls += 1
        self.log(f"[Supervisor] Gọi tool `{name}` {json.dumps(args, ensure_ascii=False)[:200]}")
        out = spec.handler(args)
        out.setdefault("ok", True)
        return out

    def _out_dir(self, value: str) -> Path:
        p = Path(value)
        if not p.is_absolute():
            p = self.harness_root / p
        p = p.resolve()
        if p.parent != self.harness_root or not p.name.lower().startswith("output"):
            raise ToolInputError(f"`{value}` không phải thư mục output_* trong harness")
        if not p.is_dir():
            raise ToolInputError(f"Thư mục output không tồn tại: {p.name}")
        return p

    def _sup_dir(self, out_dir: Path) -> Path:
        d = (Path(self.report_dir) / out_dir.name) if self.report_dir else (out_dir / SUPERVISOR_DIRNAME)
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def _artifact_type(out_dir: Path) -> str:
        try:
            return str(json.loads((out_dir / "report.json").read_text(encoding="utf-8")).get("artifact_type", "unknown"))
        except Exception:
            return "unknown"

    # ------------------------------------------------------------ handlers

    def _h_list_outputs(self, a: dict[str, Any]) -> dict[str, Any]:
        items = []
        for d in sorted(self.harness_root.glob("output*")):
            if not d.is_dir():
                continue
            m = get_metrics(d, include_texture_stats=False)
            sup = d / SUPERVISOR_DIRNAME / "supervisor_report.json"
            items.append(
                {
                    "out_dir": d.name,
                    "artifact_type": m["artifact_type"],
                    "engine": m["engine"],
                    "overall": m["overall"],
                    "failed_checks": [c["key"] for c in m["checks"] if c["status"] == "fail"],
                    "qa_score": (m["qa_review"] or {}).get("score"),
                    "versions": len(versioning.list_versions(d)),
                    "supervisor_verdict": json.loads(sup.read_text(encoding="utf-8")).get("verdict") if sup.is_file() else None,
                }
            )
        return {"outputs": items}

    def _h_inspect_input(self, a: dict[str, Any]) -> dict[str, Any]:
        from core.batch_manager import scan_artifact_folder

        p = Path(a["input_dir"])
        if not p.is_dir():
            raise ToolInputError(f"Thư mục input không tồn tại: {p}")
        scan = scan_artifact_folder(p, outputs_root=self.harness_root)
        return {"scan": asdict(scan)}

    def _h_get_metrics(self, a: dict[str, Any]) -> dict[str, Any]:
        return {"metrics": get_metrics(self._out_dir(a["out_dir"]), include_texture_stats=a.get("include_texture_stats", True))}

    def _h_render_qa_views(self, a: dict[str, Any]) -> dict[str, Any]:
        from core.auto_qa_agent import render_strict_lit_and_clay_qa

        od = self._out_dir(a["out_dir"])
        m = get_metrics(od, include_texture_stats=False)
        master = (m["files"] or {}).get("master_obj")
        if not master:
            return {"ok": False, "error": "Không có Master OBJ để render"}
        obj = Path(master["path"])
        view = obj.with_name(f"{obj.stem}_view.obj")
        source = a.get("source") or ("view" if master["mb"] > MASTER_RENDER_MAX_MB and view.is_file() else "master")
        src = view if (source == "view" and view.is_file()) else obj
        lit, clay = od / "qa_strict_lit.png", od / "qa_strict_clay.png"
        ok_l, ok_c, topo = render_strict_lit_and_clay_qa(
            src, lit, clay, self.harness_root, log_cb=self.log, y_up=(src == view)  # *_view.obj is Y-up
        )
        return {
            "ok": ok_l or ok_c,
            "images": [str(p) for p, ok in ((lit, ok_l), (clay, ok_c)) if ok],
            "rendered_from": src.name,
            "topology": topo,
        }

    def _h_get_reference_photos(self, a: dict[str, Any]) -> dict[str, Any]:
        from core.auto_qa_agent import build_reference_photo_sheet

        od = self._out_dir(a["out_dir"])
        sheet, names = build_reference_photo_sheet(od, self.harness_root, max_photos=int(a.get("max_photos", 6)))
        if sheet is None:
            return {"ok": False, "error": "Không tìm thấy ảnh chụp gốc cho hiện vật này"}
        return {"images": [str(sheet)], "photos": names}

    def _h_list_versions(self, a: dict[str, Any]) -> dict[str, Any]:
        return {"versions": versioning.list_versions(self._out_dir(a["out_dir"]))}

    def _h_diff_versions(self, a: dict[str, Any]) -> dict[str, Any]:
        od = self._out_dir(a["out_dir"])
        res: dict[str, Any] = {"files": versioning.diff_versions(od, a["version_a"], a["version_b"])}
        ms = []
        for v in (a["version_a"], a["version_b"]):
            man = json.loads((od / versioning.VERSIONS_DIRNAME / v / versioning.MANIFEST_NAME).read_text(encoding="utf-8"))
            ms.append(man.get("metrics") or {})
        if all(ms):
            from core.metrics import compare_metrics

            res["metrics"] = compare_metrics(ms[0], ms[1])
        return res

    def _h_apply_fix(self, a: dict[str, Any]) -> dict[str, Any]:
        od = self._out_dir(a["out_dir"])
        action = a["action"]
        res = run_guarded_fix(
            od,
            action,
            a.get("params") or {},
            self._artifact_type(od),
            lambda params: self.executor.run_fix(od, action, params),
            log=self.log,
        )
        res["ok"] = bool(res.get("ok"))
        if res.get("blocked"):
            res["error"] = f"Guardrail: {res['blocked']}"
        elif res.get("rolled_back"):
            res["error"] = f"Đã tự quay lại {res.get('snapshot')}: {res.get('rollback_reason')}"
        return res

    def _h_run_pipeline(self, a: dict[str, Any]) -> dict[str, Any]:
        p = Path(a["input_dir"])
        if not p.is_dir():
            raise ToolInputError(f"Thư mục input không tồn tại: {p}")
        erode = a.get("mask_erode_px")
        if erode is not None:
            guardrails.check_mask_erode(a["mode"], erode)
        size = a.get("target_size_mm")
        if a["mode"] in guardrails.PHOTO_ONLY_TYPES and size is None:
            raise ToolInputError("Chế độ photo-only cần `target_size_mm` (cạnh dài thật của hiện vật, mm) vì không có STL làm thước đo")
        res = self.executor.run_pipeline(p, a["mode"], a.get("engine"), bool(a.get("resume", False)), erode, size)
        out = {"ok": bool(res.get("ok")), "out_dir": Path(res.get("out_dir", "")).name, "exit_code": res.get("exit_code")}
        if out["ok"] and res.get("out_dir"):
            od = Path(res["out_dir"])
            try:
                versioning.snapshot_outputs(od, label="pipeline_output", reason="supervisor run_pipeline")
            except versioning.VersioningError:
                pass
            m = get_metrics(od, include_texture_stats=False)
            out["overall"] = m["overall"]
            out["checks"] = m["checks"]
        elif not out["ok"]:
            out["error"] = f"Pipeline lỗi (exit={res.get('exit_code')}). Xem log job để biết chi tiết."
        return out

    def _h_rollback_version(self, a: dict[str, Any]) -> dict[str, Any]:
        od = self._out_dir(a["out_dir"])
        return {"rollback": versioning.rollback(od, a["version"])}

    def _h_request_human_review(self, a: dict[str, Any]) -> dict[str, Any]:
        od = self._out_dir(a["out_dir"])
        doc = {
            "requested_at": datetime.now(timezone.utc).isoformat(),
            "status": "pending",
            "reason": a["reason"],
            "questions": a.get("questions", []),
            "focus_images": a.get("focus_images", []),
        }
        p = self._sup_dir(od) / "review_request.json"
        p.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        self.log(f"[Supervisor] Yêu cầu người duyệt {od.name}: {a['reason']}")
        return {"review_request": str(p), "status": "pending"}

    def _h_finish_review(self, a: dict[str, Any]) -> dict[str, Any]:
        od = self._out_dir(a["out_dir"])
        m = get_metrics(od, include_texture_stats=False)
        # Pin the exact files that were judged: a person's approval later applies to this version only.
        # Evaluation runs must not write into the output, so they record no pinned version.
        final_version = None
        if not self.read_only:
            try:
                final_version = versioning.snapshot_outputs(od, "supervisor_final", reason=f"verdict={a['verdict']}")["version"]
            except Exception as exc:  # noqa: BLE001 - a report without a pinned version is still useful
                self.log(f"[Supervisor] ⚠ Không snapshot được bản cuối: {exc}")
        doc = {
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "verdict": a["verdict"],
            "summary": a["summary"],
            "issues": a.get("issues", []),
            "final_version": final_version,
            "overall_checks": m["overall"],
            "tool_calls": len(self.audit),
            "budget": asdict(self.budget),
            # Nothing is final until a person approves it in the Web Panel.
            "human_approval": "pending",
        }
        p = self._sup_dir(od) / "supervisor_report.json"
        p.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"report": str(p), "verdict": a["verdict"], "human_approval": "pending", "done": True}

    # ------------------------------------------------------------ specs

    def _build_specs(self) -> list[ToolSpec]:
        retex = guardrails.RETEXTURE_ACTIONS
        return [
            ToolSpec(
                "list_outputs",
                "Liệt kê mọi thư mục output_* với loại hiện vật, engine, kết luận kiểm tra (pass/warn/fail), "
                "các check bị fail, điểm Auto-QA cũ, số phiên bản và kết luận giám sát trước đó. Dùng để chọn việc cần làm.",
                _obj({}),
                self._h_list_outputs,
                "observe",
            ),
            ToolSpec(
                "inspect_input",
                "Quét một thư mục hiện vật ĐẦU VÀO (ảnh, mask, STL) trước khi chạy pipeline: chế độ đề xuất, số tư thế, "
                "số ảnh/mask, kích thước STL, loại nền, các vấn đề phát hiện. Chỉ đọc.",
                _obj({"input_dir": {"type": "string", "maxLength": 400, "description": "Đường dẫn tuyệt đối thư mục hiện vật."}}, ["input_dir"]),
                self._h_inspect_input,
                "observe",
            ),
            ToolSpec(
                "get_metrics",
                "Đọc toàn bộ số đo chất lượng của một output: sai số hình học so với STL, Silhouette IoU từng tư thế "
                "(sau warp nếu có), tỷ lệ align, painted ratio, real-photo QA, thống kê màu texture, và danh sách check "
                "pass/warn/fail. Luôn gọi trước khi kết luận hoặc sửa.",
                _obj(
                    {
                        "out_dir": _OUT_DIR,
                        "include_texture_stats": {"type": "boolean", "description": "Tính thống kê màu texture (mặc định true, ~1 giây)."},
                    },
                    ["out_dir"],
                ),
                self._h_get_metrics,
                "observe",
            ),
            ToolSpec(
                "render_qa_views",
                "Render 2 ảnh bằng chứng 6 góc: 3D có texture + đèn (qa_strict_lit.png) và 3D đất sét không màu "
                "(qa_strict_clay.png), kèm thống kê topology (số mảnh rời, cạnh hở, watertight). Trả về đường dẫn ảnh để xem.",
                _obj(
                    {
                        "out_dir": _OUT_DIR,
                        "source": {
                            "type": "string",
                            "enum": ["view", "master"],
                            "description": "Bỏ trống để tự chọn: `master` (lưới gốc) nếu ≤ 300 MB, ngược lại `view` (bản nhẹ).",
                        },
                    },
                    ["out_dir"],
                ),
                self._h_render_qa_views,
                "observe",
            ),
            ToolSpec(
                "get_reference_photos",
                "Tạo bảng ảnh chụp gốc của hiện vật (qa_ref_photos_sheet.png) để so màu và chi tiết với bản 3D.",
                _obj({"out_dir": _OUT_DIR, "max_photos": {"type": "integer", "minimum": 2, "maximum": 9}}, ["out_dir"]),
                self._h_get_reference_photos,
                "observe",
            ),
            ToolSpec(
                "list_versions",
                "Liệt kê các phiên bản đã lưu của một output (v001 là bản gốc của pipeline).",
                _obj({"out_dir": _OUT_DIR}, ["out_dir"]),
                self._h_list_versions,
                "observe",
            ),
            ToolSpec(
                "diff_versions",
                "So sánh 2 phiên bản: file nào đổi, và số đo tốt lên / xấu đi (nếu đã lưu số đo).",
                _obj({"out_dir": _OUT_DIR, "version_a": _VERSION, "version_b": _VERSION}, ["out_dir", "version_a", "version_b"]),
                self._h_diff_versions,
                "observe",
            ),
            ToolSpec(
                "apply_fix",
                "Chạy MỘT bước sửa hậu kỳ có bảo vệ: tự lưu phiên bản trước, kiểm tra Master OBJ không đổi, đo lại, và TỰ QUAY "
                "LẠI nếu số đo xấu đi. Hành động: run_delight (khử bóng đổ trên texture), run_despill_fringe (khử viền ám màu "
                "phông xanh; params bg_mode auto|blue|green, strength 0.3-0.95), run_erode_and_retexture (tăng co mask rồi chiếu "
                "lại texture khi có viền nền/halo; params bump_erode_px 1-16; tốn GPU, cần duyệt), run_retexture_high_sharpness "
                "(chiếu lại texture chế độ nét cao khi mờ/bóng ma; tốn GPU, cần duyệt), run_close_holes (tạo bản *_watertight.obj "
                "riêng; cấm với vải/mỏng/mềm), run_view_obj_export (xuất lại GLB hai mặt + view OBJ). Không gọi lại cùng một "
                "hành động nếu lần trước đã bị quay lại.",
                _obj(
                    {
                        "out_dir": _OUT_DIR,
                        "action": {"type": "string", "enum": FIX_ACTIONS},
                        "params": {
                            "type": "object",
                            "properties": {
                                "bg_mode": {"type": "string", "enum": ["auto", "blue", "green"]},
                                "strength": {"type": "number", "minimum": 0.3, "maximum": 0.95},
                                "bump_erode_px": {"type": "integer", "minimum": 1, "maximum": 16},
                            },
                            "additionalProperties": False,
                        },
                        "rationale": {"type": "string", "maxLength": 600, "description": "Vì sao chọn bước sửa này (ghi vào nhật ký)."},
                    },
                    ["out_dir", "action", "rationale"],
                ),
                self._h_apply_fix,
                "act",
                needs_approval=lambda a: f"`{a.get('action')}` chạy lại Stage 4 trên GPU" if a.get("action") in retex else None,
                gpu_cost=lambda a: 1 if a.get("action") in retex else 0,
            ),
            ToolSpec(
                "run_pipeline",
                "Chạy toàn bộ pipeline dựng 3D + texture cho một thư mục hiện vật đầu vào (Metashape/RealityScan, có thể mất "
                "10-40 phút GPU). Luôn cần người duyệt. Gọi inspect_input trước để chọn đúng mode.",
                _obj(
                    {
                        "input_dir": {"type": "string", "maxLength": 400},
                        "mode": {"type": "string", "enum": ARTIFACT_TYPES},
                        "engine": {"type": "string", "enum": ["auto", "metashape", "realityscan"]},
                        "resume": {"type": "boolean", "description": "Tiếp tục job dở dang thay vì tạo thư mục mới."},
                        "mask_erode_px": {"type": "integer", "minimum": 0, "maximum": 24},
                        "target_size_mm": {
                            "type": "number",
                            "minimum": 10,
                            "maximum": 5000,
                            "description": "Bắt buộc với photo-only-*: cạnh dài thật của hiện vật (mm).",
                        },
                        "rationale": {"type": "string", "maxLength": 600},
                    },
                    ["input_dir", "mode", "rationale"],
                ),
                self._h_run_pipeline,
                "act",
                needs_approval=lambda a: "chạy pipeline photogrammetry đầy đủ trên GPU",
                gpu_cost=lambda a: 1,
            ),
            ToolSpec(
                "rollback_version",
                "Khôi phục output về một phiên bản cũ (trạng thái hiện tại được lưu lại trước, nên có thể hoàn tác). Cần người duyệt.",
                _obj({"out_dir": _OUT_DIR, "version": _VERSION, "rationale": {"type": "string", "maxLength": 600}}, ["out_dir", "version", "rationale"]),
                self._h_rollback_version,
                "manage",
                needs_approval=lambda a: f"khôi phục về {a.get('version')}",
            ),
            ToolSpec(
                "request_human_review",
                "Dừng tự động và nhờ người xem khi: lỗi không có bước sửa phù hợp, số đo mâu thuẫn với ảnh, hoặc bước sửa "
                "bị quay lại 2 lần. Ghi rõ lý do và câu hỏi cụ thể.",
                _obj(
                    {
                        "out_dir": _OUT_DIR,
                        "reason": {"type": "string", "maxLength": 1000},
                        "questions": {"type": "array", "items": {"type": "string", "maxLength": 400}, "maxItems": 5},
                        "focus_images": {"type": "array", "items": {"type": "string", "maxLength": 400}, "maxItems": 6},
                    },
                    ["out_dir", "reason"],
                ),
                self._h_request_human_review,
                "manage",
            ),
            ToolSpec(
                "finish_review",
                "Kết thúc giám sát một output với kết luận accept (đạt, chờ người duyệt cuối), needs_review (cần người xem) "
                "hoặc reject (không đạt, cần chụp/dựng lại). Ghi supervisor_report.json. Gọi đúng một lần cho mỗi output.",
                _obj(
                    {
                        "out_dir": _OUT_DIR,
                        "verdict": {"type": "string", "enum": ["accept", "needs_review", "reject"]},
                        "summary": {"type": "string", "maxLength": 2000, "description": "Tóm tắt tiếng Việt: đã kiểm gì, đã sửa gì, còn gì."},
                        "issues": {"type": "array", "items": {"type": "string", "maxLength": 400}, "maxItems": 10},
                    },
                    ["out_dir", "verdict", "summary"],
                ),
                self._h_finish_review,
                "manage",
            ),
        ]
