"""Graphical Web Control Panel Server for stl-tex-harness.

Zero extra web framework dependencies (uses Python stdlib ThreadingHTTPServer).
Provides:
  - Tab 1: Single Artifact Build (auto-detect STL/poses/masks, live streaming console)
  - Tab 2: Industrial Batch Queue (auto-classify folder tree, sequential GPU execution)
  - Tab 3: Stage 6 Blender & Texture Feedback Studio (delight, close holes, crease/pin fix)
  - Tab 4: Results Gallery & Timing Benchmarks (QA 6-view lightbox, open folder/GLB)

Usage:
  python app_ui.py --port 8765
  # or double-click 3.render_dung_3d.bat
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml

from core.auto_qa_agent import (
    REVIEW_FILENAME as QA_REVIEW_FILENAME,
    QAAgentConfig,
    collect_artifact_qa_context,
    load_all_qa_reviews,
    load_qa_config,
    review_artifact_folder,
    save_qa_config,
    test_provider_connection,
)
from core.batch_manager import (
    ArtifactScanResult,
    build_cli_command,
    export_batch_summary,
    resolve_engine_output_dirname,
    resolve_unique_output_dir,
    scan_artifact_folder,
    scan_batch_root,
)
from core import versioning
from core.agent_tools import SUPERVISOR_DIRNAME
from core.artifact_presets import apply_preset_config, get_preset, public_presets, resolve_preset_mode
from core.backup_export import BackupJobManager, discover_backup_projects
from core import night_queue, quality_gate
from core.metrics import get_metrics
from core.safe_fix import run_guarded_fix
from core.state import load_config
from core.system_info import detect_system_info

HARNESS_ROOT = Path(__file__).resolve().parent
UI_DIR = HARNESS_ROOT / "ui"


def _snapshot_before(out_dir: Path, label: str, jm: "JobManager") -> None:
    """Snapshot deliverables before an in-place edit (manual / pipeline post-processing)."""
    try:
        m = versioning.snapshot_outputs(out_dir, label=label)
        jm.append_log(f"[Version] Đã lưu {m['version']} trước `{label}`" + (" (không đổi)" if m.get("reused") else ""))
    except Exception as exc:  # never block the user's job because of snapshot bookkeeping
        jm.append_log(f"[Version WARN] Không lưu được snapshot trước `{label}`: {exc}")


def _kill_tree(proc: subprocess.Popen) -> None:
    """Stop a job with all its children, so metashape.exe / blender.exe never stay behind and lock the .psx."""
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10, check=False)
        else:
            proc.terminate()
    except Exception:
        with contextlib.suppress(Exception):
            proc.terminate()


class JobManager:
    """Thread-safe single-GPU job & batch queue controller with live log streaming."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status: str = "idle"  # idle | running | done | failed | stopped
        self.job_kind: str = ""
        self.title: str = ""
        self.started_at: float = 0.0
        self.finished_at: float = 0.0
        self.queue_index: int = 0
        self.queue_total: int = 0
        self.current_stage: str = ""
        self.steps: list[dict[str, Any]] = []
        self.queue_items: list[dict[str, Any]] = []
        self.logs: list[str] = []
        self._proc: subprocess.Popen[str] | None = None
        self._stop_requested: bool = False
        self.last_records: list[dict[str, Any]] = []

    def init_steps(self, step_specs: list[tuple[str, str]]) -> None:
        with self._lock:
            self.steps = [
                {
                    "id": sid,
                    "label": lbl,
                    "status": "pending",
                    "detail": "",
                    "started_at": 0.0,
                    "elapsed_sec": 0.0,
                }
                for sid, lbl in step_specs
            ]

    def set_step(self, step_id: str, status: str = "running", detail: str = "") -> None:
        now = time.time()
        with self._lock:
            target_idx = -1
            for i, s in enumerate(self.steps):
                if s["id"] == step_id:
                    target_idx = i
                    break
            if target_idx < 0:
                return
            if status in ("running", "done"):
                for i in range(target_idx):
                    prev = self.steps[i]
                    if prev["status"] in ("pending", "running"):
                        if prev["started_at"] > 0:
                            prev["elapsed_sec"] = round(max(0.0, now - prev["started_at"]), 1)
                        prev["status"] = "done"
            cur = self.steps[target_idx]
            if status == "running" and cur["started_at"] <= 0:
                cur["started_at"] = now
            elif status in ("done", "failed", "skipped") and cur["started_at"] > 0:
                cur["elapsed_sec"] = round(max(0.0, now - cur["started_at"]), 1)
            cur["status"] = status
            if detail:
                cur["detail"] = detail
            self.current_stage = f"{cur['label']}{(' — ' + cur['detail']) if cur['detail'] else ''}"

    def init_queue_items(self, names: list[str]) -> None:
        with self._lock:
            self.queue_items = [
                {"name": nm, "status": "pending", "stage": "", "elapsed_sec": 0.0}
                for nm in names
            ]

    def update_queue_item(self, index_1based: int, status: str, stage: str = "", elapsed_sec: float | None = None) -> None:
        with self._lock:
            idx = index_1based - 1
            if 0 <= idx < len(self.queue_items):
                self.queue_items[idx]["status"] = status
                if stage:
                    self.queue_items[idx]["stage"] = stage
                if elapsed_sec is not None:
                    self.queue_items[idx]["elapsed_sec"] = round(float(elapsed_sec), 1)

    def _compute_progress_locked(self) -> int:
        if self.status == "idle":
            return 0
        if self.status == "done":
            return 100
        if len(self.queue_items) > 1:
            done_q = sum(1 for q in self.queue_items if q["status"] in ("done", "review", "failed", "skipped"))
            step_frac = self._step_fraction_locked()
            running_q = 1 if any(q["status"] == "running" for q in self.queue_items) else 0
            pct = ((done_q + running_q * step_frac) / len(self.queue_items)) * 100.0
            return int(max(1, min(99, round(pct))))
        step_frac = self._step_fraction_locked()
        return int(max(2, min(99, round(step_frac * 100.0))))

    def _step_fraction_locked(self) -> float:
        if not self.steps:
            return 0.5 if self.status == "running" else 0.0
        n = len(self.steps)
        done_cnt = sum(1 for s in self.steps if s["status"] in ("done", "skipped"))
        run_cnt = sum(1 for s in self.steps if s["status"] == "running")
        return min(1.0, (done_cnt + 0.5 * run_cnt) / n)

    def _sync_step_from_log_locked(self, clean: str) -> None:
        low = clean.lower()
        now = time.time()

        def _adv(sid: str, detail: str = "") -> None:
            idx = next((i for i, s in enumerate(self.steps) if s["id"] == sid), -1)
            if idx < 0:
                return
            for i in range(idx):
                prev = self.steps[i]
                if prev["status"] in ("pending", "running"):
                    if prev["started_at"] > 0:
                        prev["elapsed_sec"] = round(max(0.0, now - prev["started_at"]), 1)
                    prev["status"] = "done"
            cur = self.steps[idx]
            if cur["status"] != "done":
                if cur["started_at"] <= 0:
                    cur["started_at"] = now
                cur["status"] = "running"
            if detail:
                cur["detail"] = detail
            self.current_stage = f"{cur['label']}{(' — ' + cur['detail']) if cur['detail'] else ''}"
            if 1 <= self.queue_index <= len(self.queue_items):
                self.queue_items[self.queue_index - 1]["stage"] = cur["label"]

        if self.job_kind in ("single", "batch"):
            if "build-master-uv" in low or "stage 1" in low or "stl_reference" in low:
                _adv("prep", "Chuẩn hóa STL / Shared UV")
            elif "build master shared uv" in low:
                _adv("align", "Dựng Shared UV Master (RealityScan)")
            elif (
                "ms_align_and_rough" in low
                or "stage 2" in low
                or "alignphotos" in low
                or "matchphotos" in low
                or ("realityscan" in low and "align" in low)
            ):
                _adv("align", "Align Ảnh & Sparse/Rough Mesh")
            elif (
                "cloudcompare" in low
                or "icp" in low
                or "thin-plane sweep" in low
                or "tps warp" in low
                or "non-rigid" in low
                or "silhouette" in low
                or "stl_free_merge" in low
                or "stage 3" in low
            ):
                _adv("register", "Khớp không gian 3D & Audit IoU")
            elif (
                "project-shared-uv" in low
                or "shared-uv texture" in low
                or "ms_texture" in low
                or "buildtexture" in low
                or "calculatetexture" in low
                or "realityscan unwrap" in low
                or "[webglb]" in low
                or "laplacian" in low
                or "normal-gated" in low
                or "export-web-glb" in low
                or "stage 4" in low
            ):
                _adv("texture", "Chiếu Texture 8K & Bake PBR GLB")
            elif "stage5" in low or "stage 5" in low or "export_viewer_obj" in low or "verified" in low:
                _adv("verify", "Kiểm định sai số & OBJ 360°")
            elif "rendering 6-view" in low or "delight" in low or "close_holes" in low or "[auto-qa]" in low:
                _adv("post", "Render QA / Hậu kỳ")
        elif self.job_kind == "auto_qa":
            if "đang render bộ ảnh đối chiếu" in low or "topology:" in low:
                _adv("render", "Render 3D Lit & Lưới Clay")
            elif "ảnh chụp gốc" in low or "qa_ref_photos_sheet" in low:
                _adv("photos", "Ghép bảng Ảnh Chụp Gốc")
            elif "provider=" in low and "vòng " in low:
                _adv("vision", "Gọi Vision AI chấm 6 tiêu chí")
            elif "kích hoạt tự sửa" in low:
                _adv("autofix", "Tự sửa lỗi Stage 6 & chấm lại")
            elif "đã lưu báo cáo" in low:
                _adv("save", "Lưu qa_agent_review.json")
        elif self.job_kind == "supervisor":
            if clean.startswith("[Supervisor] Gọi tool `"):
                _adv("supervise", "tool " + clean.split("`")[1])
            elif "⏸ chờ duyệt" in low:
                _adv("supervise", "⏸ chờ người duyệt (tab Claude Supervisor)")
        elif self.job_kind == "stage6_fix":
            if "delight" in low or "blender" in low or "fix_feedback" in low:
                _adv("process", "Đang chạy xử lý hậu kỳ")
            elif "saved qa 6-view" in low or "qa_6view" in low:
                _adv("qa", "Render ảnh QA đối chiếu")

    def append_log(self, line: str) -> None:
        clean = line.rstrip("\r\n")
        if not clean:
            return
        with self._lock:
            self.logs.append(clean)
            if len(self.logs) > 4000:
                self.logs = self.logs[-3000:]
            self._sync_step_from_log_locked(clean)

    def snapshot(self, since: int = 0) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            elapsed = 0.0
            if self.started_at > 0:
                end_t = now if self.status == "running" else (self.finished_at or now)
                elapsed = round(max(0.0, end_t - self.started_at), 1)
            safe_since = max(0, min(since, len(self.logs)))
            steps_out = []
            for s in self.steps:
                el = s["elapsed_sec"]
                if s["status"] == "running" and s["started_at"] > 0:
                    el = round(max(0.0, now - s["started_at"]), 1)
                steps_out.append(
                    {
                        "id": s["id"],
                        "label": s["label"],
                        "status": s["status"],
                        "detail": s["detail"],
                        "elapsed_sec": el,
                    }
                )
            return {
                "status": self.status,
                "job_kind": self.job_kind,
                "title": self.title,
                "current_stage": self.current_stage,
                "progress_pct": self._compute_progress_locked(),
                "steps": steps_out,
                "queue_items": [dict(q) for q in self.queue_items],
                "queue_index": self.queue_index,
                "queue_total": self.queue_total,
                "elapsed_sec": elapsed,
                "log_next_index": len(self.logs),
                "logs": self.logs[safe_since:],
                "last_records": list(self.last_records),
            }

    def is_running(self) -> bool:
        with self._lock:
            return self.status == "running"

    def stop(self) -> bool:
        with self._lock:
            if self.status != "running":
                return False
            self._stop_requested = True
            proc = self._proc
        self.append_log("[UI] Stop requested by user. Terminating active process...")
        if proc is not None:
            _kill_tree(proc)
        return True

    def _run_subprocess(self, cmd: list[str], cwd: Path, timeout_sec: float = 0) -> int:
        self.append_log(f"$ {' '.join(cmd)}")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        with self._lock:
            self._proc = proc
        assert proc.stdout is not None
        killer = None
        if timeout_sec > 0:

            def _too_long() -> None:
                self.append_log(f"[UI] Quá {timeout_sec / 3600:.1f} giờ, dừng món này.")
                _kill_tree(proc)

            killer = threading.Timer(timeout_sec, _too_long)
            killer.daemon = True
            killer.start()
        try:
            for line in proc.stdout:
                self.append_log(line)
            rc = proc.wait()
        finally:
            if killer is not None:
                killer.cancel()
        with self._lock:
            self._proc = None
        return rc

    def start_job(
        self,
        job_kind: str,
        title: str,
        worker_fn: Any,
        queue_total: int = 1,
    ) -> bool:
        with self._lock:
            if self.status == "running":
                return False
            self.status = "running"
            self.job_kind = job_kind
            self.title = title
            self.started_at = time.time()
            self.finished_at = 0.0
            self.queue_index = 0
            self.queue_total = queue_total
            self.current_stage = "Đang khởi tạo..."
            self.steps = []
            self.queue_items = []
            self.logs = [f"[UI] Started {job_kind}: {title}"]
            self._stop_requested = False
            self.last_records = []

        def _runner() -> None:
            try:
                ok = worker_fn(self)
                now = time.time()
                with self._lock:
                    if self._stop_requested:
                        self.status = "stopped"
                        for s in self.steps:
                            if s["status"] == "running":
                                s["status"] = "failed"
                                if s["started_at"] > 0:
                                    s["elapsed_sec"] = round(max(0.0, now - s["started_at"]), 1)
                    elif ok:
                        self.status = "done"
                        for s in self.steps:
                            if s["status"] in ("pending", "running"):
                                if s["started_at"] > 0:
                                    s["elapsed_sec"] = round(max(0.0, now - s["started_at"]), 1)
                                s["status"] = "done"
                    else:
                        self.status = "failed"
                        for s in self.steps:
                            if s["status"] == "running":
                                s["status"] = "failed"
                                if s["started_at"] > 0:
                                    s["elapsed_sec"] = round(max(0.0, now - s["started_at"]), 1)
                    self.finished_at = now
            except Exception as exc:
                self.append_log(f"[UI ERROR] {exc}")
                now = time.time()
                with self._lock:
                    self.status = "failed"
                    for s in self.steps:
                        if s["status"] == "running":
                            s["status"] = "failed"
                            if s["started_at"] > 0:
                                s["elapsed_sec"] = round(max(0.0, now - s["started_at"]), 1)
                    self.finished_at = now

        t = threading.Thread(target=_runner, daemon=True)
        t.start()
        return True


JOBS = JobManager()
BACKUP_JOBS = BackupJobManager(HARNESS_ROOT)


def _detect_system_tools() -> dict[str, Any]:
    cfg = load_config(HARNESS_ROOT / "config.yaml")
    qa_cfg = load_qa_config(HARNESS_ROOT)
    return detect_system_info(HARNESS_ROOT, cfg, ollama_url=qa_cfg.ollama_url)


def _collect_outputs_summary() -> list[dict[str, Any]]:
    """Discover all output_* folders, their reports, timings, GLB/OBJ sizes, and QA images."""
    items: list[dict[str, Any]] = []
    for d in sorted(HARNESS_ROOT.glob("output_*")):
        if not d.is_dir():
            continue
        rep_path = d / "report.json"
        report: dict[str, Any] = {}
        if rep_path.is_file():
            try:
                report = json.loads(rep_path.read_text(encoding="utf-8"))
            except Exception:
                report = {}
        elif (d / "work" / "merge_texture_metrics.json").is_file():
            try:
                mrep = json.loads((d / "work" / "merge_texture_metrics.json").read_text(encoding="utf-8"))
                report = {
                    "status": "SUCCESS",
                    "artifact_type": "2chunk-metashape",
                    "total_elapsed_sec": mrep.get("elapsed_seconds"),
                    "stage1_stl_reference": {"faces": mrep.get("master_model_faces", 0)},
                }
            except Exception:
                report = {}

        qa_review_summary = None
        qa_rev_path = d / QA_REVIEW_FILENAME
        if qa_rev_path.is_file():
            try:
                qrev = json.loads(qa_rev_path.read_text(encoding="utf-8"))
                qa_review_summary = {
                    "status": qrev.get("status", "MANUAL_REVIEW"),
                    "score": qrev.get("score", 0.0),
                    "summary_vi": qrev.get("summary_vi", ""),
                    "recommended_action": qrev.get("recommended_action", ""),
                    "provider": qrev.get("provider", ""),
                    "model": qrev.get("model", ""),
                    "reviewed_at": qrev.get("reviewed_at", ""),
                    "defects_count": len(qrev.get("defects", [])),
                }
            except Exception:
                qa_review_summary = None

        supervisor_summary = None
        sup_path = d / SUPERVISOR_DIRNAME / "supervisor_report.json"
        if sup_path.is_file():
            try:
                srep = json.loads(sup_path.read_text(encoding="utf-8"))
                supervisor_summary = {
                    k: srep.get(k)
                    for k in ("verdict", "summary", "human_approval", "finished_at", "final_version", "approved_at", "approval_note")
                }
            except Exception:
                supervisor_summary = None

        glbs = sorted(d.glob("*.glb"))
        all_objs = sorted(d.glob("*.obj"))
        view_objs = [p for p in all_objs if p.stem.lower().endswith("_view")]
        master_objs = [p for p in all_objs if not p.stem.lower().endswith("_view")]
        objs = master_objs or all_objs
        qa_imgs = sorted(
            [p for p in d.glob("*.png") if p.name.lower().startswith(("qa_", "compare_", "render_"))]
        )
        # Also include QA images in root or subfolders if present
        tex_imgs = sorted([p for p in d.glob("*_textured*.png")])

        stl_ref = report.get("stage1_stl_reference", {})
        verif = report.get("stage5_verification", {})
        poses_info = report.get("poses_alignment_and_registration", [])
        ious: list[float] = []
        for p in poses_info:
            sil = p.get("registration", {}).get("silhouette_audit", {})
            if isinstance(sil, dict) and sil.get("median_iou") is not None:
                ious.append(float(sil["median_iou"]))
        if not ious:
            reg3 = report.get("stage3_registration", {})
            sil = reg3.get("silhouette_audit", {})
            if isinstance(sil, dict) and sil.get("median_iou") is not None:
                ious.append(float(sil["median_iou"]))

        eng_name = str(report.get("photogrammetry_engine", "")).strip().lower()
        if not eng_name:
            low_d = d.name.lower()
            if low_d.endswith("_realityscan") or "_realityscan_" in low_d:
                eng_name = "realityscan"
            elif low_d.endswith("_metashape") or "_metashape_" in low_d:
                eng_name = "metashape"
            else:
                eng_name = "metashape" if report else ""

        items.append(
            {
                "name": d.name,
                "dir": str(d),
                "status": report.get("status", "UNKNOWN" if not objs else "DONE"),
                "photogrammetry_engine": eng_name,
                "artifact_type": report.get("artifact_type", "rigid" if report else "unknown"),
                "completed_at": report.get("completed_at", ""),
                "total_elapsed_sec": report.get("total_elapsed_sec"),
                "stage_timings_sec": report.get("stage_timings_sec", {}),
                "faces": stl_ref.get("face_count") or stl_ref.get("triangles") or stl_ref.get("faces") or 0,
                "size_mm": stl_ref.get("orig_bbox_size") or stl_ref.get("size_mm") or [],
                "bbox_err_mm": verif.get("bbox_error_mm") or verif.get("max_bbox_error_mm"),
                "median_ious": [round(x, 4) for x in ious],
                "obj_path": str(objs[0]) if objs else "",
                "obj_mb": round(objs[0].stat().st_size / (1024 * 1024), 2) if objs else 0.0,
                "view_obj_path": str(view_objs[0]) if view_objs else "",
                "view_obj_mb": round(view_objs[0].stat().st_size / (1024 * 1024), 2) if view_objs else 0.0,
                "glb_path": str(glbs[0]) if glbs else "",
                "glb_mb": round(glbs[0].stat().st_size / (1024 * 1024), 2) if glbs else 0.0,
                "qa_images": [str(p) for p in qa_imgs],
                "texture_images": [str(p) for p in tex_imgs[:2]],
                "qa_review": qa_review_summary,
                "gate": {k: v for k, v in (quality_gate.load(d) or {}).items() if k in ("verdict", "reasons", "notes")} or None,
                "supervisor": supervisor_summary,
            }
        )
    return items


def _gate_item(jm: JobManager, out_dir: Path, rc: int, cfg: dict[str, Any]) -> tuple[str, str]:
    """(SUCCESS | NEEDS_REVIEW | FAILED, lý do) của một món vừa dựng xong."""
    if rc == quality_gate.EXIT_CODE:
        return "NEEDS_REVIEW", "; ".join((quality_gate.load(out_dir) or {}).get("reasons") or ["dừng sớm"])
    if rc != 0:
        return "FAILED", f"exit={rc}"
    if not quality_gate.settings(cfg)["enabled"]:
        return "SUCCESS", ""
    jm.set_step("post", "running", "Cổng chất lượng: so model với ảnh chụp")
    (out_dir / quality_gate.FILENAME).unlink(missing_ok=True)  # không đọc nhầm kết quả lần trước
    jm._run_subprocess([sys.executable, "-X", "utf8", "-m", "core.quality_gate", str(out_dir)], HARNESS_ROOT, timeout_sec=900)
    res = quality_gate.load(out_dir)
    if res is None:
        return "NEEDS_REVIEW", "không đo được chất lượng"
    return ("SUCCESS", "") if res["verdict"] == "ok" else ("NEEDS_REVIEW", "; ".join(res["reasons"]))


PHOTO_ONLY_MODES = {"photo-only-rigid", "photo-only-soft", "photo-only-thin"}


def _mode_from_preset(folder: Path, preset_id: str, use_stl: bool) -> str:
    """Pipeline mode for an artifact category: STL mode when the folder has a scan and it is used."""
    if not get_preset(preset_id):
        raise ValueError(f"Loại hiện vật không hợp lệ: {preset_id}")
    has_stl = bool(use_stl) and scan_artifact_folder(folder).stl_path is not None
    return resolve_preset_mode(preset_id, has_stl)


def _min_poses(mode: str) -> int:
    """Photo-only rigid works from one continuous pose; soft / thin need two opposite poses."""
    return 1 if mode == "photo-only-rigid" else 2


def _as_bool(value: Any, default: bool = True) -> bool:
    """JSON flag that may arrive as bool, number or string ('false', '0', 'no')."""
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no", "off", ""}
    return bool(value)


def _parse_target_size(mode: str, value: Any) -> float | None:
    """Real longest side (mm) for photo-only modes; they have no STL, so the scale must come from a person.

    Returns None for STL-based modes. Raises ValueError (user-facing) when missing or out of range.
    """
    if mode not in PHOTO_ONLY_MODES:
        return None
    try:
        size = float(value)
    except (TypeError, ValueError):
        raise ValueError("Chế độ photo-only cần kích thước thật của hiện vật (cạnh dài nhất, mm).") from None
    if not 10.0 <= size <= 5000.0:
        raise ValueError(f"Kích thước thật {size:g} mm ngoài khoảng hợp lệ 10–5000 mm.")
    return size


def _final_approve(out_dir: Path, decision: str, note: str = "") -> dict[str, Any]:
    """Record a person's final decision on a supervisor report.

    The decision is bound to the version Claude judged: if the deliverables changed since
    (manual fix, re-run), a fresh snapshot gets a new version number and approval is refused.
    Raises ValueError with a user-facing message.
    """
    if decision not in ("approved", "rejected"):
        raise ValueError("decision phải là approved | rejected")
    rep_path = out_dir / SUPERVISOR_DIRNAME / "supervisor_report.json"
    if not rep_path.is_file():
        raise ValueError("Chưa có báo cáo Claude Supervisor cho thư mục này.")
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    judged = rep.get("final_version")
    if not judged:
        raise ValueError("Báo cáo không ghi phiên bản đã đánh giá; hãy cho Claude review lại.")
    current = versioning.snapshot_outputs(out_dir, "approval_check", reason=f"check before {decision}")["version"]
    if current != judged:
        raise ValueError(
            f"File đã thay đổi sau khi Claude đánh giá ({judged} → {current}); hãy chạy review lại trước khi duyệt."
        )
    rep.update(
        human_approval=decision,
        approved_at=datetime.now(timezone.utc).isoformat(),
        approval_note=note,
        approved_version=judged,
    )
    tmp = rep_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, rep_path)
    return {"ok": True, "human_approval": decision, "version": judged}


def _browse_native_dialog(kind: str = "dir", initial: str = "") -> str:
    """Open native Windows Explorer folder/file picker safely in a short-lived Python child process."""
    init_dir = initial if initial and Path(initial).exists() else str(HARNESS_ROOT)
    if kind == "file":
        code = (
            "import tkinter as tk; from tkinter import filedialog; "
            "r=tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
            f"p=filedialog.askopenfilename(initialdir={init_dir!r}, "
            "filetypes=[('3D Models', '*.obj *.stl *.glb'), ('All', '*.*')]); "
            "print(p or '')"
        )
    else:
        code = (
            "import tkinter as tk; from tkinter import filedialog; "
            "r=tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
            f"p=filedialog.askdirectory(initialdir={init_dir!r}); "
            "print(p or '')"
        )
    try:
        out = subprocess.check_output([sys.executable, "-c", code], text=True, timeout=120).strip()
        return out
    except Exception:
        return ""


def _render_qa_6view_helper(obj_path: Path, out_png: Path, jobs: JobManager) -> None:
    """Render a crisp 6-view QA grid PNG for any finished textured OBJ."""
    code = f"""
import open3d as o3d, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
obj_p = Path({str(obj_path)!r})
out_p = Path({str(out_png)!r})
mesh = o3d.io.read_triangle_mesh(str(obj_p), enable_post_processing=True)
mesh.compute_vertex_normals()
c = mesh.get_center()
ext = np.linalg.norm(mesh.get_max_bound() - mesh.get_min_bound())
views = [
    ("Top +Z", [0,0,1], [0,1,0]),
    ("Bottom -Z", [0,0,-1], [0,1,0]),
    ("Front -Y", [0,-1,0], [0,0,1]),
    ("Back +Y", [0,1,0], [0,0,1]),
    ("Iso 1", [0.6,-0.7,0.55], [0,0,1]),
    ("Iso 2", [-0.6,0.7,-0.55], [0,0,-1]),
]
vis = o3d.visualization.Visualizer()
vis.create_window(width=640, height=540, visible=False)
vis.add_geometry(mesh)
opt = vis.get_render_option()
opt.background_color = np.array([0.14, 0.15, 0.18])
opt.mesh_show_back_face = True
opt.light_on = False
tiles = []
for lbl, front, up in views:
    vc = vis.get_view_control()
    vc.set_lookat(c)
    vc.set_front(front)
    vc.set_up(up)
    vc.set_zoom(0.72)
    vis.poll_events(); vis.update_renderer()
    vis.poll_events(); vis.update_renderer()
    img = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([8,8,165,36], fill=(15,20,28))
    d.text((16,14), lbl, fill=(245,248,255))
    tiles.append(im)
vis.destroy_window()
grid = Image.new("RGB", (640*3, 540*2), (24,26,32))
for i, im in enumerate(tiles):
    grid.paste(im, ((i%3)*640, (i//3)*540))
grid.save(out_p)
print("Saved QA 6-view:", out_p)
"""
    jobs._run_subprocess([sys.executable, "-c", code], HARNESS_ROOT)


def _write_override_config(out_dir: Path, overrides: dict[str, Any]) -> Path:
    cfg = copy.deepcopy(load_config(HARNESS_ROOT / "config.yaml"))
    preset_id = str(overrides.get("preset") or "").strip()
    if get_preset(preset_id):
        # category defaults first; explicit Panel fields below still win
        cfg = apply_preset_config(cfg, preset_id)
        cfg["artifact_preset"] = preset_id
    ms = cfg.setdefault("metashape", {})
    if overrides.get("engine") in {"auto", "metashape", "realityscan"}:
        cfg.setdefault("photogrammetry", {})["engine"] = str(overrides["engine"])
    if "mask_erode_px" in overrides:
        ms["mask_erode_px"] = int(overrides["mask_erode_px"])
    t_mm = overrides.get("sheet_thickness_mm")
    if t_mm not in (None, ""):
        try:
            t_val = float(t_mm)
        except (TypeError, ValueError):
            t_val = 0.0
        if 0.1 <= t_val <= 20.0:  # photo-only-thin sheet thickness (paper 0.1-1, cloth 1-3)
            cfg.setdefault("multiface", {})["thin_sheet_thickness_mm"] = t_val
    if "texture_size" in overrides:
        ms["texture_size"] = int(overrides["texture_size"])
    if "web_glb_texture_size" in overrides:
        ms["web_glb_texture_size"] = int(overrides["web_glb_texture_size"])
    if "web_glb_target_faces" in overrides:
        ms["web_glb_target_faces"] = int(overrides["web_glb_target_faces"])
    if "web_glb_bake_ao" in overrides:
        ms["web_glb_bake_ao"] = bool(overrides["web_glb_bake_ao"])
    if "export_blend_polish" in overrides:
        cfg.setdefault("multiface", {})["export_blender_polish_workspace"] = bool(overrides["export_blend_polish"])
    if "remove_hanger" in overrides:
        cfg.setdefault("multiface", {})["remove_top_hanger"] = _as_bool(overrides["remove_hanger"], False)
    if "export_agisoft" in overrides:
        cfg.setdefault("agisoft_project", {})["export"] = _as_bool(overrides["export_agisoft"], True)
    if "agisoft_dense" in overrides:
        cfg.setdefault("agisoft_project", {})["build_dense"] = _as_bool(overrides["agisoft_dense"], False)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / "ui_run_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def _is_safe_workspace_path(p: Path) -> bool:
    try:
        rp = p.resolve()
        rp.relative_to(HARNESS_ROOT.resolve())
        return True
    except Exception:
        return False


class ControlPanelHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return  # Keep terminal clean

    def _send_json(self, payload: Any, code: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0:
            return {}
        data = self.rfile.read(n).decode("utf-8", errors="replace")
        return json.loads(data) if data.strip() else {}

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in {"/", "/index.html"}:
            index_file = UI_DIR / "index.html"
            if not index_file.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "ui/index.html missing")
                return
            body = index_file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/system":
            self._send_json(_detect_system_tools())
            return

        if path == "/api/presets":
            on = bool((load_config(HARNESS_ROOT / "config.yaml").get("recognize") or {}).get("enabled"))
            self._send_json({"presets": public_presets(), "recognize": on})
            return

        if path == "/api/outputs":
            self._send_json({"outputs": _collect_outputs_summary()})
            return

        if path == "/api/backup/scan":
            preset = qs.get("preset", ["post_edit"])[0]
            self._send_json(discover_backup_projects(HARNESS_ROOT, preset=preset))
            return

        if path == "/api/backup/status":
            self._send_json(BACKUP_JOBS.snapshot())
            return

        if path == "/api/qa/config":
            self._send_json(load_qa_config(HARNESS_ROOT).to_public_dict())
            return

        if path == "/api/qa/reports":
            self._send_json({"reviews": load_all_qa_reviews(HARNESS_ROOT)})
            return

        if path == "/api/batch/pending":
            left = None if JOBS.is_running() else night_queue.pending(HARNESS_ROOT)
            self._send_json({"pending": left})
            return
        if path == "/api/supervisor/pending":
            self._send_json({"pending": APPROVALS.pending()})
            return

        if path in {"/api/versions", "/api/metrics"}:
            od = Path(qs.get("out_dir", [""])[0])
            if not qs.get("out_dir", [""])[0] or not od.is_dir() or not _is_safe_workspace_path(od):
                self._send_json({"error": "out_dir không hợp lệ"}, code=400)
                return
            if path == "/api/versions":
                self._send_json({"versions": versioning.list_versions(od)})
            else:
                self._send_json(get_metrics(od, include_texture_stats=qs.get("texture", ["1"])[0] != "0"))
            return

        if path == "/api/thin/info":
            op = Path(qs.get("obj_path", [""])[0])
            if not op.is_file() or not _is_safe_workspace_path(op) or op.suffix.lower() != ".obj":
                self._send_json({"is_sheet": False})
                return
            try:
                from core.thin_sheet_fix import sheet_info

                self._send_json(sheet_info(op))
            except Exception as exc:  # malformed OBJ etc.
                self._send_json({"is_sheet": False, "error": str(exc)})
            return

        if path == "/api/job/status":
            since = int(qs.get("since", ["0"])[0])
            self._send_json(JOBS.snapshot(since=since))
            return

        if path == "/api/browse":
            kind = qs.get("kind", ["dir"])[0]
            initial = qs.get("initial", [""])[0]
            chosen = _browse_native_dialog(kind=kind, initial=initial)
            self._send_json({"path": chosen})
            return

        if path == "/api/file":
            req_p = qs.get("path", [""])[0]
            fp = Path(req_p)
            if not req_p or not fp.is_file() or not _is_safe_workspace_path(fp):
                self.send_error(HTTPStatus.FORBIDDEN, "File not accessible")
                return
            ctype, _ = mimetypes.guess_type(str(fp))
            data = fp.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON: {exc}"}, code=400)
            return

        if path == "/api/scan":
            folder = body.get("folder", "").strip()
            if not folder:
                self._send_json({"error": "Folder path is required."}, code=400)
                return
            use_stl = _as_bool(body.get("use_stl", True), True)
            scans = scan_batch_root(Path(folder), outputs_root=HARNESS_ROOT, ignore_stl=not use_stl)
            self._send_json({"items": [s.to_dict() for s in scans], "use_stl": use_stl})
            return

        if path == "/api/recognize":
            from core.artifact_recognizer import recognize

            folder = str(body.get("folder", "")).strip()
            if not folder or not Path(folder).is_dir():
                self._send_json({"error": "Folder path is required."}, code=400)
                return
            use_stl = _as_bool(body.get("use_stl", True), True)
            scan = scan_artifact_folder(Path(folder), outputs_root=HARNESS_ROOT, ignore_stl=not use_stl)
            self._send_json(recognize([Path(p.photos_dir) for p in scan.poses], bool(scan.stl_path),
                                      load_config(HARNESS_ROOT / "config.yaml")))
            return

        if path == "/api/recognize/batch":
            from core.artifact_recognizer import recognize_many

            objects = [([Path(str(d)) for d in o.get("photo_dirs") or []], _as_bool(o.get("has_stl"), False))
                       for o in body.get("objects") or [] if isinstance(o, dict)]
            self._send_json({"items": recognize_many(objects, load_config(HARNESS_ROOT / "config.yaml"))})
            return

        if path == "/api/open-path":
            target = body.get("path", "").strip()
            p = Path(target)
            if not target or not p.exists() or not _is_safe_workspace_path(p):
                self._send_json({"error": "Invalid path."}, code=400)
                return
            try:
                if sys.platform == "win32":
                    os.startfile(str(p))  # type: ignore[attr-defined]
                self._send_json({"ok": True})
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=500)
            return

        if path == "/api/supervisor/decide":
            ok = APPROVALS.decide(str(body.get("id", "")), bool(body.get("approve", False)))
            self._send_json({"ok": ok} if ok else {"error": "Không có yêu cầu duyệt này (đã hết hạn hoặc đã trả lời)."}, code=200 if ok else 404)
            return

        if path == "/api/supervisor/run":
            kind = str(body.get("kind", "review")).strip()
            note = str(body.get("note", "")).strip()[:1000]
            task_kw: dict[str, Any] = {"note": note}
            if kind == "review":
                od_raw = str(body.get("out_dir", "")).strip()
                od = Path(od_raw)
                if not od.is_absolute():
                    od = HARNESS_ROOT / od
                if not od_raw or not od.name.startswith("output") or not od.is_dir() or not _is_safe_workspace_path(od):
                    self._send_json({"error": "out_dir không hợp lệ"}, code=400)
                    return
                task_kw["out_dir"] = od.name
            elif kind == "build":
                inp_raw = str(body.get("input_dir", "")).strip()
                inp = Path(inp_raw)
                if not inp_raw or not inp.is_dir():
                    self._send_json({"error": "input_dir không hợp lệ"}, code=400)
                    return
                task_kw.update(input_dir=str(inp), mode=body.get("mode") or None, target_size_mm=body.get("target_size_mm"))
            elif kind != "triage":
                self._send_json({"error": "kind phải là review | build | triage"}, code=400)
                return
            if not _start_supervisor_job(kind, task_kw):
                self._send_json({"error": "Another job is already running."}, code=409)
                return
            self._send_json({"started": True, "kind": kind})
            return

        if path == "/api/supervisor/final-approve":
            od_raw = str(body.get("out_dir", "")).strip()
            od = Path(od_raw)
            if not od_raw or not od.is_dir() or not _is_safe_workspace_path(od):
                self._send_json({"error": "out_dir không hợp lệ"}, code=400)
                return
            if JOBS.status == "running":
                self._send_json({"error": "Đang có job chạy; chờ job xong rồi mới duyệt bản cuối."}, code=409)
                return
            try:
                self._send_json(
                    _final_approve(od, str(body.get("decision", "")).strip(), str(body.get("note", "")).strip()[:1000])
                )
            except (ValueError, versioning.VersioningError) as exc:
                self._send_json({"error": str(exc)}, code=409)
            return

        if path == "/api/versions/rollback":
            od_raw = str(body.get("out_dir", "")).strip()
            od = Path(od_raw)
            version = str(body.get("version", "")).strip()
            if not version or not od_raw or not od.is_dir() or not _is_safe_workspace_path(od):
                self._send_json({"error": "out_dir / version không hợp lệ"}, code=400)
                return
            if JOBS.status == "running":
                self._send_json({"error": "Đang có job chạy; dừng job trước khi quay lại phiên bản."}, code=409)
                return
            try:
                self._send_json(versioning.rollback(od, version))
            except versioning.VersioningError as exc:
                self._send_json({"error": str(exc)}, code=400)
            return

        if path == "/api/job/stop":
            stopped = JOBS.stop()
            self._send_json({"stopped": stopped})
            return

        if path == "/api/run/single":
            folder = body.get("folder", "").strip()
            if not folder:
                self._send_json({"error": "Input folder is required."}, code=400)
                return
            use_stl = _as_bool(body.get("use_stl", True), True)
            req_mode = str(body.get("mode") or "").strip()
            preset_id = str(body.get("preset") or "").strip()
            if preset_id and not req_mode:
                try:
                    req_mode = _mode_from_preset(Path(folder), preset_id, use_stl)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, code=400)
                    return
            if not use_stl and req_mode and req_mode not in PHOTO_ONLY_MODES:
                self._send_json(
                    {"error": "Đã bỏ dùng STL: chỉ chạy được chế độ Chỉ ảnh (cứng / mềm / vải mỏng)."}, code=400
                )
                return
            scan = scan_artifact_folder(
                Path(folder),
                outputs_root=HARNESS_ROOT,
                ignore_stl=(not use_stl) or req_mode in PHOTO_ONLY_MODES,
            )
            mode = req_mode or scan.recommended_mode
            if mode in PHOTO_ONLY_MODES and len(scan.poses) >= _min_poses(mode):
                scan.valid = True
            if not scan.valid:
                self._send_json({"error": "; ".join(scan.issues)}, code=400)
                return
            try:
                target_size_mm = _parse_target_size(mode, body.get("target_size_mm"))
            except ValueError as exc:
                self._send_json({"error": str(exc)}, code=400)
                return

            engine_choice = str(body.get("engine", "")).strip().lower() or None
            base_cfg = load_config(HARNESS_ROOT / "config.yaml")
            default_out_name = resolve_engine_output_dirname(
                scan.artifact_id, engine=engine_choice, config=base_cfg
            )
            out_name = body.get("out_dir", "").strip()
            # Prevent accidental cross-engine overwrite when generic `output_<id>` is left in the box
            if not out_name or out_name.lower() == f"output_{scan.artifact_id}".lower():
                out_name = default_out_name
            out_dir = Path(out_name)
            if not out_dir.is_absolute():
                out_dir = HARNESS_ROOT / out_dir
            resume = bool(body.get("resume", False))
            out_dir = resolve_unique_output_dir(out_dir, resume=resume)
            render_qa = bool(body.get("render_qa", True))
            auto_qa = bool(body.get("auto_qa", False))
            auto_close_holes = bool(body.get("close_holes", False))
            auto_delight = bool(body.get("delight_shadow", False))
            auto_despill = bool(body.get("despill_chroma", False))
            auto_brighten = bool(body.get("brighten_texture", False))
            export_blend_polish = bool(body.get("export_blend_polish", True))

            def _worker(jm: JobManager) -> bool:
                jm.queue_index = 1
                jm.append_log(
                    f"[UI] Thư mục đầu ra: '{out_dir.name}'"
                    + (" (Resume: chạy tiếp bản này)" if resume else " (lần chạy mới)")
                )
                eng_lbl = "RealityScan" if engine_choice == "realityscan" else ("Metashape" if engine_choice == "metashape" else "Photogrammetry")
                jm.init_steps(
                    [
                        ("prep", "1. Chuẩn bị STL & Mask"),
                        ("align", f"2. Align Ảnh ({eng_lbl})"),
                        ("register", "3. Khớp 3D & IoU"),
                        ("texture", "4. Texture 8K & GLB"),
                        ("verify", "5. Xác minh & OBJ 360°"),
                        ("post", "6. Render QA / Hậu kỳ"),
                    ]
                )
                jm.set_step("prep", "running", f"Khởi tạo {scan.artifact_id} ({mode})")
                cfg_path = _write_override_config(out_dir, body)
                cmd = build_cli_command(
                    scan=scan,
                    python_exe=Path(sys.executable),
                    harness_root=HARNESS_ROOT,
                    out_dir=out_dir,
                    mode_override=mode,
                    config_path=cfg_path,
                    resume=resume,
                    target_size_mm=target_size_mm,
                    delight_shadow=auto_delight if mode in PHOTO_ONLY_MODES else False,
                    engine=engine_choice,
                )
                rc = jm._run_subprocess(cmd, HARNESS_ROOT)
                if rc != 0:
                    return False

                objs = sorted(out_dir.glob("*_textured.obj")) or sorted(out_dir.glob("*.obj"))
                if objs:
                    obj_p = objs[0]
                    jm.set_step("post", "running", "Hậu kỳ & xuất ảnh QA")
                    tex_modified = False
                    if (auto_delight and mode not in PHOTO_ONLY_MODES) or auto_despill or auto_brighten:
                        _snapshot_before(out_dir, "pipeline_output", jm)
                    if auto_delight and mode not in PHOTO_ONLY_MODES:
                        jm.append_log("[UI] Running Stage 6: 3D-Raycast Shadow Delighting...")
                        rc_dl = jm._run_subprocess(
                            [
                                sys.executable,
                                "-c",
                                (
                                    f"from pathlib import Path; from core.texture_delight import delight_textured_obj_shadows; "
                                    f"print(delight_textured_obj_shadows(Path({str(obj_p)!r}), in_place=True))"
                                ),
                            ],
                            HARNESS_ROOT,
                        )
                        if rc_dl == 0:
                            tex_modified = True
                    if auto_despill:
                        jm.append_log("[UI] Running Stage 6: Chroma-Key Fringe Despill...")
                        rc_ds = jm._run_subprocess(
                            [
                                sys.executable,
                                "-c",
                                (
                                    f"from pathlib import Path; from core.texture_despill import despill_chroma_fringe_obj; "
                                    f"print(despill_chroma_fringe_obj(Path({str(obj_p)!r}), bg_mode='auto', in_place=True))"
                                ),
                            ],
                            HARNESS_ROOT,
                        )
                        if rc_ds == 0:
                            tex_modified = True
                    if auto_brighten:
                        jm.append_log("[UI] Running Stage 6: Texture exposure lift (auto EV)...")
                        rc_br = jm._run_subprocess(
                            [
                                sys.executable,
                                "-c",
                                (
                                    f"from pathlib import Path; from core.texture_brighten import brighten_obj_textures; "
                                    f"print(brighten_obj_textures(Path({str(obj_p)!r}), ev='auto'))"
                                ),
                            ],
                            HARNESS_ROOT,
                        )
                        if rc_br == 0:
                            tex_modified = True
                    if tex_modified:
                        _refresh_web_glb_and_view_obj(obj_p, jm)
                    if auto_close_holes:
                        if mode in ("soft-deformable", "thin-2sided"):
                            jm.append_log(f"[UI WARN] Bỏ qua bịt lỗ tự động trên hiện vật vải/mỏng ({mode}) để tránh tạo màng phẳng.")
                        else:
                            jm.append_log("[UI] Running Stage 6: Blender 5.x Watertight Hole Closing...")
                            _run_blender_close_holes(obj_p, jm)
                    if render_qa:
                        jm.append_log("[UI] Rendering 6-view QA gallery...")
                        _render_qa_6view_helper(obj_p, out_dir / f"qa_6view_{scan.artifact_id}.png", jm)
                    if export_blend_polish and mode not in {"photo-only-soft", "photo-only-rigid"}:
                        existing_blends = list(out_dir.glob("*_polish.blend"))
                        if not existing_blends or tex_modified:
                            jm.append_log("[UI] Building Blender Polish Workspace (.blend) with Pose 1/2 Clone slots...")
                            b_cmd = [sys.executable, "-m", "core.blender_polish", "build", str(out_dir)]
                            if tex_modified:
                                b_cmd.append("--overwrite")
                            jm._run_subprocess(b_cmd, HARNESS_ROOT)
                    if tex_modified and _as_bool(body.get("export_agisoft", True), True):
                        # Texture changed after the pipeline exported <ID>.psx: export again so the
                        # Agisoft project holds the delivered texture (old project kept in _agisoft_backup/).
                        jm.append_log("[UI] Cập nhật project Agisoft với texture sau hậu kỳ...")
                        a_cmd = [sys.executable, "-m", "core.agisoft_export", str(out_dir)]
                        if _as_bool(body.get("agisoft_dense", False), False):
                            a_cmd.append("--dense")
                        jm._run_subprocess(a_cmd, HARNESS_ROOT)
                    if auto_qa:
                        _run_auto_qa_for_dir(out_dir, load_qa_config(HARNESS_ROOT), jm)
                return True

            ok = JOBS.start_job("single", f"{scan.artifact_id} ({mode})", _worker, queue_total=1)
            if not ok:
                self._send_json({"error": "Another job is already running."}, code=409)
                return
            self._send_json({"started": True, "out_dir": str(out_dir)})
            return

        if path == "/api/batch/forget":
            night_queue.clear(HARNESS_ROOT)
            self._send_json({"ok": True})
            return

        if path == "/api/run/batch":
            req_items = body.get("items", [])
            if not req_items:
                self._send_json({"error": "No items selected for batch queue."}, code=400)
                return
            resume = bool(body.get("resume", True))
            render_qa = bool(body.get("render_qa", True))
            auto_qa = bool(body.get("auto_qa", False))
            batch_blend_polish = bool(body.get("export_blend_polish", True))
            batch_remove_hanger = _as_bool(body.get("remove_hanger", False), False)
            batch_engine = str(body.get("engine", "")).strip().lower() or None
            sizes: list[float | None] = []
            for it in req_items:  # validate every photo-only size before anything runs
                try:
                    sizes.append(_parse_target_size(str(it.get("mode") or ""), it.get("target_size_mm")))
                except ValueError as exc:
                    self._send_json({"error": f"{it.get('artifact_id', '?')}: {exc}"}, code=400)
                    return

            queue_body = {**body, "items": req_items}

            def _run_item(jm: JobManager, i: int, it: dict[str, Any], guard: dict[str, Any]) -> dict[str, Any] | None:
                jm.init_steps(
                    [
                        ("prep", "1. Chuẩn bị"),
                        ("align", "2. Align Ảnh"),
                        ("register", "3. Khớp 3D"),
                        ("texture", "4. Texture 8K & GLB"),
                        ("verify", "5. Xác minh"),
                        ("post", "6. QA / Auto-QA"),
                    ]
                )
                jm.update_queue_item(i + 1, "running", "Đang chuẩn bị")
                jm.set_step("prep", "running", str(it.get("artifact_id", "")))
                it_mode = str(it.get("mode") or "")
                it_use_stl = _as_bool(it.get("use_stl", True), True)
                if not it_mode and it.get("preset"):
                    try:
                        it_mode = _mode_from_preset(Path(str(it.get("root_dir") or "")), str(it["preset"]), it_use_stl)
                    except ValueError as exc:
                        jm.append_log(f"[BATCH] Bỏ qua {it.get('artifact_id')}: {exc}")
                        jm.update_queue_item(i + 1, "skipped", "Loại chưa hỗ trợ")
                        return None
                scan = scan_artifact_folder(
                    Path(it["root_dir"]),
                    outputs_root=HARNESS_ROOT,
                    ignore_stl=(not it_use_stl) or it_mode in PHOTO_ONLY_MODES,
                )
                if not it_use_stl and it_mode and it_mode not in PHOTO_ONLY_MODES:
                    jm.append_log(f"[BATCH] Bỏ qua {scan.artifact_id}: đã bỏ dùng STL nhưng chọn chế độ cần STL")
                    jm.update_queue_item(i + 1, "skipped", "Chế độ cần STL")
                    return None
                if (it_mode or scan.recommended_mode) in PHOTO_ONLY_MODES and len(scan.poses) >= _min_poses(it_mode or scan.recommended_mode):
                    scan.valid = True
                if not scan.valid:
                    jm.append_log(f"[BATCH] Skipping invalid artifact: {it.get('artifact_id')}")
                    jm.update_queue_item(i + 1, "skipped", "Không hợp lệ")
                    return None
                mode = it.get("mode") or scan.recommended_mode
                if mode in PHOTO_ONLY_MODES and sizes[i] is None:  # mode came from the scan, not the request
                    jm.append_log(f"[BATCH] Bỏ qua {scan.artifact_id}: photo-only cần kích thước thật (mm)")
                    jm.update_queue_item(i + 1, "skipped", "Thiếu kích thước")
                    return None
                base_cfg = load_config(HARNESS_ROOT / "config.yaml")
                base_out_dir = HARNESS_ROOT / resolve_engine_output_dirname(
                    scan.artifact_id, engine=batch_engine, config=base_cfg
                )
                half_done = Path(str(it.get("resume_dir") or "-"))
                go_on = half_done.is_dir() and half_done.name.startswith("output_") and half_done.resolve().parent == HARNESS_ROOT
                out_dir = half_done if go_on else resolve_unique_output_dir(base_out_dir, resume=resume)
                night_queue.began(HARNESS_ROOT, i, out_dir)
                cfg_path = _write_override_config(
                    out_dir,
                    {
                        "engine": batch_engine,
                        "preset": it.get("preset"),
                        "mask_erode_px": it.get("erode_px", scan.recommended_erode_px),
                        "texture_size": it.get("texture_size", 8192),
                        "web_glb_texture_size": it.get("web_glb_texture_size", scan.recommended_web_tex),
                        "web_glb_target_faces": it.get("web_glb_target_faces", 250000),
                        "export_blend_polish": batch_blend_polish,
                        "remove_hanger": _as_bool(it.get("remove_hanger", batch_remove_hanger), False),
                        "export_agisoft": _as_bool(body.get("export_agisoft", True), True),
                        "agisoft_dense": _as_bool(body.get("agisoft_dense", False), False),
                    },
                )
                cmd = build_cli_command(
                    scan=scan,
                    python_exe=Path(sys.executable),
                    harness_root=HARNESS_ROOT,
                    out_dir=out_dir,
                    mode_override=mode,
                    config_path=cfg_path,
                    resume=resume or go_on,
                    target_size_mm=sizes[i],
                    engine=batch_engine,
                )
                jm.append_log(f"\n========== [BATCH {i + 1}/{len(req_items)}] {scan.artifact_id} ({mode}) ==========")
                t0 = time.perf_counter()
                rc = jm._run_subprocess(cmd, HARNESS_ROOT, timeout_sec=float(guard["item_timeout_hours"]) * 3600)
                elapsed = round(time.perf_counter() - t0, 2)
                if rc == 0 and scan.recommended_despill:
                    objs_d = sorted(out_dir.glob("*_textured.obj")) or sorted(out_dir.glob("*.obj"))
                    if objs_d:
                        _snapshot_before(out_dir, "pipeline_output", jm)
                        jm.append_log(f"[BATCH] Auto chroma-despill for {scan.artifact_id} ({scan.background_type})...")
                        rc_ds = jm._run_subprocess(
                            [
                                sys.executable,
                                "-c",
                                (
                                    f"from pathlib import Path; from core.texture_despill import despill_chroma_fringe_obj; "
                                    f"print(despill_chroma_fringe_obj(Path({str(objs_d[0])!r}), bg_mode='auto', in_place=True))"
                                ),
                            ],
                            HARNESS_ROOT,
                        )
                        if rc_ds == 0:
                            _refresh_web_glb_and_view_obj(objs_d[0], jm)
                if rc == 0 and render_qa:
                    objs = sorted(out_dir.glob("*_textured.obj")) or sorted(out_dir.glob("*.obj"))
                    if objs:
                        _render_qa_6view_helper(objs[0], out_dir / f"qa_6view_{scan.artifact_id}.png", jm)
                if rc == 0 and batch_blend_polish and mode not in {"photo-only-soft", "photo-only-rigid"}:
                    if not list(out_dir.glob("*_polish.blend")):
                        jm.append_log(f"[BATCH] Building Blender Polish Workspace (.blend) for {scan.artifact_id}...")
                        jm._run_subprocess(
                            [sys.executable, "-m", "core.blender_polish", "build", str(out_dir)],
                            HARNESS_ROOT,
                        )
                if rc == 0 and auto_qa:
                    jm.set_step("post", "running", "Auto-QA Agent")
                    _run_auto_qa_for_dir(out_dir, load_qa_config(HARNESS_ROOT), jm)
                status, why = _gate_item(jm, out_dir, rc, base_cfg)
                q_status, q_text = {"SUCCESS": ("done", "Hoàn tất"), "NEEDS_REVIEW": ("review", "Cần xem lại")}.get(status, ("failed", f"Lỗi ({rc})"))
                jm.update_queue_item(i + 1, q_status, q_text, elapsed)
                glbs = sorted(out_dir.glob("*.glb"))
                rec = {
                    "artifact_id": scan.artifact_id,
                    "mode": mode,
                    "status": status,
                    "faces": scan.stl_faces,
                    "photos": scan.total_photos,
                    "poses": len(scan.poses),
                    "erode_px": it.get("erode_px", scan.recommended_erode_px),
                    "elapsed_sec": elapsed,
                    "out_dir": str(out_dir),
                    "glb_path": str(glbs[0]) if glbs else "",
                    "error": why,
                }
                return rec

            def _batch_worker(jm: JobManager) -> bool:
                records: list[dict[str, Any]] = []
                guard = night_queue.settings(load_config(HARNESS_ROOT / "config.yaml"))
                night_queue.start(HARNESS_ROOT, queue_body)
                jm.init_queue_items([str(it.get("artifact_id", f"Item {k+1}")) for k, it in enumerate(req_items)])
                out_of_space = False
                with night_queue.keep_awake():
                    for i, it in enumerate(req_items):
                        if jm._stop_requested:
                            break
                        free = night_queue.free_gb(HARNESS_ROOT)
                        if free < float(guard["min_free_gb"]):
                            out_of_space = True
                            jm.append_log(f"[BATCH] ⛔ Ổ đĩa còn {free:.0f} GB (dưới {guard['min_free_gb']} GB): dừng hàng đợi, còn {len(req_items) - i} món chưa chạy.")
                            for k in range(i, len(req_items)):
                                jm.update_queue_item(k + 1, "skipped", "Ổ đĩa sắp đầy")
                            break
                        jm.queue_index = i + 1
                        try:
                            rec = _run_item(jm, i, it, guard)
                        except Exception as exc:  # một món hỏng không được làm dừng cả đêm
                            jm.append_log(f"[BATCH] ✕ {it.get('artifact_id')}: {exc}")
                            jm.update_queue_item(i + 1, "failed", "Lỗi")
                            rec = {"artifact_id": it.get("artifact_id"), "mode": it.get("mode"), "status": "FAILED", "error": str(exc)}
                        if jm._stop_requested:
                            break
                        night_queue.mark(HARNESS_ROOT, i)
                        if rec is not None:
                            records.append(rec)
                            jm.last_records = list(records)
                export_batch_summary(records, HARNESS_ROOT)
                jm.append_log(f"[BATCH] Saved batch_summary.csv & batch_summary.json in {HARNESS_ROOT}")
                for name, label in (("SUCCESS", "Đạt"), ("NEEDS_REVIEW", "Cần xem lại"), ("FAILED", "Lỗi")):
                    got = [r for r in records if r["status"] == name]
                    if got:
                        jm.append_log(f"[BATCH] {label}: {len(got)}")
                        for r in got if name != "SUCCESS" else []:
                            jm.append_log(f"[BATCH]   {r['artifact_id']}: {r['error']}")
                return not out_of_space and not any(r["status"] == "FAILED" for r in records)

            ok = JOBS.start_job("batch", f"Industrial Batch ({len(req_items)} artifacts)", _batch_worker, queue_total=len(req_items))
            if not ok:
                self._send_json({"error": "Another job is already running."}, code=409)
                return
            self._send_json({"started": True, "count": len(req_items)})
            return

        if path == "/api/run/fix":
            obj_str = body.get("obj_path", "").strip()
            action = body.get("action", "prompt").strip()
            prompt = body.get("prompt", "").strip()
            radius_mm = float(body.get("radius_mm", 8.0))
            if action != "reexport_batch_polish" and (not obj_str or not Path(obj_str).is_file()):
                self._send_json({"error": "Valid .obj file is required."}, code=400)
                return
            obj_p = Path(obj_str).resolve() if obj_str else HARNESS_ROOT

            def _fix_worker(jm: JobManager) -> bool:
                jm.queue_index = 1
                jm.init_steps(
                    [
                        ("load", "1. Chuẩn bị OBJ"),
                        ("process", f"2. Xử lý ({action})"),
                        ("qa", "3. Render lại ảnh QA 6 góc"),
                    ]
                )
                jm.set_step("load", "running", obj_p.name)
                jm.set_step("process", "running", action)
                if action == "delight_shadow":
                    _snapshot_before(obj_p.parent, "before_manual_delight", jm)
                    rc = jm._run_subprocess(
                        [
                            sys.executable,
                            "-c",
                            (
                                f"from pathlib import Path; from core.texture_delight import delight_textured_obj_shadows; "
                                f"res=delight_textured_obj_shadows(Path({str(obj_p)!r}), in_place=True); print(res)"
                            ),
                        ],
                        HARNESS_ROOT,
                    )
                    if rc == 0:
                        _refresh_web_glb_and_view_obj(obj_p, jm)
                        _render_qa_6view_helper(obj_p, obj_p.parent / f"qa_6view_{obj_p.stem}_delighted.png", jm)
                    return rc == 0

                if action == "despill_chroma":
                    bg_mode = str(body.get("bg_mode", "auto")).strip().lower() or "auto"
                    _snapshot_before(obj_p.parent, "before_manual_despill", jm)
                    rc = jm._run_subprocess(
                        [
                            sys.executable,
                            "-c",
                            (
                                f"from pathlib import Path; from core.texture_despill import despill_chroma_fringe_obj; "
                                f"res=despill_chroma_fringe_obj(Path({str(obj_p)!r}), bg_mode={bg_mode!r}, in_place=True); print(res)"
                            ),
                        ],
                        HARNESS_ROOT,
                    )
                    if rc == 0:
                        _refresh_web_glb_and_view_obj(obj_p, jm)
                        _render_qa_6view_helper(obj_p, obj_p.parent / f"qa_6view_{obj_p.stem}_despilled.png", jm)
                    return rc == 0

                if action == "brighten_texture":
                    ev_raw = str(body.get("ev", "auto")).strip().lower() or "auto"
                    if ev_raw != "auto":
                        try:
                            ev_raw = str(max(0.0, min(2.0, float(ev_raw))))
                        except ValueError:
                            ev_raw = "auto"
                    _snapshot_before(obj_p.parent, "before_manual_brighten", jm)
                    rc = jm._run_subprocess(
                        [
                            sys.executable,
                            "-c",
                            (
                                f"from pathlib import Path; from core.texture_brighten import brighten_obj_textures; "
                                f"res=brighten_obj_textures(Path({str(obj_p)!r}), ev={ev_raw!r}); print(res)"
                            ),
                        ],
                        HARNESS_ROOT,
                    )
                    if rc == 0:
                        _refresh_web_glb_and_view_obj(obj_p, jm)
                        _render_qa_6view_helper(obj_p, obj_p.parent / f"qa_6view_{obj_p.stem}_brightened.png", jm)
                    return rc == 0

                if action == "close_holes":
                    rc = _run_blender_close_holes(obj_p, jm)
                    if rc == 0:
                        _render_qa_6view_helper(obj_p, obj_p.parent / f"qa_6view_{obj_p.stem}_closed.png", jm)
                    return rc == 0

                if action == "build_polish_blend":
                    out_dir = obj_p.parent
                    rc = jm._run_subprocess(
                        [sys.executable, "-m", "core.blender_polish", "build", str(out_dir)],
                        HARNESS_ROOT,
                    )
                    if rc == 0:
                        blends = sorted(out_dir.glob("*_polish.blend"))
                        if blends:
                            from core.system_info import find_blender_info
                            b_exe, _ = find_blender_info(load_config(HARNESS_ROOT / "config.yaml"))
                            if b_exe is not None and b_exe.is_file():
                                jm.append_log(f"[UI] Launching Blender GUI: {blends[0].name}")
                                subprocess.Popen([str(b_exe), str(blends[0])], cwd=str(out_dir))
                    return rc == 0

                if action == "reexport_after_polish":
                    out_dir = obj_p.parent
                    rc = jm._run_subprocess(
                        [sys.executable, "-m", "core.blender_polish", "reexport", str(out_dir)],
                        HARNESS_ROOT,
                    )
                    return rc == 0

                if action == "thin_thickness":
                    # 2-sided thin sheet (photo-only-thin): body thickness + edge profile, then GLB / view OBJ / QA
                    try:
                        t_mm = min(max(float(body.get("thickness_mm", 0) or 0), 0.1), 20.0)
                        e_round = min(max(float(body.get("edge_round_mm", 0) or 0), 0.0), 20.0)
                        e_ratio = min(max(float(body.get("edge_ratio", 1.0) or 1.0), 0.05), 3.0)
                    except (TypeError, ValueError):
                        jm.append_log("[UI] Độ dày / mép không hợp lệ")
                        return False
                    _snapshot_before(obj_p.parent, "before_thin_thickness", jm)
                    cmd = [sys.executable, "-m", "core.thin_sheet_fix", str(obj_p.parent),
                           "--thickness", f"{t_mm:g}", "--edge-round", f"{e_round:g}",
                           "--edge-ratio", f"{e_ratio:g}", "--rim", "auto"]
                    jm.append_log(f"[UI] Độ dày thân {t_mm:g} mm | mép {e_ratio:g}x trong {e_round:g} mm")
                    rc = jm._run_subprocess(cmd, HARNESS_ROOT)
                    return rc == 0

                if action == "source_pack":
                    # editable source archive (.zip): every physical file once, hardlinks recorded
                    cmd = [sys.executable, "-m", "core.source_pack", str(obj_p.parent)]
                    dest = str(body.get("dest_dir", "") or "").strip().strip('"')
                    if dest:
                        cmd += ["--to", dest]
                    if body.get("slim"):
                        cmd.append("--slim")
                    rc = jm._run_subprocess(cmd, HARNESS_ROOT)
                    return rc == 0

                if action == "reexport_batch_polish":
                    rc = jm._run_subprocess(
                        [sys.executable, "-m", "core.blender_polish", "reexport-batch", str(HARNESS_ROOT)],
                        HARNESS_ROOT,
                    )
                    return rc == 0

                # Natural-language / preset Blender Stage 6 feedback via fix_feedback.py
                out_dir = obj_p.parent / "fixed_blender"
                cmd = [
                    sys.executable,
                    str(HARNESS_ROOT / "fix_feedback.py"),
                    "--obj",
                    str(obj_p),
                    "--out",
                    str(out_dir),
                    "--feedback",
                    prompt or "Làm mềm vết hằn trên bề mặt hiện vật",
                    "--radius-mm",
                    str(radius_mm),
                    "--pick",
                ]
                rc = jm._run_subprocess(cmd, HARNESS_ROOT)
                return rc == 0

            ok = JOBS.start_job("stage6_fix", f"{action} -> {obj_p.name}", _fix_worker, queue_total=1)
            if not ok:
                self._send_json({"error": "Another job is already running."}, code=409)
                return
            self._send_json({"started": True})
            return

        if path == "/api/qa/config":
            cfg = save_qa_config(HARNESS_ROOT, body)
            self._send_json(cfg.to_public_dict())
            return

        if path == "/api/qa/test-connection":
            cfg = _build_ephemeral_qa_config(body)
            try:
                res = test_provider_connection(cfg)
                self._send_json(res)
            except Exception as exc:
                self._send_json({"ok": False, "provider": cfg.provider, "message": str(exc), "models": []})
            return

        if path == "/api/qa/run":
            cfg = save_qa_config(HARNESS_ROOT, body) if body.get("save_config", True) else _build_ephemeral_qa_config(body)
            mode = str(body.get("mode", "single")).strip()
            ref_photos_dir = str(body.get("reference_photos_dir", "")).strip()
            target_dirs: list[Path] = []
            if mode == "all":
                target_dirs = [d for d in sorted(HARNESS_ROOT.glob("output_*")) if d.is_dir()]
            else:
                out_str = str(body.get("output_dir", "")).strip()
                if not out_str:
                    self._send_json({"error": "Chưa chọn thư mục output cần review."}, code=400)
                    return
                p = Path(out_str)
                if not p.is_absolute():
                    p = HARNESS_ROOT / p
                if not p.is_dir() or not _is_safe_workspace_path(p):
                    self._send_json({"error": f"Thư mục output không hợp lệ: {out_str}"}, code=400)
                    return
                target_dirs = [p]

            if not target_dirs:
                self._send_json({"error": "Không tìm thấy thư mục output_* nào để review."}, code=400)
                return

            def _qa_worker(jm: JobManager) -> bool:
                all_ok = True
                jm.init_queue_items([d.name for d in target_dirs])
                qa_steps = [
                    ("tier1", "1. Đọc chỉ số & file"),
                    ("render", "2. Render 3D Lit & Clay"),
                    ("photos", "3. Ghép Ảnh Chụp Gốc"),
                    ("vision", "4. AI chấm 6 tiêu chí"),
                ]
                if cfg.auto_fix and cfg.max_fix_rounds > 0:
                    qa_steps.append(("autofix", "5. Tự sửa & Chấm lại"))
                    qa_steps.append(("save", "6. Lưu báo cáo QA"))
                else:
                    qa_steps.append(("save", "5. Lưu báo cáo QA"))
                for idx, d in enumerate(target_dirs, start=1):
                    if jm._stop_requested:
                        break
                    t_item = time.perf_counter()
                    jm.queue_index = idx
                    jm.init_steps(qa_steps)
                    jm.update_queue_item(idx, "running", "Đang kiểm định")
                    jm.set_step("tier1", "running", d.name)
                    jm.append_log(f"\n========== [AUTO-QA {idx}/{len(target_dirs)}] {d.name} ==========")
                    ok_one = _run_auto_qa_for_dir(d, cfg, jm, reference_photos_dir=ref_photos_dir if mode == "single" else "")
                    jm.update_queue_item(idx, "done" if ok_one else "failed", "Hoàn tất" if ok_one else "Lỗi", time.perf_counter() - t_item)
                    if not ok_one:
                        all_ok = False
                return all_ok

            label = (
                f"Auto-QA ({cfg.provider}) -> {target_dirs[0].name}"
                if len(target_dirs) == 1
                else f"Auto-QA Batch ({cfg.provider}, {len(target_dirs)} hiện vật)"
            )
            ok = JOBS.start_job("auto_qa", label, _qa_worker, queue_total=len(target_dirs))
            if not ok:
                self._send_json({"error": "Another job is already running."}, code=409)
                return
            self._send_json({"started": True, "count": len(target_dirs)})
            return

        if path == "/api/backup/start":
            dest_dir = str(body.get("dest_dir", "")).strip()
            preset = str(body.get("preset", "post_edit")).strip() or "post_edit"
            mode = str(body.get("mode", "zip_store")).strip() or "zip_store"
            selected = body.get("selected_folders")
            if selected is not None and not isinstance(selected, list):
                selected = None
            latest_only = _as_bool(body.get("latest_only", True), True)
            ok, err = BACKUP_JOBS.start(
                dest_dir=dest_dir,
                preset=preset,
                mode=mode,
                selected_folders=[str(x) for x in selected] if selected else None,
                latest_only=latest_only,
            )
            if not ok:
                code = 409 if "đang có tiến trình" in err.lower() else 400
                self._send_json({"error": err}, code=code)
                return
            self._send_json({"started": True, "status": BACKUP_JOBS.snapshot()})
            return

        if path == "/api/backup/stop":
            stopped = BACKUP_JOBS.stop()
            self._send_json({"stopped": stopped})
            return

        if path == "/api/backup/open-dest":
            target = str(body.get("path", "")).strip() or str(BACKUP_JOBS.snapshot().get("dest_dir", "")).strip()
            p = Path(target) if target else Path("")
            if not target or not p.is_dir() or not BACKUP_JOBS.is_allowed_open_dir(p):
                self._send_json({"error": "Thư mục sao lưu chưa tồn tại hoặc không hợp lệ."}, code=400)
                return
            try:
                if sys.platform == "win32":
                    os.startfile(str(p))  # type: ignore[attr-defined]
                self._send_json({"ok": True})
            except Exception as exc:
                self._send_json({"error": str(exc)}, code=500)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")


def _build_ephemeral_qa_config(overrides: dict[str, Any]) -> QAAgentConfig:
    cfg = load_qa_config(HARNESS_ROOT)
    if overrides.get("provider") in ("gemini", "ollama"):
        cfg.provider = str(overrides["provider"])
    if isinstance(overrides.get("gemini_api_key"), str) and overrides["gemini_api_key"].strip():
        cfg.gemini_api_key = overrides["gemini_api_key"].strip()
    if isinstance(overrides.get("gemini_model"), str) and overrides["gemini_model"].strip():
        cfg.gemini_model = overrides["gemini_model"].strip()
    if isinstance(overrides.get("ollama_url"), str) and overrides["ollama_url"].strip():
        cfg.ollama_url = overrides["ollama_url"].strip().rstrip("/")
    if isinstance(overrides.get("ollama_model"), str) and overrides["ollama_model"].strip():
        cfg.ollama_model = overrides["ollama_model"].strip()
    if "auto_fix" in overrides:
        cfg.auto_fix = bool(overrides["auto_fix"])
    if "max_fix_rounds" in overrides:
        cfg.max_fix_rounds = max(0, min(3, int(overrides["max_fix_rounds"])))
    if "pass_score_threshold" in overrides:
        cfg.pass_score_threshold = max(1.0, min(10.0, float(overrides["pass_score_threshold"])))
    if "render_clay_evidence" in overrides:
        cfg.render_clay_evidence = bool(overrides["render_clay_evidence"])
    if "include_reference_photos" in overrides:
        cfg.include_reference_photos = bool(overrides["include_reference_photos"])
    if isinstance(overrides.get("rubric_preset"), str) and overrides["rubric_preset"].strip():
        cfg.rubric_preset = overrides["rubric_preset"].strip()
    if isinstance(overrides.get("rubric_weights"), dict):
        cfg.rubric_weights = overrides["rubric_weights"]
        cfg.rubric_weights = cfg.normalized_weights()
    if isinstance(overrides.get("custom_rules"), str):
        cfg.custom_rules = overrides["custom_rules"].strip()
    return cfg


def _refresh_web_glb_and_view_obj(obj_p: Path, jm: JobManager) -> None:
    """Re-bake Web PBR GLB and refresh 360-deg `*_view.obj` after in-place Master texture edits."""
    glb_p = obj_p.with_suffix(".glb")
    cfg_p = obj_p.parent / "ui_run_config.yaml"
    cfg_arg = str(cfg_p) if cfg_p.is_file() else str(HARNESS_ROOT / "config.yaml")
    jm.append_log(f"[UI] Đồng bộ lại Web PBR GLB & View OBJ từ {obj_p.name}...")
    code = (
        f"from pathlib import Path; "
        f"from core.state import load_config; "
        f"from core.engine_shared import export_web_pbr_glb_universal; "
        f"from core.view_orient import finalize_view_outputs; import json; "
        f"cfg = load_config(Path({cfg_arg!r})); ms = cfg.get('metashape', {{}}); "
        f"export_web_pbr_glb_universal(Path({str(obj_p)!r}), Path({str(glb_p)!r}), cfg, "
        f"target_faces=int(ms.get('web_glb_target_faces', 250000)), "
        f"tex_size=int(ms.get('web_glb_texture_size', 4096)), "
        f"bake_ao=bool(ms.get('web_glb_bake_ao', True))); "
        f"rep = Path({str(obj_p.parent / 'report.json')!r}); "
        f"kind = json.loads(rep.read_text(encoding='utf-8')).get('artifact_type') if rep.is_file() else None; "
        f"print(finalize_view_outputs(Path({str(glb_p)!r}), cfg, kind))"
    )
    jm._run_subprocess([sys.executable, "-c", code], HARNESS_ROOT)


def _rerun_stage4_from_report(
    out_dir: Path,
    jm: JobManager,
    bump_erode_px: int = 0,
    high_sharpness: bool = False,
) -> bool:
    """Autonomously tweak Stage 4 config, invalidate only Stage 4 texture cache, and re-run `--resume`."""
    rep_p = out_dir / "report.json"
    if not rep_p.is_file():
        jm.append_log(f"[Auto-QA] Không tìm thấy report.json trong {out_dir.name} để tự re-texture.")
        return False
    try:
        report = json.loads(rep_p.read_text(encoding="utf-8"))
    except Exception as exc:
        jm.append_log(f"[Auto-QA] Lỗi đọc report.json: {exc}")
        return False

    inp = report.get("inputs", {})
    stl_str = inp.get("stl_path")
    artifact_type = str(report.get("artifact_type", "rigid"))
    engine_name = str(report.get("photogrammetry_engine", "auto")).strip().lower() or "auto"
    if artifact_type in PHOTO_ONLY_MODES or not stl_str or not Path(stl_str).is_file():
        jm.append_log(f"[Auto-QA] Chế độ {artifact_type} không hỗ trợ tự re-texture Stage 4 tự động.")
        return False

    # Load existing run config (or default) and apply targeted quality upgrades
    cfg_src = out_dir / "ui_run_config.yaml"
    cfg = copy.deepcopy(load_config(cfg_src if cfg_src.is_file() else (HARNESS_ROOT / "config.yaml")))
    ms = cfg.setdefault("metashape", {})
    rs = cfg.setdefault("realityscan", {})
    reg = cfg.setdefault("registration", {})
    if engine_name in {"metashape", "realityscan"}:
        cfg.setdefault("photogrammetry", {})["engine"] = engine_name

    if bump_erode_px > 0:
        cur_erode = int(ms.get("mask_erode_px", 8))
        new_erode = min(24, max(cur_erode + bump_erode_px, 12))
        ms["mask_erode_px"] = new_erode
        jm.append_log(f"[Auto-QA] Tự nâng mask_erode_px: {cur_erode}px -> {new_erode}px & xóa cache mask cũ...")
        for m_dir in list((out_dir / "work").glob("masks_eroded")) + list((out_dir / "work").glob("pose_*/masks_eroded")):
            shutil.rmtree(m_dir, ignore_errors=True)

    if high_sharpness:
        rs["texturing_style"] = "PhotoConsistencyBased"
        rs["texturing_method"] = "MultiBand"
        rs["correct_colors"] = True
        rs["unwrap_gutter"] = max(4, int(rs.get("unwrap_gutter", 4)))
        ms["blending_mode"] = "MosaicBlending"
        ms["ghosting_filter"] = True
        reg["min_camera_iou"] = max(float(reg.get("min_camera_iou", 0.76)), 0.80)
        jm.append_log("[Auto-QA] Tự kích hoạt cấu hình siêu nét (PhotoConsistencyBased / MosaicBlending + CorrectColors)...")

    new_cfg_path = out_dir / "ui_run_config.yaml"
    new_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # Clear ONLY Stage 4 texture artifacts & reset stage4/stage5 in pipeline_state.json
    work_dir = out_dir / "work"
    for pat in ("pose_*/tex_pose_*", "pose_*/rs_shared_*", "blended_page_*", "rs_tex_single*"):
        for p in work_dir.glob(pat):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.is_file():
                p.unlink(missing_ok=True)
    state_p = work_dir / "state.json"
    if state_p.is_file():
        try:
            st = json.loads(state_p.read_text(encoding="utf-8"))
            stages = st.get("stages", {})
            for sk in list(stages.keys()):
                if sk.startswith(("stage4", "stage5")):
                    stages.pop(sk, None)
            state_p.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    cmd = [
        sys.executable,
        str(HARNESS_ROOT / "main.py"),
        "--stl", str(stl_str),
        "--out", str(out_dir),
        "--config", str(new_cfg_path),
        "--artifact-type", artifact_type,
        "--resume",
    ]
    if engine_name in {"metashape", "realityscan"}:
        cmd.extend(["--engine", engine_name])

    poses = inp.get("poses", []) or []
    if poses:
        pose_dirs = []
        pose_masks = []
        for p in poses:
            pd = p.get("photos_dir") or p.get("images_dir")
            md = p.get("masks_dir")
            if pd:
                pose_dirs.append(str(pd))
                if md:
                    pose_masks.append(str(md))
        if not pose_dirs:
            jm.append_log("[Auto-QA] Thiếu danh sách poses photos_dir trong report.json.")
            return False
        cmd.append("--poses")
        cmd.extend(pose_dirs)
        if len(pose_masks) == len(pose_dirs):
            cmd.append("--pose-masks")
            cmd.extend(pose_masks)
    else:
        pd = inp.get("photos_dir") or inp.get("images_dir")
        md = inp.get("masks_dir")
        if not pd:
            jm.append_log("[Auto-QA] Thiếu photos_dir trong report.json để chạy lại Stage 4.")
            return False
        cmd.extend(["--photos", str(pd)])
        if md:
            cmd.extend(["--masks", str(md)])

    jm.append_log(f"[Auto-QA] Đang chạy lại Stage 4 (--resume) trên engine `{engine_name}`...")
    rc = jm._run_subprocess(cmd, HARNESS_ROOT)
    return rc == 0


def _execute_fix(
    out_dir: Path, action: str, params: dict[str, Any], jm: JobManager, ctx: dict[str, Any] | None = None
) -> bool:
    """Run one fix action in place (no snapshot / guard: callers go through core.safe_fix.run_guarded_fix)."""
    if ctx is None:
        ctx = collect_artifact_qa_context(out_dir)
    obj_str = ctx.get("master_obj", "")
    glb_str = ctx.get("glb_path", "")

    if action == "run_delight" and obj_str and Path(obj_str).is_file():
        obj_p = Path(obj_str)
        rc = jm._run_subprocess(
            [
                sys.executable,
                "-c",
                (
                    f"from pathlib import Path; from core.texture_delight import delight_textured_obj_shadows; "
                    f"print(delight_textured_obj_shadows(Path({str(obj_p)!r}), in_place=True))"
                ),
            ],
            HARNESS_ROOT,
        )
        if rc == 0:
            _refresh_web_glb_and_view_obj(obj_p, jm)
            _render_qa_6view_helper(obj_p, out_dir / f"qa_6view_{obj_p.stem}_autofix_delight.png", jm)
        return rc == 0

    if action == "run_despill_fringe" and obj_str and Path(obj_str).is_file():
        obj_p = Path(obj_str)
        rc = jm._run_subprocess(
            [
                sys.executable,
                "-c",
                (
                    f"from pathlib import Path; from core.texture_despill import despill_chroma_fringe_obj; "
                    f"print(despill_chroma_fringe_obj(Path({str(obj_p)!r}), "
                    f"bg_mode={params.get('bg_mode', 'auto')!r}, strength={float(params.get('strength', 0.92))!r}, "
                    f"in_place=True))"
                ),
            ],
            HARNESS_ROOT,
        )
        if rc == 0:
            _refresh_web_glb_and_view_obj(obj_p, jm)
            _render_qa_6view_helper(obj_p, out_dir / f"qa_6view_{obj_p.stem}_autofix_despill.png", jm)
        return rc == 0

    if action == "run_erode_and_retexture":
        ok = _rerun_stage4_from_report(
            out_dir, jm, bump_erode_px=int(params.get("bump_erode_px", 8)), high_sharpness=False
        )
        if ok and obj_str and Path(obj_str).is_file():
            _render_qa_6view_helper(Path(obj_str), out_dir / f"qa_6view_{Path(obj_str).stem}_autofix_erode.png", jm)
        return ok

    if action == "run_retexture_high_sharpness":
        ok = _rerun_stage4_from_report(out_dir, jm, bump_erode_px=0, high_sharpness=True)
        if ok and obj_str and Path(obj_str).is_file():
            _render_qa_6view_helper(Path(obj_str), out_dir / f"qa_6view_{Path(obj_str).stem}_autofix_sharp.png", jm)
        return ok

    if action == "run_close_holes" and obj_str and Path(obj_str).is_file():
        # Cloth / thin / soft artifacts are blocked earlier by core.guardrails.check_action.
        obj_p = Path(obj_str)
        rc = _run_blender_close_holes(obj_p, jm)
        wt_obj = obj_p.parent / f"{obj_p.stem}_watertight.obj"
        if rc == 0 and wt_obj.is_file():
            _render_qa_6view_helper(wt_obj, out_dir / f"qa_6view_{obj_p.stem}_autofix_closed.png", jm)
        return rc == 0

    if action == "run_view_obj_export" and glb_str and Path(glb_str).is_file():
        glb_p = Path(glb_str)
        rc = jm._run_subprocess(
            [
                sys.executable,
                "-c",
                (
                    f"from pathlib import Path; from core.obj_view_export import patch_glb_double_sided, export_viewer_obj_from_glb; "
                    f"patch_glb_double_sided(Path({str(glb_p)!r})); print(export_viewer_obj_from_glb(Path({str(glb_p)!r})))"
                ),
            ],
            HARNESS_ROOT,
        )
        return rc == 0

    jm.append_log(f"[Auto-QA] Không đủ file đầu vào để tự chạy `{action}`.")
    return False


class JobExecutor:
    """`core.agent_tools.Executor` backed by the running JobManager (live log, Stop button, taskkill)."""

    def __init__(self, jm: JobManager) -> None:
        self.jm = jm

    def run_fix(self, out_dir: Path, action: str, params: dict[str, Any]) -> bool:
        return _execute_fix(Path(out_dir), action, params, self.jm)

    def run_pipeline(
        self,
        input_dir: Path,
        mode: str,
        engine: str | None,
        resume: bool,
        mask_erode_px: int | None,
        target_size_mm: float | None = None,
    ) -> dict[str, Any]:
        scan = scan_artifact_folder(Path(input_dir), outputs_root=HARNESS_ROOT, ignore_stl=mode in PHOTO_ONLY_MODES)
        if mode in PHOTO_ONLY_MODES and len(scan.poses) >= _min_poses(mode):
            scan.valid = True
        if not scan.valid:
            self.jm.append_log(f"[Supervisor] Input không hợp lệ: {'; '.join(scan.issues)}")
            return {"ok": False, "out_dir": "", "exit_code": None, "issues": scan.issues}
        eng = None if engine in (None, "", "auto") else engine
        base = HARNESS_ROOT / resolve_engine_output_dirname(
            scan.artifact_id, engine=eng, config=load_config(HARNESS_ROOT / "config.yaml")
        )
        out_dir = resolve_unique_output_dir(base, resume=resume)
        overrides: dict[str, Any] = {"engine": engine or "auto"}
        if mask_erode_px is not None:
            overrides["mask_erode_px"] = int(mask_erode_px)
        cfg_path = _write_override_config(out_dir, overrides)
        cmd = build_cli_command(
            scan=scan,
            python_exe=Path(sys.executable),
            harness_root=HARNESS_ROOT,
            out_dir=out_dir,
            mode_override=mode,
            config_path=cfg_path,
            resume=resume,
            target_size_mm=target_size_mm,
            engine=eng,
        )
        self.jm.append_log(f"[Supervisor] Chạy pipeline {scan.artifact_id} ({mode}) -> {out_dir.name}")
        rc = self.jm._run_subprocess(cmd, HARNESS_ROOT)
        return {"ok": rc == 0, "out_dir": str(out_dir), "exit_code": rc}


class ApprovalBroker:
    """Holds the supervisor's pending approval requests until a person answers in the Web Panel."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, dict[str, Any]] = {}
        self._seq = 0

    def make_approver(self, jm: JobManager, timeout_sec: float = 1800.0):
        def _approve(tool: str, args: dict[str, Any], reason: str) -> bool:
            with self._lock:
                self._seq += 1
                rid = f"a{self._seq}"
                ev = threading.Event()
                self._pending[rid] = {
                    "id": rid,
                    "tool": tool,
                    "args": args,
                    "reason": reason,
                    "created_at": time.time(),
                    "event": ev,
                    "decision": None,
                }
            jm.append_log(f"[Supervisor] ⏸ Chờ duyệt #{rid}: {tool} — {reason} (Web Panel: POST /api/supervisor/decide)")
            deadline = time.time() + timeout_sec
            while not ev.wait(1.0):
                if jm._stop_requested or time.time() > deadline:
                    break
            with self._lock:
                item = self._pending.pop(rid, {})
            ok = bool(item.get("decision"))
            jm.append_log(f"[Supervisor] {'✔ Đã duyệt' if ok else '✖ Không duyệt'} #{rid}: {tool}")
            return ok

        return _approve

    def pending(self) -> list[dict[str, Any]]:
        with self._lock:
            return [{k: v for k, v in p.items() if k != "event"} for p in self._pending.values()]

    def decide(self, rid: str, approve: bool) -> bool:
        with self._lock:
            item = self._pending.get(rid)
            if item is None:
                return False
            item["decision"] = bool(approve)
            item["event"].set()
            return True


APPROVALS = ApprovalBroker()


def _start_supervisor_job(kind: str, task_kw: dict[str, Any]) -> bool:
    from core.claude_supervisor import run_supervisor

    def _worker(jm: JobManager) -> bool:
        jm.queue_index = 1
        jm.init_steps([("supervise", "AI giám sát & hậu kỳ")])
        jm.set_step("supervise", "running", kind)
        cfg = load_config(HARNESS_ROOT / "config.yaml")
        timeout = float((cfg.get("supervisor") or {}).get("approval_timeout_sec", 1800))
        res = run_supervisor(
            HARNESS_ROOT,
            JobExecutor(jm),
            APPROVALS.make_approver(jm, timeout_sec=timeout),
            kind,
            log=jm.append_log,
            stop_flag=lambda: jm._stop_requested,
            config=cfg,
            **task_kw,
        )
        jm.last_records = [{"supervisor": res.status, "finished": res.finished, "cost_usd": res.cost_usd, "run_dir": res.run_dir}]
        return res.status == "done"

    title = task_kw.get("out_dir") or task_kw.get("input_dir") or "triage"
    return JOBS.start_job("supervisor", f"AI Supervisor: {Path(str(title)).name}", _worker, queue_total=1)


def _run_auto_qa_for_dir(out_dir: Path, cfg: QAAgentConfig, jm: JobManager, reference_photos_dir: str = "") -> bool:
    def _render_cb(obj_p: Path, out_png: Path) -> bool:
        _render_qa_6view_helper(obj_p, out_png, jm)
        return out_png.is_file()

    def _fix_cb(action: str, ctx: dict[str, Any]) -> bool:
        # Every automated fix: guardrails -> snapshot -> run -> geometry/metric check -> keep or rollback.
        res = run_guarded_fix(
            out_dir,
            action,
            {},
            str(ctx.get("artifact_type", "")).lower(),
            lambda params: _execute_fix(out_dir, action, params, jm, ctx),
            log=jm.append_log,
        )
        return bool(res.get("ok"))

    try:
        review_artifact_folder(
            output_dir=out_dir,
            cfg=cfg,
            log_cb=jm.append_log,
            render_qa_cb=_render_cb,
            auto_fix_cb=_fix_cb,
            harness_root=HARNESS_ROOT,
            reference_photos_dir=reference_photos_dir,
        )
        return True
    except Exception as exc:
        jm.append_log(f"[Auto-QA ERROR] {out_dir.name}: {exc}")
        return False


def _run_blender_close_holes(obj_path: Path, jm: JobManager) -> int:
    tools = _detect_system_tools()
    blender_exe = tools.get("blender_path")
    if not blender_exe:
        jm.append_log("[ERROR] Blender 5.x executable not found.")
        return 1
    script = HARNESS_ROOT / "blender_scripts" / "blender_close_holes.py"
    out_obj = obj_path.parent / f"{obj_path.stem}_watertight.obj"
    return jm._run_subprocess(
        [blender_exe, "--background", "--python", str(script), "--", "--input", str(obj_path), "--out-obj", str(out_obj)],
        HARNESS_ROOT,
    )


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), ControlPanelHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="stl-tex-harness Visual Control Panel Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open web browser")
    args = parser.parse_args(argv)

    url = f"http://{args.host}:{args.port}"
    # If already running on this port (Windows SO_REUSEADDR allows double-bind otherwise), just open browser!
    import socket
    try:
        with socket.create_connection((args.host, args.port), timeout=0.35):
            print(f"stl-tex-harness Control Panel is already running at {url}. Opening browser...", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            return 0
    except OSError:
        pass
    server = create_server(args.host, args.port)
    sys_info = _detect_system_tools()
    hw_summary = sys_info.get("hardware_profile", {}).get("summary", sys_info.get("gpu", ""))
    print(f"stl-tex-harness Control Panel running at {url} (Press Ctrl+C to stop)", flush=True)
    if hw_summary:
        print(f"Detected Hardware: {hw_summary}", flush=True)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Control Panel...", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
