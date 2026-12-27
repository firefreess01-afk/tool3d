"""State machine persistence (state.json), config loader, and UTF-8 logging."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from core import quality_gate


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


HARNESS_ROOT = Path(__file__).resolve().parent.parent
LOCAL_CONFIG_NAME = "config.local.yaml"  # per-machine overrides, gitignored


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(config_path: Path) -> dict[str, Any]:
    """Load a config file. For the harness's own config.yaml, a sibling config.local.yaml
    (this machine's paths/hardware settings, not synced between machines) is merged on top.
    Run snapshots (ui_run_config.yaml etc.) and other files are loaded as they are."""
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    try:
        is_main = config_path.resolve() == (HARNESS_ROOT / "config.yaml").resolve()
    except OSError:
        is_main = False
    local = config_path.with_name(LOCAL_CONFIG_NAME)
    if is_main and local.is_file():
        with local.open("r", encoding="utf-8") as f:
            over = yaml.safe_load(f) or {}
        if isinstance(over, dict):
            data = _deep_merge(data, over)
    return data


def setup_logger(work_dir: Path, name: str = "stl_tex_harness") -> logging.Logger:
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "pipeline.log"

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Reset handlers so re-invocations in the same process do not duplicate logs.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream = sys.stdout
    if hasattr(stream, "reconfigure"):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    console_handler = logging.StreamHandler(stream)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    return logger


class PipelineState:
    """Persistent job state stored in `<work_dir>/state.json` for `--resume` support."""

    def __init__(self, state_path: Path, data: dict[str, Any]) -> None:
        self.state_path = Path(state_path)
        self.data = data

    @classmethod
    def load_or_create(
        cls,
        work_dir: Path,
        stl_path: Path,
        photos_dir: Path,
        out_dir: Path,
        masks_dir: Path | None = None,
        resume: bool = False,
    ) -> "PipelineState":
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        state_path = work_dir / "state.json"

        if resume and state_path.exists():
            with state_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            data["updated_at"] = utc_now_iso()
            data["resumed_count"] = int(data.get("resumed_count", 0)) + 1
            state = cls(state_path, data)
            state.save()
            return state

        data = {
            "created_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
            "status": "initialized",
            "resumed_count": 0,
            "inputs": {
                "stl_path": str(Path(stl_path).resolve()),
                "photos_dir": str(Path(photos_dir).resolve()),
                "masks_dir": str(Path(masks_dir).resolve()) if masks_dir else None,
                "out_dir": str(Path(out_dir).resolve()),
                "work_dir": str(work_dir.resolve()),
            },
            "completed_stages": [],
            "stages": {},
            "errors": [],
        }
        state = cls(state_path, data)
        state.save()
        return state

    def is_stage_done(self, stage_name: str) -> bool:
        return stage_name in self.data.get("completed_stages", [])

    def mark_stage_started(self, stage_name: str) -> None:
        stages = self.data.setdefault("stages", {})
        entry = stages.setdefault(stage_name, {})
        entry["status"] = "running"
        entry["started_at"] = utc_now_iso()
        self.data["status"] = f"running:{stage_name}"
        self.save()

    def mark_stage_done(self, stage_name: str, metrics: dict[str, Any] | None = None) -> None:
        stages = self.data.setdefault("stages", {})
        entry = stages.setdefault(stage_name, {})
        entry["status"] = "completed"
        entry["completed_at"] = utc_now_iso()
        if metrics:
            entry["metrics"] = metrics
        completed = self.data.setdefault("completed_stages", [])
        if stage_name not in completed:
            completed.append(stage_name)
        self.data["status"] = f"completed:{stage_name}"
        self.save()
        quality_gate.after_stage(stage_name, metrics)  # may raise QualityStop (only when the gate is armed)

    def mark_stage_failed(self, stage_name: str, error_msg: str) -> None:
        stages = self.data.setdefault("stages", {})
        entry = stages.setdefault(stage_name, {})
        entry["status"] = "failed"
        entry["failed_at"] = utc_now_iso()
        entry["error"] = error_msg
        self.data.setdefault("errors", []).append(
            {"stage": stage_name, "time": utc_now_iso(), "error": error_msg}
        )
        self.data["status"] = f"failed:{stage_name}"
        self.save()

    def mark_pipeline_done(self, report_path: Path) -> None:
        self.data["status"] = "completed"
        self.data["report_path"] = str(report_path)
        self.save()

    def get_stage_metrics(self, stage_name: str) -> dict[str, Any]:
        return self.data.get("stages", {}).get(stage_name, {}).get("metrics", {})

    def save(self) -> None:
        self.data["updated_at"] = utc_now_iso()
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.state_path.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, self.state_path)
