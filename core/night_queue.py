"""Phan giu cho hang doi chay qua dem khong gay: con cho tren o dia, may khong ngu, tat may giua chung van chay tiep duoc."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterator

QUEUE_FILE = "batch_queue.json"
DEFAULTS: dict[str, Any] = {"min_free_gb": 50, "item_timeout_hours": 6}


def settings(config: dict[str, Any] | None) -> dict[str, Any]:
    return {**DEFAULTS, **((config or {}).get("night_queue") or {})}


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1024**3


@contextlib.contextmanager
def keep_awake() -> Iterator[None]:
    """Windows khong tu ngu trong luc hang doi chay (man hinh van tat binh thuong)."""
    if sys.platform != "win32":
        yield
        return
    import ctypes

    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def _write(root: Path, data: dict[str, Any]) -> None:
    p = Path(root) / QUEUE_FILE
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def start(root: Path, body: dict[str, Any]) -> None:
    """Ghi lai yeu cau; moi mon xong thi danh dau, de mat dien van biet con lai mon nao."""
    _write(root, {"started_at": time.strftime("%Y-%m-%d %H:%M"), "body": body, "done": [], "dirs": {}})


def began(root: Path, index: int, out_dir: Path) -> None:
    data = _read(root)
    if data is not None:
        data.setdefault("dirs", {})[str(index)] = str(out_dir)
        _write(root, data)


def mark(root: Path, index: int) -> None:
    data = _read(root)
    if data is not None and index not in data["done"]:
        data["done"].append(index)
        _write(root, data)


def _read(root: Path) -> dict[str, Any] | None:
    try:
        d = json.loads((Path(root) / QUEUE_FILE).read_text(encoding="utf-8"))
        return d if isinstance(d.get("body"), dict) and isinstance(d.get("done"), list) else None
    except (OSError, ValueError, AttributeError):
        return None


def pending(root: Path) -> dict[str, Any] | None:
    """Hang doi do dang: {"started_at", "names", "body"} chi gom cac mon chua xong; None neu khong co."""
    d = _read(root)
    if d is None:
        return None
    dirs = d.get("dirs") or {}
    # Chi mon dang dung do moi chay tiep trong thu muc cua no; mon chua bat dau van dung ban moi nhu yeu cau goc
    left = [{**it, **({"resume_dir": dirs[str(i)]} if str(i) in dirs else {})}
            for i, it in enumerate(d["body"].get("items") or []) if i not in d["done"]]
    if not left:
        return None
    return {"started_at": d.get("started_at", ""), "names": [str(it.get("artifact_id", "?")) for it in left],
            "body": {**d["body"], "items": left}}


def clear(root: Path) -> None:
    (Path(root) / QUEUE_FILE).unlink(missing_ok=True)
