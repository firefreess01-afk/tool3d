"""Content-addressed snapshot / rollback for artifact output folders.

Every post-processing step that rewrites deliverables in place (delight, despill,
re-texture, ...) should call :func:`snapshot_outputs` first. Snapshots live in
``<output_dir>/_versions/``:

    _versions/
      blobs/<sha256>          one copy per distinct file content (dedup across versions)
      v001/manifest.json      files + sha256 + label + optional metrics
      v002/manifest.json
      hash_cache.json         (size, mtime_ns) -> sha256, avoids re-hashing a 700 MB OBJ

Because blobs are content-addressed, an unchanged 700 MB master OBJ is stored once
no matter how many texture-only fixes are snapshotted on top of it.

The first snapshot (v001) is the baseline and is never pruned.

CLI::

    python -m core.versioning list     <output_dir>
    python -m core.versioning snapshot <output_dir> [--label L]
    python -m core.versioning rollback <output_dir> <version>
    python -m core.versioning diff     <output_dir> <version_a> <version_b>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

VERSIONS_DIRNAME = "_versions"
MANIFEST_NAME = "manifest.json"
HASH_CACHE_NAME = "hash_cache.json"
DEFAULT_KEEP_LAST = 10

# Deliverables tracked by default (top level of the output folder only).
_TRACK_SUFFIXES = {".obj", ".mtl", ".glb", ".stl", ".png", ".jpg", ".jpeg"}
_TRACK_EXACT = {"report.json", "ui_run_config.yaml"}
# QA renders / comparison sheets are regenerated freely and are not deliverables.
_SKIP_PREFIXES = ("qa_", "compare_", "ref_photos")

_LOCK = threading.Lock()


class VersioningError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _vroot(output_dir: Path) -> Path:
    return Path(output_dir) / VERSIONS_DIRNAME


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _load_hash_cache(output_dir: Path) -> dict[str, Any]:
    p = _vroot(output_dir) / HASH_CACHE_NAME
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_hash_cache(output_dir: Path, cache: dict[str, Any]) -> None:
    p = _vroot(output_dir) / HASH_CACHE_NAME
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    os.replace(tmp, p)


_CACHE_MIN_BYTES = 32 * 1024 * 1024  # smaller files are always re-hashed (cheap)
_RACY_WINDOW_NS = 2_000_000_000  # like git's "racy clean": don't trust (size, mtime) written right before hashing


def _hash_with_cache(path: Path, rel: str, cache: dict[str, Any]) -> str:
    """sha256 of ``path``; reuses a cached hash only for big files whose mtime is clearly older than the hash.

    (size, mtime) alone is not enough: two same-size writes within one filesystem timestamp tick
    look identical, so an entry is trusted only if the file was last modified >= 2 s before it was hashed.
    """
    st = path.stat()
    key = f"{st.st_size}:{st.st_mtime_ns}"
    ent = cache.get(rel)
    if (
        st.st_size >= _CACHE_MIN_BYTES
        and isinstance(ent, dict)
        and ent.get("key") == key
        and ent.get("sha256")
        and st.st_mtime_ns <= int(ent.get("hashed_at_ns", 0)) - _RACY_WINDOW_NS
    ):
        return str(ent["sha256"])
    hashed_at = time.time_ns()
    sha = _sha256_file(path)
    if st.st_size >= _CACHE_MIN_BYTES:
        cache[rel] = {"key": key, "sha256": sha, "hashed_at_ns": hashed_at}
    return sha


def default_tracked_files(output_dir: Path) -> list[Path]:
    """Deliverable files at the top level of an output folder."""
    output_dir = Path(output_dir)
    out: list[Path] = []
    for p in sorted(output_dir.iterdir()) if output_dir.is_dir() else []:
        if not p.is_file():
            continue
        name = p.name.lower()
        if name in _TRACK_EXACT:
            out.append(p)
            continue
        if name.startswith(_SKIP_PREFIXES):
            continue
        if p.suffix.lower() in _TRACK_SUFFIXES:
            out.append(p)
    return out


def _version_dirs(output_dir: Path) -> list[Path]:
    root = _vroot(output_dir)
    if not root.is_dir():
        return []
    dirs = [d for d in root.iterdir() if d.is_dir() and d.name.startswith("v") and d.name[1:].isdigit()]
    return sorted(dirs, key=lambda d: int(d.name[1:]))


def _read_manifest(vdir: Path) -> dict[str, Any]:
    return json.loads((vdir / MANIFEST_NAME).read_text(encoding="utf-8"))


def _write_manifest(vdir: Path, manifest: dict[str, Any]) -> None:
    vdir.mkdir(parents=True, exist_ok=True)
    tmp = vdir / (MANIFEST_NAME + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, vdir / MANIFEST_NAME)


def _resolve_version_dir(output_dir: Path, version: str | int) -> Path:
    if isinstance(version, int) or str(version).isdigit():
        name = f"v{int(version):03d}"
    else:
        name = str(version)
    vdir = _vroot(output_dir) / name
    if not (vdir / MANIFEST_NAME).is_file():
        raise VersioningError(f"Version không tồn tại: {name} trong {output_dir}")
    return vdir


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def snapshot_outputs(
    output_dir: Path,
    label: str,
    files: Iterable[Path] | None = None,
    reason: str = "",
    metrics: dict[str, Any] | None = None,
    keep_last: int = DEFAULT_KEEP_LAST,
) -> dict[str, Any]:
    """Snapshot deliverables of ``output_dir`` and return the new manifest.

    If nothing changed since the latest snapshot, no new version is created and the
    latest manifest is returned with ``"reused": True``.
    """
    output_dir = Path(output_dir).resolve()
    if not output_dir.is_dir():
        raise VersioningError(f"Output folder không tồn tại: {output_dir}")

    with _LOCK:
        root = _vroot(output_dir)
        blobs = root / "blobs"
        blobs.mkdir(parents=True, exist_ok=True)
        cache = _load_hash_cache(output_dir)

        file_list = list(files) if files is not None else default_tracked_files(output_dir)
        entries: list[dict[str, Any]] = []
        for fp in file_list:
            fp = Path(fp).resolve()
            if not fp.is_file():
                continue
            try:
                rel = fp.relative_to(output_dir).as_posix()
            except ValueError as exc:
                raise VersioningError(f"File nằm ngoài output folder: {fp}") from exc
            if rel.startswith(VERSIONS_DIRNAME + "/"):
                continue
            sha = _hash_with_cache(fp, rel, cache)
            blob = blobs / sha
            if not blob.is_file():
                tmp = blobs / (sha + ".partial")
                shutil.copy2(fp, tmp)
                os.replace(tmp, blob)
            entries.append({"path": rel, "sha256": sha, "size": fp.stat().st_size})
        _save_hash_cache(output_dir, cache)
        entries.sort(key=lambda e: e["path"])

        existing = _version_dirs(output_dir)
        if existing:
            last = _read_manifest(existing[-1])
            same = [(e["path"], e["sha256"]) for e in last.get("files", [])] == [
                (e["path"], e["sha256"]) for e in entries
            ]
            if same:
                last["reused"] = True
                return last

        next_no = (int(existing[-1].name[1:]) + 1) if existing else 1
        manifest = {
            "version": f"v{next_no:03d}",
            "label": label,
            "reason": reason,
            "created_at": _now_iso(),
            "is_baseline": next_no == 1,
            "files": entries,
            "total_bytes": int(sum(e["size"] for e in entries)),
            "metrics": metrics or {},
        }
        _write_manifest(root / manifest["version"], manifest)
        manifest["reused"] = False

    if keep_last and keep_last > 0:
        prune_versions(output_dir, keep_last=keep_last)
    return manifest


def attach_metrics(output_dir: Path, version: str | int, metrics: dict[str, Any], key: str = "metrics") -> None:
    """Store metrics (e.g. 'metrics_after') on an existing version manifest."""
    with _LOCK:
        vdir = _resolve_version_dir(Path(output_dir), version)
        m = _read_manifest(vdir)
        m[key] = metrics
        _write_manifest(vdir, m)


def list_versions(output_dir: Path) -> list[dict[str, Any]]:
    out = []
    for vdir in _version_dirs(Path(output_dir)):
        try:
            m = _read_manifest(vdir)
        except Exception:
            continue
        out.append(
            {
                "version": m.get("version", vdir.name),
                "label": m.get("label", ""),
                "reason": m.get("reason", ""),
                "created_at": m.get("created_at", ""),
                "is_baseline": bool(m.get("is_baseline")),
                "file_count": len(m.get("files", [])),
                "total_bytes": m.get("total_bytes", 0),
            }
        )
    return out


def diff_versions(output_dir: Path, version_a: str | int, version_b: str | int) -> dict[str, list[str]]:
    a = {e["path"]: e["sha256"] for e in _read_manifest(_resolve_version_dir(Path(output_dir), version_a))["files"]}
    b = {e["path"]: e["sha256"] for e in _read_manifest(_resolve_version_dir(Path(output_dir), version_b))["files"]}
    return {
        "changed": sorted(p for p in a.keys() & b.keys() if a[p] != b[p]),
        "added": sorted(b.keys() - a.keys()),
        "removed": sorted(a.keys() - b.keys()),
    }


def rollback(output_dir: Path, version: str | int, snapshot_current: bool = True) -> dict[str, Any]:
    """Restore files of ``version``. The current state is snapshotted first so the rollback itself is undoable.

    Files that exist now but were not in ``version`` are left untouched and reported in ``extra_files``.
    """
    output_dir = Path(output_dir).resolve()
    vdir = _resolve_version_dir(output_dir, version)
    target = _read_manifest(vdir)

    pre = None
    if snapshot_current:
        pre = snapshot_outputs(output_dir, label=f"before_rollback_to_{target['version']}", keep_last=0)

    blobs = _vroot(output_dir) / "blobs"
    restored: list[str] = []
    with _LOCK:
        for e in target["files"]:
            blob = blobs / e["sha256"]
            if not blob.is_file():
                raise VersioningError(f"Thiếu blob cho {e['path']} ({e['sha256'][:12]}) — snapshot bị hỏng.")
        for e in target["files"]:
            dest = output_dir / e["path"]
            if dest.is_file() and dest.stat().st_size == e["size"] and _sha256_file(dest) == e["sha256"]:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".rollback_tmp")
            shutil.copy2(blobs / e["sha256"], tmp)
            if _sha256_file(tmp) != e["sha256"]:
                tmp.unlink(missing_ok=True)
                raise VersioningError(f"Kiểm tra sha256 thất bại khi khôi phục {e['path']}")
            os.replace(tmp, dest)
            restored.append(e["path"])
        # Invalidate hash cache entries for restored files (mtime changed).
        cache = _load_hash_cache(output_dir)
        for r in restored:
            cache.pop(r, None)
        _save_hash_cache(output_dir, cache)

    tracked_now = {p.relative_to(output_dir).as_posix() for p in default_tracked_files(output_dir)}
    extra = sorted(tracked_now - {e["path"] for e in target["files"]})
    return {
        "restored_version": target["version"],
        "restored_files": restored,
        "extra_files": extra,
        "pre_rollback_snapshot": pre["version"] if pre else None,
    }


def prune_versions(output_dir: Path, keep_last: int = DEFAULT_KEEP_LAST) -> list[str]:
    """Drop old versions (baseline v001 always kept) and garbage-collect unreferenced blobs."""
    output_dir = Path(output_dir)
    removed: list[str] = []
    with _LOCK:
        vdirs = _version_dirs(output_dir)
        candidates = [d for d in vdirs if d.name != "v001"]
        drop = candidates[:-keep_last] if len(candidates) > keep_last else []
        for d in drop:
            shutil.rmtree(d, ignore_errors=True)
            removed.append(d.name)
        if removed:
            referenced: set[str] = set()
            for d in _version_dirs(output_dir):
                try:
                    referenced.update(e["sha256"] for e in _read_manifest(d).get("files", []))
                except Exception:
                    # Unreadable manifest: be conservative and keep all blobs.
                    return removed
            for blob in (_vroot(output_dir) / "blobs").glob("*"):
                if blob.is_file() and blob.name not in referenced:
                    blob.unlink(missing_ok=True)
    return removed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m core.versioning", description="Snapshot / rollback output folders")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list")
    p_list.add_argument("output_dir")
    p_snap = sub.add_parser("snapshot")
    p_snap.add_argument("output_dir")
    p_snap.add_argument("--label", default="manual")
    p_rb = sub.add_parser("rollback")
    p_rb.add_argument("output_dir")
    p_rb.add_argument("version")
    p_diff = sub.add_parser("diff")
    p_diff.add_argument("output_dir")
    p_diff.add_argument("version_a")
    p_diff.add_argument("version_b")
    args = ap.parse_args(argv)

    out_dir = Path(args.output_dir)
    if args.cmd == "list":
        res: Any = list_versions(out_dir)
    elif args.cmd == "snapshot":
        m = snapshot_outputs(out_dir, label=args.label)
        res = {k: m[k] for k in ("version", "label", "reused", "total_bytes")}
    elif args.cmd == "rollback":
        res = rollback(out_dir, args.version)
    else:
        res = diff_versions(out_dir, args.version_a, args.version_b)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
