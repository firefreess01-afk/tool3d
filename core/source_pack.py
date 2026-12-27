"""Pack an output folder as an editable *source* archive (one .zip) and restore it later.

Why: an output folder looks 7-10 GB in Explorer / Google Drive, but most of it is the
same photos hardlinked three times (`jpg/`, `work/auto_poses/pose_k/jpg/`,
`work/joint_input/jpg/`).  On disk that costs nothing, but a sync client uploads every
link as a full copy.  The pack stores each physical file once and records the other
names in `_source_pack.json`; `--restore` re-creates them as hardlinks, so the Metashape
projects (`<ID>.psx` reads `jpg/`, `work/project_multiface.psx` reads `work/joint_input/jpg/`),
the Blender polish file (relative `//` paths) and the re-export `.bat` all work again.

    python -m core.source_pack <output_dir> [--to D:\\Drive\\packs] [--slim]
    python -m core.source_pack --restore <pack.zip> [--into <parent_dir>]
    python -m core.source_pack --restore <folder>       (folder copied by the "final_edit" backup)

`core/backup_final.py` builds on this for the backup tab: same stored/links plan, fewer files.
`--slim` also leaves out texture backups (`*_bak`, `work/backup_*`, `_versions/`).
Blender auto-backups (`*.blend1`) are always left out.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

HARNESS_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "_source_pack.json"
_DEFLATE_EXT = {".obj", ".mtl", ".json", ".yaml", ".yml", ".log", ".txt", ".npy", ".ply",
                ".stl", ".csv", ".bat", ".py", ".xml", ".md"}


def _excluded(rel: Path, slim: bool) -> bool:
    name = rel.name.lower()
    if name.endswith(".blend1"):
        return True
    if not slim:
        return False
    parts = [p.lower() for p in rel.parts]
    if name.endswith("_bak") or name.endswith(".bak"):
        return True
    if parts[0] == "_versions":
        return True
    return any(p.startswith("backup_") for p in parts[:-1])


def plan_pack(
    out_dir: Path, slim: bool = False, exclude: Callable[[Path], bool] | None = None
) -> dict[str, Any]:
    """Files to store (each physical file once) and the hardlink names to re-create."""
    out_dir = Path(out_dir).resolve()
    all_files: list[Path] = []
    for root, dirs, files in os.walk(out_dir):
        dirs.sort()
        for f in files:
            all_files.append(Path(root, f).relative_to(out_dir))
    # shallow paths first: the top-level `jpg/` copy is the one stored
    all_files.sort(key=lambda r: (len(r.parts), str(r).lower()))
    stored: list[str] = []
    links: list[list[str]] = []
    excluded: list[str] = []
    seen: dict[tuple[int, int], str] = {}
    size_stored = size_linked = 0
    for rel in all_files:
        if rel.name == MANIFEST:
            continue
        if exclude(rel) if exclude else _excluded(rel, slim):
            excluded.append(rel.as_posix())
            continue
        st = os.stat(out_dir / rel)
        key = (st.st_dev, st.st_ino)
        if st.st_nlink > 1 and st.st_ino and key in seen:
            links.append([rel.as_posix(), seen[key]])
            size_linked += st.st_size
            continue
        if st.st_nlink > 1 and st.st_ino:
            seen[key] = rel.as_posix()
        stored.append(rel.as_posix())
        size_stored += st.st_size
    return {"stored": stored, "links": links, "excluded": excluded,
            "size_stored": size_stored, "size_linked": size_linked}


def pack(out_dir: Path, dest: Path | None = None, slim: bool = False, logger=None) -> dict[str, Any]:
    log = logger or print
    out_dir = Path(out_dir).resolve()
    if not out_dir.is_dir():
        raise FileNotFoundError(out_dir)
    if dest is None:
        dest = HARNESS_ROOT / "packs"
    dest = Path(dest)
    if dest.suffix.lower() != ".zip":
        dest = dest / f"{out_dir.name}{'_slim' if slim else ''}_source.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    plan = plan_pack(out_dir, slim)
    log(f"[pack] {out_dir.name}: {len(plan['stored'])} file ({plan['size_stored']/2**20:,.0f} MB), "
        f"{len(plan['links'])} link trùng bỏ qua ({plan['size_linked']/2**20:,.0f} MB), "
        f"{len(plan['excluded'])} file loại")
    manifest = link_manifest(out_dir, plan, slim)
    tmp = dest.with_name(dest.name + ".part")
    t0 = time.time()
    done = 0
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
        zf.writestr(f"{out_dir.name}/{MANIFEST}", json.dumps(manifest, ensure_ascii=False, indent=1))
        for i, rel in enumerate(plan["stored"]):
            p = out_dir / rel
            ct = zipfile.ZIP_DEFLATED if p.suffix.lower() in _DEFLATE_EXT else zipfile.ZIP_STORED
            zf.write(p, f"{out_dir.name}/{rel}", compress_type=ct, compresslevel=1 if ct == zipfile.ZIP_DEFLATED else None)
            done += p.stat().st_size
            if i % 200 == 0 and i:
                log(f"[pack] {done/2**20:,.0f}/{plan['size_stored']/2**20:,.0f} MB")
    os.replace(tmp, dest)
    info = {"zip": str(dest), "zip_mb": round(dest.stat().st_size / 2**20, 1),
            "files": len(plan["stored"]), "links": len(plan["links"]),
            "excluded": len(plan["excluded"]), "seconds": round(time.time() - t0, 1)}
    log(f"[pack] Xong: {dest} ({info['zip_mb']:,} MB, {info['seconds']} s)")
    return info


def _safe_member(base: Path, name: str) -> Path:
    target = (base / name).resolve()
    if base.resolve() not in target.parents and target != base.resolve():
        raise ValueError(f"unsafe path in zip: {name}")
    return target


def link_manifest(out_dir: Path, plan: dict[str, Any], slim: bool = False) -> dict[str, Any]:
    """Content of `_source_pack.json`: what `restore` needs to rebuild the folder."""
    return {
        "format": 1, "name": out_dir.name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_dir": str(out_dir), "harness_root": str(HARNESS_ROOT), "slim": slim,
        "links": plan["links"], "excluded": plan["excluded"],
    }


def restore(src: Path, into: Path | None = None, logger=None) -> Path:
    """Unpack a source zip (or finish a folder backup in place) and re-create the hardlinks."""
    log = logger or print
    src = Path(src)
    if src.is_dir():
        out_dir = src.resolve()
        if not (out_dir / MANIFEST).is_file():
            raise ValueError("không phải gói source (thiếu _source_pack.json)")
        manifest = json.loads((out_dir / MANIFEST).read_text(encoding="utf-8"))
    else:
        into = Path(into or HARNESS_ROOT).resolve()
        with zipfile.ZipFile(src) as zf:
            mf_names = [n for n in zf.namelist() if n.endswith("/" + MANIFEST) and n.count("/") == 1]
            if not mf_names:
                raise ValueError("không phải gói source (thiếu _source_pack.json)")
            manifest = json.loads(zf.read(mf_names[0]).decode("utf-8"))
            out_dir = _safe_member(into, manifest["name"])
            if out_dir.exists():
                raise FileExistsError(f"{out_dir} đã tồn tại — đổi tên hoặc chọn --into khác")
            for m in zf.infolist():
                _safe_member(into, m.filename)
            zf.extractall(into)
    n_link = n_copy = 0
    for dup, first in manifest.get("links", []):
        d, s = _safe_member(out_dir, dup), _safe_member(out_dir, first)
        if d.exists():
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(s, d)
            n_link += 1
        except OSError:
            shutil.copy2(s, d)
            n_copy += 1
    # re-point the 1-click re-export .bat at this machine / folder
    old_root, old_dir = manifest.get("harness_root", ""), manifest.get("source_dir", "")
    for bat in out_dir.glob("*_reexport_after_polish.bat"):
        txt = bat.read_text(encoding="utf-8", errors="ignore")
        new = txt.replace(old_dir, str(out_dir)) if old_dir else txt
        new = new.replace(old_root, str(HARNESS_ROOT)) if old_root else new
        if new != txt:
            bat.write_text(new, encoding="utf-8")
    log(f"[restore] {out_dir}: dựng lại {n_link} hardlink, {n_copy} bản copy")
    from core.backup_final import psx_missing_photos

    missing = psx_missing_photos(out_dir)
    if missing:
        log(f"[restore] CẢNH BÁO: project Metashape thiếu {len(missing)} ảnh, ví dụ {missing[0]}")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m core.source_pack")
    ap.add_argument("output_dir", nargs="?")
    ap.add_argument("--to", help="thư mục hoặc đường dẫn .zip đích (mặc định <harness>/packs)")
    ap.add_argument("--slim", action="store_true", help="bỏ cả các bản backup texture / _versions")
    ap.add_argument("--restore", help="gói .zip (hoặc thư mục đã sao lưu): giải nén và dựng lại hardlink")
    ap.add_argument("--into", help="thư mục cha để giải nén (mặc định thư mục harness)")
    a = ap.parse_args(argv)
    if a.restore:
        restore(Path(a.restore), Path(a.into) if a.into else None)
        return 0
    if not a.output_dir:
        ap.error("cần output_dir hoặc --restore")
    pack(Path(a.output_dir), Path(a.to) if a.to else None, slim=a.slim)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
