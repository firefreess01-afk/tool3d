"""Một thư mục cho mỗi hiện vật: nguồn chung + mỗi bản dựng một thư mục con (THỬ NGHIỆM).

    <hiện vật>/
      jpg/ mask/ <scan>.stl          nguồn, chỉ lưu một lần, mọi bản dùng chung
      THONG_TIN.txt
      project/<bản>/
        model/                       file giao: GLB, OBJ, MTL, PNG, STL dựng từ ảnh
        <ID>.psx + <ID>.files        ảnh trỏ tương đối về ../../jpg
        <ID>_polish.blend, work/ ...

Tool đọc được cả kiểu này lẫn `output_*` cũ qua `deliver_dir()` / `source_root()`.
Xếp một output cũ sang kiểu mới (output cũ không bị đụng tới):

    python -m core.artifact_folder <output_dir> --source <thư mục có jpg, mask, stl> --to <thư mục cha>
                                   [--name r5_scan] [--note "..."] [--skip "work/nguon/*/x*"]

Ảnh, mask, STL được liên kết cứng khi cùng ổ. Mọi file khác là bản sao thật, vì xuất lại sẽ ghi đè lên chúng.
"""

from __future__ import annotations

import argparse
import filecmp
import fnmatch
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

HARNESS_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = "model"
PROJECT_DIR = "project"
VERSION_FILE = "_ban_dung.json"
INFO_FILE = "THONG_TIN.txt"
RELINK_SCRIPT = HARNESS_ROOT / "metashape_scripts" / "ms_relink_photos.py"
SOURCE_DIRS = ("jpg", "mask")
_DELIVERABLE = re.compile(r".*_(textured|photo_only|reconstructed)[^/\\]*\.(obj|mtl|png|jpe?g|glb|stl)$", re.IGNORECASE)
# Tạo lại được từ ảnh + project, không mang theo
_HEAVY_SCRATCH_DIRS = {"photos_harmonized", "web_glb_export.files", "project_multiface.files", "cc_icp_tmp"}


# ---------------------------------------------------------------- đọc cả hai kiểu thư mục
def _has_master(folder: Path) -> bool:
    return any(not p.stem.endswith("_view") for p in folder.glob("*_textured.obj"))


def deliver_dir(out_dir: Path) -> Path:
    """Nơi chứa file giao: `<bản>/model` ở kiểu mới, chính `out_dir` ở kiểu cũ (dù có bản chép `model/`)."""
    out_dir = Path(out_dir)
    model = out_dir / MODEL_DIR
    return model if not _has_master(out_dir) and _has_master(model) else out_dir


def version_dir(folder: Path) -> Path:
    """Ngược với `deliver_dir`: thư mục bản dựng (chứa work/, report.json) của một thư mục file giao."""
    folder = Path(folder)
    if folder.name.lower() == MODEL_DIR and deliver_dir(folder.parent) == folder:
        return folder.parent
    return folder


def source_root(out_dir: Path) -> Path | None:
    """Thư mục hiện vật chứa `jpg/` dùng chung, None với output kiểu cũ."""
    p = Path(out_dir).resolve().parent
    return p.parent if p.name.lower() == PROJECT_DIR and (p.parent / "jpg").is_dir() else None


def map_source_photos(sources: list[dict[str, Any]], root: Path) -> tuple[dict[str, str], dict[str, int]]:
    """{đường dẫn ảnh ghi lúc dựng: ảnh trong <hiện vật>/jpg}; khớp theo `tư thế/tên`, rồi theo tên duy nhất."""
    by_tail: dict[str, Path] = {}
    by_name: dict[str, list[Path]] = {}
    for p in (Path(root) / "jpg").rglob("*"):
        if p.is_file():
            by_tail[f"{p.parent.name}/{p.name}".lower()] = p
            by_name.setdefault(p.name.lower(), []).append(p)
    out: dict[str, str] = {}
    stats = {"shared": 0, "missing": 0}
    for src in sources:
        for cam in json.loads(Path(src["cameras_json"]).read_text(encoding="utf-8")).get("cameras", []):
            raw = cam.get("photo_path")
            if not raw:
                continue
            q = Path(raw)
            same = by_name.get(q.name.lower(), [])
            hit = by_tail.get(f"{q.parent.name}/{q.name}".lower()) or (same[0] if len(same) == 1 else None)
            if hit is None:
                stats["missing"] += 1
                continue
            out[os.path.normcase(os.path.abspath(raw))] = str(hit.resolve())
            stats["shared"] += 1
    return out, stats


def remember_harness_root() -> None:
    """File .bat trong thư mục hiện vật tìm tool qua đây khi không nằm trong thư mục tool."""
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        return
    try:
        p = Path(base) / "stl-tex-harness" / "root.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.is_file() or p.read_text(encoding="utf-8").strip() != str(HARNESS_ROOT):
            p.write_text(str(HARNESS_ROOT) + "\n", encoding="utf-8")
    except OSError:
        pass


# ---------------------------------------------------------------- xếp output cũ sang kiểu mới
def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if os.path.samefile(src, dst) or filecmp.cmp(src, dst, shallow=False):
            return
        raise FileExistsError(f"{dst} đã có và khác {src}")
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def copy_sources(source: Path, artifact: Path) -> dict[str, int]:
    """jpg/, mask/ và STL của hiện vật; bỏ `tach_nen` và các file .zip (tạo lại được hoặc trùng)."""
    n = {"jpg": 0, "mask": 0, "stl": 0}
    for sub in SOURCE_DIRS:
        base = Path(source) / sub
        for p in base.rglob("*") if base.is_dir() else ():
            if p.is_file() and p.suffix.lower() != ".zip":
                _link(p, Path(artifact) / sub / p.relative_to(base))
                n[sub] += 1
    for p in Path(source).iterdir():
        if p.is_file() and p.suffix.lower() in {".stl", ".txt"}:
            _link(p, Path(artifact) / p.name)
            n["stl"] += p.suffix.lower() == ".stl"
    if not n["jpg"]:
        raise FileNotFoundError(f"không thấy ảnh trong {Path(source) / 'jpg'}")
    return n


def _target(rel: Path) -> Path:
    if len(rel.parts) == 1 and _DELIVERABLE.match(rel.name):
        return Path(MODEL_DIR) / rel.name
    return rel


def _identity(p: Path) -> tuple[int, int]:
    st = p.stat()
    return st.st_size, int(st.st_mtime)


def photo_name_map(old_jpg: Path, new_jpg: Path) -> dict[str, str]:
    """{tên trong output/jpg: đường dẫn tương đối trong <hiện vật>/jpg}. Tên có thể khác (tiền tố tư thế)."""
    new = [p for p in Path(new_jpg).rglob("*") if p.is_file()]
    by_id: dict[tuple[int, int], list[Path]] = {}
    by_name: dict[str, list[Path]] = {}
    for p in new:
        by_id.setdefault(_identity(p), []).append(p)
        by_name.setdefault(p.name.lower(), []).append(p)
    out: dict[str, str] = {}
    for p in sorted(Path(old_jpg).iterdir()):
        cand = by_id.get(_identity(p), []) or by_name.get(p.name.lower(), [])
        if len(cand) > 1:
            cand = [c for c in cand if filecmp.cmp(p, c, shallow=False)]
        if cand:
            out[p.name] = cand[0].relative_to(new_jpg).as_posix()
    return out


def _portable_report(report: dict[str, Any], out_name: str, source: Path) -> dict[str, Any]:
    """Đường dẫn tuyệt đối trong output / thư mục nguồn -> tương đối so với thư mục bản dựng."""
    src_name = Path(source).name

    def fix(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        if isinstance(v, list):
            return [fix(x) for x in v]
        if not isinstance(v, str) or not re.match(r"^[A-Za-z]:[\\/]", v):
            return v
        parts = re.split(r"[\\/]+", v)
        low = [p.lower() for p in parts]
        if out_name.lower() in low:
            rel = Path(*parts[low.index(out_name.lower()) + 1:] or ["."])
            if rel.parts and rel.parts[0].lower() == "jpg":
                return "../../jpg"
            return _target(rel).as_posix()
        if src_name.lower() in low:
            tail = parts[len(low) - 1 - low[::-1].index(src_name.lower()) + 1:]
            return "/".join(["..", "..", *tail])
        return v

    return fix(report)


def write_info(artifact: Path) -> Path:
    """THONG_TIN.txt: các bản đang có và cách mở, đọc được không cần tool."""
    lines = [f"HIỆN VẬT {Path(artifact).name}", "",
             "jpg/    ảnh gốc, các bản dùng chung", "mask/   mask tách nền (PNG)"]
    lines += [f"{p.name}   file scan" for p in sorted(Path(artifact).glob("*.stl"))]
    lines += ["", "CÁC BẢN DỰNG (project/)"]
    for vf in sorted((Path(artifact) / PROJECT_DIR).glob(f"*/{VERSION_FILE}")):
        v = json.loads(vf.read_text(encoding="utf-8"))
        lines.append(f"- {vf.parent.name}: {v.get('note') or 'không ghi chú'} (từ {v.get('from', '?')})")
    lines += ["",
              "SỬA TIẾP",
              "- Lấy file giao: project/<bản>/model",
              "- Metashape: mở project/<bản>/*.psx. Ảnh trỏ tương đối về jpg/, nên chép hoặc dời cả thư mục hiện vật,",
              "  đừng tách riêng project/ khỏi jpg/.",
              "- Blender: mở *_polish.blend, tô, lưu ảnh (Alt+S), rồi chạy *_reexport_after_polish.bat."]
    p = Path(artifact) / INFO_FILE
    p.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return p


def arrange(out_dir: Path, source: Path, dest_parent: Path, name: str | None = None, note: str = "",
            skip: tuple[str, ...] = (), config: dict[str, Any] | None = None, logger=print) -> dict[str, Any]:
    """Chép `out_dir` thành `<dest_parent>/<tên hiện vật>/project/<name>`, dùng chung ảnh/mask/STL của `source`."""
    from core.backup_final import excluded_from_final, psx_missing_photos
    from core.blender_polish import discover_artifact_bundle, write_reexport_bat

    out_dir, source = Path(out_dir).resolve(), Path(source).resolve()
    m = re.search(r"_([rpv]\d+)(?:_\d{8})?$", out_dir.name, re.IGNORECASE)
    name = name or (m.group(1).lower() if m else out_dir.name)
    artifact = Path(dest_parent).resolve() / source.name
    if artifact == source:
        raise ValueError("đích trùng thư mục nguồn")
    ver = artifact / PROJECT_DIR / name
    if ver.exists():
        raise FileExistsError(f"{ver} đã có")
    t0 = time.time()
    counts = copy_sources(source, artifact)
    shared = [p for p in artifact.rglob("*") if p.is_file() and PROJECT_DIR not in p.relative_to(artifact).parts]
    by_size: dict[int, list[Path]] = {}
    for p in shared:
        by_size.setdefault(p.stat().st_size, []).append(p)

    tmp = ver.with_name(name + ".dang_chep")
    if tmp.exists():
        raise FileExistsError(f"{tmp} còn từ lần chép dở, xem lại rồi xóa")
    size = kept = 0
    left_out: list[str] = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out_dir)
        low = [x.lower() for x in rel.parts]
        if low[0] == "jpg":
            continue
        if low[0] == "input" and any(filecmp.cmp(p, q, shallow=False) for q in by_size.get(p.stat().st_size, [])):
            continue
        if (excluded_from_final(rel, out_dir) or _HEAVY_SCRATCH_DIRS & set(low[1:-1])
                or any(fnmatch.fnmatch(rel.as_posix(), s) for s in skip)):
            left_out.append(rel.as_posix())
            continue
        dst = tmp / _target(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        size += p.stat().st_size
        kept += 1
    logger(f"[xep] {kept} file, {size / 2**30:.2f} GB; ảnh {counts['jpg']}, mask {counts['mask']} dùng chung")

    # finished under a temporary name of the same depth, so relative paths hold and a failure is visible
    rep = tmp / "report.json"
    if rep.is_file():
        data = _portable_report(json.loads(rep.read_text(encoding="utf-8")), out_dir.name, source)
        rep.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    (tmp / VERSION_FILE).write_text(json.dumps(
        {"format": 1, "from": out_dir.name, "note": note, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
         "left_out": left_out}, indent=1, ensure_ascii=False), encoding="utf-8")
    try:
        write_reexport_bat(tmp, discover_artifact_bundle(tmp)["artifact_id"])
    except FileNotFoundError:
        pass
    remember_harness_root()

    psx = sorted(tmp.glob("*.psx"))
    relink: dict[str, Any] = {}
    if psx:
        relink = relink_psx(psx[0], photo_name_map(out_dir / "jpg", artifact / "jpg"), artifact / "jpg", config)
        outside = psx_missing_photos(tmp, artifact)
        if outside:
            raise RuntimeError(f"project còn trỏ {len(outside)} ảnh ra ngoài thư mục hiện vật, vd. {outside[0]}")
    os.replace(tmp, ver)
    write_info(artifact)
    res = {"artifact": str(artifact), "version": str(ver), "files": kept, "gb": round(size / 2**30, 2),
           "sources": counts, "left_out": len(left_out), "psx": relink, "seconds": round(time.time() - t0, 1)}
    logger(f"[xep] Xong: {ver} ({res['seconds']} s)")
    return res


def relink_psx(psx: Path, names: dict[str, str], jpg_root: Path, config: dict[str, Any] | None = None) -> dict[str, Any]:
    import logging

    from core.orchestrator import _run_metashape_script
    from core.state import load_config
    from core.system_info import find_metashape_info

    config = config or load_config(HARNESS_ROOT / "config.yaml")
    exe, _ = find_metashape_info(config)
    if exe is None or not Path(exe).is_file():
        raise RuntimeError("không tìm thấy Metashape: ảnh trong project chưa được trỏ về jpg/ chung")
    work = psx.parent / "work"
    work.mkdir(exist_ok=True)
    plan, out = work / "relink_photos.json", work / "relink_photos_metrics.json"
    plan.write_text(json.dumps({"names": names}, ensure_ascii=False), encoding="utf-8")
    out.unlink(missing_ok=True)
    _run_metashape_script(metashape_exe=Path(exe), script_path=RELINK_SCRIPT,
                          script_args=["--psx", str(psx), "--jpg-root", str(jpg_root), "--plan", str(plan),
                                       "--metrics-out", str(out)],
                          timeout_seconds=1800, logger=logging.getLogger("stl_tex_harness"))
    res = json.loads(out.read_text(encoding="utf-8"))
    plan.unlink()
    out.unlink()
    if res["not_found"]:
        raise RuntimeError(f"project {psx.name}: {res['not_found']} ảnh không tìm thấy trong {jpg_root}")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m core.artifact_folder")
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--source", type=Path, required=True, help="thư mục hiện vật có jpg/, mask/, *.stl")
    ap.add_argument("--to", type=Path, required=True, help="thư mục cha của thư mục hiện vật mới")
    ap.add_argument("--name", help="tên bản dựng, mặc định r<N> theo tên output")
    ap.add_argument("--note", default="", help="ghi chú trong THONG_TIN.txt")
    ap.add_argument("--skip", action="append", default=[], help="mẫu đường dẫn bỏ thêm, vd. 'work/nguon/*/x_textured*'")
    a = ap.parse_args(argv)
    res = arrange(a.output_dir, a.source, a.to, a.name, a.note, tuple(a.skip))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
