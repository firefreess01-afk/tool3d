"""Gói sao lưu "Bản cuối, sửa được" (`final_edit` trong `core/backup_export.py`).

Giữ mọi thứ cần để sửa tiếp một hiện vật trên máy khác: file giao, project Metashape kèm ảnh chụp và mask,
file Blender, dữ liệu nguồn (`work/nguon`, `work/cach_dung*`). Chỉ bỏ những thứ biết chắc là bản sao hoặc
dựng lại được; file lạ thì giữ. Hardlink trùng chỉ lưu một lần và được `core.source_pack --restore` dựng lại.

Bản chốt của từng hiện vật đọc từ bảng trong `BAN_CHOT.md` (không có trong bảng = bản mới nhất).
Một hiện vật có thể giữ nhiều bản, mỗi bản một dòng (vd. gùi: bản từ scan và bản từ ảnh); dòng đầu là bản chính.
"""

from __future__ import annotations

import filecmp
import fnmatch
import os
import re
import zipfile
from pathlib import Path
from typing import Any

from core.source_pack import plan_pack

FINAL_PRESET = "final_edit"
FINAL_TABLE = "BAN_CHOT.md"

# Bản sao lưu do tool tự tạo (bản texture / project trước đó)
_SKIP_TOP_DIRS = {"_agisoft_backup", "_versions"}
_SKIP_ANYWHERE = ("*.blend1", "*.tmp", "*.part", "lock", "*_bak", "backup_manifest.json")
# Thư mục trung gian trong work/, pipeline dựng lại từ project + ảnh
_SCRATCH_DIRS = {
    "masks_eroded", "masks_focus", "masks_match", "photos_even", "even_photos", "cc_icp_tmp",
    "project_multiface.files", "project_shared_uv_tex.files", "master_uv.files", "web_glb_export.files",
    "backup_before_polish",
}
_SCRATCH_FILES = (
    "master_with_uv.*", "thin_warped*.obj", "thin_warped*.mtl", "warped_*.obj", "warped_*.mtl",
    "tex_pose_*.obj", "tex_pose_*.mtl", "tex_pose_*_cal_*.png", "high_half_mesh.obj", "joint_mesh.obj",
    "tie_points_aligned_to_stl.ply", "blended_page_*.png",
    "project_multiface.psx", "project_shared_uv_tex.psx", "master_uv.psx", "web_glb_export.psx",
)


def _match(name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


def _is_copy(a: Path, b: Path) -> bool:
    try:
        sa, sb = a.stat(), b.stat()
        if sa.st_size != sb.st_size:
            return False
        return abs(sa.st_mtime - sb.st_mtime) <= 2.0 or filecmp.cmp(a, b, shallow=False)
    except OSError:
        return False


def excluded_from_final(rel: Path, out_dir: Path) -> bool:
    parts = [p.lower() for p in rel.parts]
    name = parts[-1]
    if "__pycache__" in parts or _match(name, _SKIP_ANYWHERE):
        return True
    if len(parts) == 1:
        return False
    top = parts[0]
    if top in _SKIP_TOP_DIRS:
        return True
    if re.match(r"model\b|model[_(-]", top):  # bản chép file giao; chỉ bỏ khi đúng là bản sao
        return len(parts) == 2 and _is_copy(out_dir / rel, out_dir / rel.name)
    if top != "work":
        return False
    if len(parts) > 2 and (parts[1] in {"nguon", "polish"} or parts[1].startswith("cach_dung")):
        return False
    return any(p in _SCRATCH_DIRS for p in parts[1:-1]) or _match(name, _SCRATCH_FILES)


def plan_final(out_dir: Path) -> dict[str, Any]:
    out_dir = Path(out_dir)
    return plan_pack(out_dir, exclude=lambda rel: excluded_from_final(rel, out_dir))


def read_final_versions(harness_root: Path) -> dict[str, list[str]]:
    """{mã hiện vật viết thường: [`rN_YYYYMMDD`, ...]} theo thứ tự dòng trong BAN_CHOT.md; {} khi không có file."""
    try:
        text = (Path(harness_root) / FINAL_TABLE).read_text(encoding="utf-8")
    except OSError:
        return {}
    out: dict[str, list[str]] = {}
    for m in re.finditer(r"^\|([^|]+)\|\s*`?([rpv]\d+(?:_\d{8})?)`?\s*\|", text, re.MULTILINE | re.IGNORECASE):
        for word in m.group(1).split():
            if any(ch.isdigit() for ch in word):
                vers = out.setdefault(word.lower(), [])
                if m.group(2).lower() not in vers:
                    vers.append(m.group(2).lower())
    return out


def final_rank(folder_name: str, artifact_id: str, finals: dict[str, list[str]]) -> int:
    """1 = bản chính, 2, 3... = bản giữ thêm của cùng hiện vật; 0 = không có trong bảng."""
    for i, ver in enumerate(finals.get(artifact_id.strip().lower(), []), start=1):
        if re.search(rf"_{re.escape(ver)}(?:_|$)", folder_name.lower()):
            return i
    return 0


def psx_missing_photos(out_dir: Path, root: Path | None = None) -> list[str]:
    """Ảnh mà project Metashape cạnh file giao cần nhưng không nằm trong thư mục output.

    Project như vậy mở được trên máy khác nhưng không tô lại texture được. `root`: thư mục được phép
    chứa ảnh khi nhiều bản dùng chung (mặc định chính `out_dir`).
    """
    out_dir = Path(out_dir).resolve()
    root = Path(root).resolve() if root else out_dir
    missing: list[str] = []
    for files_dir in out_dir.glob("*.files"):
        for frame in files_dir.glob("*/*/frame.zip"):
            try:
                with zipfile.ZipFile(frame) as zf:
                    xml = zf.read("doc.xml").decode("utf-8", errors="replace")
            except (OSError, KeyError, zipfile.BadZipFile):
                continue
            for raw in re.findall(r'<photo path="([^"]+)"', xml):
                raw = raw.replace("&amp;", "&").replace("&apos;", "'")
                p = Path(os.path.normpath(frame.parent / raw))
                if root not in p.parents or not p.is_file():
                    missing.append(str(p))
    return missing
