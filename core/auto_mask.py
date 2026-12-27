"""Auto-generate missing photo masks with the external "Batch AI Background Remover v4.0" tool.

The tool (rembg + BiRefNet on onnxruntime-gpu) has its own .venv; it is run as a subprocess through
`tools/auto_mask_runner.py`, never imported into the harness Python. Only poses WITHOUT a mask
folder get masks; a mask folder the user gave is never written to.

Where masks go (`auto_mask.location`):
- `beside_photos` (default, same layout the tool's GUI makes, reusable in Metashape by hand):
    X/jpg            -> X/mask
    X/jpg/mat-tren   -> X/mask/mat-tren
    X/mat-tren       -> X/mask/mat-tren
  Never inside the photo folder: Metashape align scans the photo folder recursively.
  Falls back to `work` when that place cannot be written.
- `work`: <work_dir>/auto_masks/<pose_id>
Masks already there are reused (the tool skips existing files), so a re-run costs nothing.
Complete mask sets made earlier are also reused from a shared `X/mask` (all poses in one folder)
and from the tool GUI's own layout `X/jpg/mat-tren/mask` — see `reusable_mask_dirs`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

_popen = subprocess.Popen  # module-local so tests can block the real tool without touching subprocess

HARNESS_ROOT = Path(__file__).resolve().parent.parent
RUNNER = HARNESS_ROOT / "tools" / "auto_mask_runner.py"

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
# Same names the tool treats as "the photo folder of a product" (core/processor.py KNOWN_SOURCE_IMAGE_DIRS)
PHOTO_DIR_NAMES = {
    "jpg", "jpeg", "jpegs", "png", "pngs", "images", "image", "img", "imgs", "photos", "photo",
    "pics", "pic", "pictures", "anh", "anh_goc", "anh-goc", "anhgoc", "hinh", "hinh_goc",
    "originals", "original", "source", "sources", "src", "input_images",
}

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "tool_dir": "",
    "python": "",
    "model": "birefnet-general",
    "erode_px": 1,
    "location": "beside_photos",
    "min_coverage": 0.9,
    "timeout_seconds": 7200,
    "use_gpu": True,
}


def settings(config: dict[str, Any] | None) -> dict[str, Any]:
    s = dict(DEFAULTS)
    s.update((config or {}).get("auto_mask") or {})
    return s


def list_photos(photos_dir: Path) -> list[Path]:
    d = Path(photos_dir)
    if not d.is_dir():
        return []
    return sorted(
        p for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in PHOTO_EXTS and not p.stem.lower().endswith(("_mask", "-mask"))
    )


def mask_coverage(photos_dir: Path, masks_dir: Path | None) -> tuple[int, int]:
    """(photos with a mask, photos) using the harness matching rule: `<stem>_mask`, `<stem>-mask`, `<stem>`."""
    photos = list_photos(photos_dir)
    if not photos or masks_dir is None or not Path(masks_dir).is_dir():
        return 0, len(photos)
    stems = {p.stem.lower() for p in Path(masks_dir).iterdir() if p.is_file()}
    hit = 0
    for ph in photos:
        sl = ph.stem.lower()
        if f"{sl}_mask" in stems or f"{sl}-mask" in stems or sl in stems:
            hit += 1
    return hit, len(photos)


def beside_photos_mask_dir(photos_dir: Path) -> Path:
    p = Path(photos_dir).resolve()
    if p.name.lower() in PHOTO_DIR_NAMES:
        return p.parent / "mask"
    if p.parent.name.lower() in PHOTO_DIR_NAMES:
        return p.parent.parent / "mask" / p.name
    return p.parent / "mask" / p.name


def reusable_mask_dirs(photos_dir: Path) -> list[Path]:
    """Places where masks made earlier (by the harness or by hand with the tool) may already be.

    Only reused when they cover every photo of the pose; never written to except the first one.
      1. beside_photos layout:            X/mask/mat-tren   (what the harness writes)
      2. one shared folder for all poses: X/mask            (user moved all masks together)
      3. tool GUI layout, inside photos:  X/jpg/mat-tren/mask
    """
    p = Path(photos_dir).resolve()
    if p.name.lower() in PHOTO_DIR_NAMES:
        shared = p.parent / "mask"
    elif p.parent.name.lower() in PHOTO_DIR_NAMES:
        shared = p.parent.parent / "mask"
    else:
        shared = p.parent / "mask"
    out: list[Path] = []
    for d in (beside_photos_mask_dir(p), shared, p / "mask"):
        if d not in out:
            out.append(d)
    return out


def _writable(d: Path) -> bool:
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / ".auto_mask_write_test"
        probe.write_bytes(b"")
        probe.unlink()
        return True
    except OSError:
        return False


BUNDLED_TOOL_DIR = HARNESS_ROOT / "tools" / "Batch_AI_Background_Remover_v4.0"  # copy shipped with the harness


def tool_python(s: dict[str, Any]) -> tuple[Path | None, Path | None, str]:
    """(python.exe of the tool, tool dir, reason if unusable)."""
    configured = str(s.get("tool_dir") or "").strip()
    # A configured path that is wrong is an error, never a silent switch to the (older) copy inside the harness
    tool_dir = Path(configured).expanduser() if configured else BUNDLED_TOOL_DIR
    if not (tool_dir / "core" / "processor.py").is_file():
        return None, None, f"không thấy tool mask tại '{tool_dir}' (auto_mask.tool_dir trong config.yaml)"
    py = Path(str(s.get("python") or "")) if s.get("python") else tool_dir / ".venv" / "Scripts" / "python.exe"
    if not py.is_file():
        return None, tool_dir, f"không thấy Python của tool mask '{py}' (chạy run.bat của tool 1 lần để tạo .venv)"
    return py, tool_dir, ""


def tool_command(py: Path, tool_dir: Path) -> list[str]:
    """The tool's own command file when it has one (its stable interface); older copies go through our runner."""
    cli = tool_dir / "mask_cli.py"
    if cli.is_file():
        return [str(py), "-I", str(cli)]
    return [str(py), "-I", str(RUNNER), "--tool-dir", str(tool_dir)]


def tool_models(s: dict[str, Any], runner: Callable[..., subprocess.CompletedProcess] | None = None) -> list[str]:
    """Models the tool says it can run unattended (`mask_cli.py --info`); [] for older copies or on any error."""
    py, tool_dir, _ = tool_python(s)
    if py is None or not (tool_dir / "mask_cli.py").is_file():
        return []
    cmd = [*tool_command(py, tool_dir), "--info"]
    try:
        proc = runner(cmd) if runner else subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, cwd=str(tool_dir))
        return list(json.loads((proc.stdout or "").strip().splitlines()[-1]).get("models") or [])
    except (OSError, ValueError, IndexError, AttributeError, subprocess.TimeoutExpired):
        return []


def generate_masks(
    photos_dir: Path,
    mask_dir: Path,
    s: dict[str, Any],
    log: Callable[[str], None] = print,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
) -> dict[str, Any]:
    """Run the tool on `photos_dir`, writing `<mask_dir>/<stem>_mask.png`."""
    py, tool_dir, why = tool_python(s)
    if py is None:
        return {"ok": False, "reason": why}
    cmd = [
        *tool_command(py, tool_dir),
        "--input", str(Path(photos_dir).resolve()),
        "--output", str(Path(mask_dir).resolve().parent),
        "--mask-dirname", Path(mask_dir).name,
        "--model", str(s.get("model") or "birefnet-general"),
        "--erode-px", str(int(s.get("erode_px", 1))),
    ]
    if not s.get("use_gpu", True):
        cmd.append("--cpu")
    log(f"[auto-mask] Tạo mask: {photos_dir} -> {mask_dir} (model {s.get('model')})")
    if runner is not None:
        proc = runner(cmd)
        out_lines = (proc.stdout or "").splitlines()
        code = proc.returncode
    else:
        out_lines = []
        p = _popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            cwd=str(tool_dir),
        )
        try:
            assert p.stdout is not None
            for line in p.stdout:
                line = line.rstrip()
                out_lines.append(line)
                if line.startswith("[auto-mask]"):
                    log(line)
            code = p.wait(timeout=float(s.get("timeout_seconds") or 7200))
        except subprocess.TimeoutExpired:
            p.kill()
            return {"ok": False, "reason": "quá thời gian chờ tool mask"}
    summary: dict[str, Any] = {}
    for line in reversed(out_lines):
        if line.startswith("{"):
            try:
                summary = json.loads(line)
                break
            except ValueError:
                pass
    hit, total = mask_coverage(photos_dir, mask_dir)
    ok = code == 0 and total > 0 and hit / total >= float(s.get("min_coverage", 0.9))
    res = {"ok": ok, "matched": hit, "photos": total, "returncode": code, **summary}
    if not ok:
        tail = " | ".join(out_lines[-5:])
        res["reason"] = f"tool mask lỗi (mã {code}, có mask {hit}/{total}): {tail}"
    return res


def _model_for(photos_dir: Path, preset_id: str | None) -> str:
    from PIL import Image

    from core.artifact_recognizer import auto_mask_model, is_dark_table, pick_photos

    thumbs = []
    for p in pick_photos([Path(photos_dir)], 8):
        try:
            with Image.open(p) as im:
                im.draft("RGB", (320, 320))
                thumbs.append(im.convert("RGB"))
        except OSError:
            continue
    return auto_mask_model(preset_id, is_dark_table(thumbs))


def ensure_masks_for_dir(
    photos_dir: Path,
    masks_dir: Path | None,
    config: dict[str, Any],
    work_dir: Path,
    label: str = "pose",
    log: Callable[[str], None] = print,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
) -> Path | None:
    """Return a mask folder for `photos_dir`: the given one, existing auto masks, or freshly generated ones.

    Returns `masks_dir` unchanged when it was given, when auto masks are off, or on any failure
    (the pipeline then runs as before without masks)."""
    s = settings(config)
    if masks_dir is not None:
        hit, total = mask_coverage(photos_dir, masks_dir)
        if total and hit / total < float(s.get("min_coverage", 0.9)):
            log(f"[auto-mask] {label}: thư mục mask đã chọn chỉ có {hit}/{total} mask — giữ nguyên, không ghi vào.")
        return masks_dir
    if not s.get("enabled", True):
        return None
    if not list_photos(photos_dir):
        return None
    if str(s.get("model")) == "auto":
        s["model"] = _model_for(photos_dir, (config or {}).get("artifact_preset"))
        log(f"[auto-mask] {label}: tự chọn model {s['model']}")

    candidates: list[Path] = []  # where new masks may be written
    if str(s.get("location", "beside_photos")) == "beside_photos":
        candidates.append(beside_photos_mask_dir(photos_dir))
    candidates.append(Path(work_dir).resolve() / "auto_masks" / label)

    reuse = reusable_mask_dirs(photos_dir)
    reuse += [c for c in candidates if c not in reuse]
    for target in reuse:
        hit, total = mask_coverage(photos_dir, target)
        if total and hit == total:  # partial = interrupted run: regenerate (the tool skips existing masks)
            log(f"[auto-mask] {label}: dùng lại {hit}/{total} mask có sẵn tại {target}")
            return target
    if s.get("model") == "sam2-auto" and "sam2-auto" not in tool_models(s, runner):
        log(f"[auto-mask] ⚠ {label}: tool mask này chưa có sam2-auto -> dùng birefnet-general, vật mảnh dễ dính bàn xoay, cần xem lại mask")
        s["model"] = "birefnet-general"
    for target in candidates:
        if not _writable(target):
            log(f"[auto-mask] {label}: không ghi được vào {target}, thử chỗ khác")
            continue
        res = generate_masks(photos_dir, target, s, log=log, runner=runner)
        if res.get("reason") and '"no_seed"' in res["reason"]:
            log(f"[auto-mask] ⚠ {label}: SAM 2 không tìm được ảnh mẫu -> dùng birefnet-general, cần xem lại mask")
            res = generate_masks(photos_dir, target, {**s, "model": "birefnet-general"}, log=log, runner=runner)
        if res.get("ok"):
            log(f"[auto-mask] {label}: xong {res['matched']}/{res['photos']} mask tại {target}")
            return target
        log(f"[auto-mask] {label}: {res.get('reason')} -> chạy tiếp KHÔNG mask")
        return None
    return None


def fill_missing_pose_masks(
    poses_spec: list[dict[str, Any]],
    config: dict[str, Any],
    work_dir: Path,
    log: Callable[[str], None] = print,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
) -> list[dict[str, Any]]:
    """Give every pose without `masks_dir` an auto-generated one (in place, also returned)."""
    for spec in poses_spec:
        if spec.get("masks_dir"):
            continue
        md = ensure_masks_for_dir(
            Path(spec["photos_dir"]), None, config, work_dir, label=str(spec.get("pose_id", "pose")), log=log, runner=runner
        )
        if md is not None:
            spec["masks_dir"] = md
    return poses_spec


def _log(msg: str) -> None:
    print(msg, flush=True)


if __name__ == "__main__":  # python -m core.auto_mask <photos_dir> [<work_dir>]
    from core.state import load_config

    cfg = load_config(HARNESS_ROOT / "config.yaml")
    pd = Path(sys.argv[1])
    wd = Path(sys.argv[2]) if len(sys.argv) > 2 else pd.parent / "work"
    out = ensure_masks_for_dir(pd, None, cfg, wd, label=pd.name, log=_log)
    print(f"masks_dir = {out}")
    sys.exit(0 if out else 1)
