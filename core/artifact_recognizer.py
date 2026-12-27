"""Look at the photos and suggest the artifact category (+ mask tool model). Suggestion only: the user
picks; the Batch tab fills in the first suggestion and marks it when the answer is not `sure`.

The panel used to guess from folder names (matA/matB = thin cloth) and STL thickness. Here a local
image-text model (tools/recognize_runner.py, own Python, `recognize.python`) compares 6 photos with short
descriptions of every category in core/artifact_presets.py.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageOps

from core.artifact_presets import get_preset, resolve_preset_mode

HARNESS_ROOT = Path(__file__).resolve().parent.parent
RUNNER = HARNESS_ROOT / "tools" / "recognize_runner.py"
SURE_MARGIN = 0.02  # top-1 minus top-2; with the untuned descriptions 22 of 23 such answers were right (47 objects, 2026-12-27)

# What each category looks like. "cloth-1side" and "mannequin-hard" look like flat-2side / mannequin: not told apart here.
LOOKS: dict[str, list[str]] = {
    "rigid-flip": ["a box", "an oil stove", "an ammunition box", "a cooking pot", "a kettle", "a flower vase",
                   "a metal box", "a wooden box", "an old suitcase", "a hoe blade"],
    "small": ["a ring", "a pair of scissors", "a crochet hook", "a hair clip", "a lighter", "a bobby pin"],
    "thin-long": ["a sword", "a knife", "a ruler", "a spearhead", "a carrying pole", "a machete", "a long thin wooden stick"],
    "large": ["a back basket", "a corrugated metal bin", "a large round basket", "a large jar", "a large woven back basket with straps"],
    "fine-detail": ["a round bamboo basket", "a fish trap", "a woven basket", "a fish basket", "a broom", "a rattan bowl"],
    "plate-2side": ["a metal comb", "a horn comb", "a name tag", "a flat badge", "a medal", "a thin blade"],
    "metal": ["a mug", "an aluminium cup", "a mess tin", "a canteen", "an aluminium box"],
    "shiny": ["a bottle", "a frying pan", "lacquered wood", "glazed ceramic", "a ceramic teapot", "a porcelain bowl"],
    "transparent": ["a glass cup", "an oil lamp", "a syringe", "a mirror"],
    "plain": ["a plain cup", "a plain bowl", "a plain bamboo tube"],
    "mannequin": ["a shirt on a mannequin", "a long dress on a mannequin", "clothes on a mannequin", "a sweater on a mannequin",
                  "a scarf on a mannequin"],
    "soft-2side": ["a cloth bag", "a wallet", "a hat", "a sock", "a toy chicken", "baby clothes lying on a table"],
    "cloth-bag": ["a standing cloth bag with an open mouth", "a camouflage bag", "a drawstring bag", "a camouflage fabric pouch"],
    "bag-strap": ["a handbag", "a backpack", "a tote bag", "a leather handbag"],
    "pillow": ["a pillowcase", "a pillow cover", "an embroidered pillow", "a bolster pillow", "a padded jacket", "a puffy pillowcase"],
    "paper-2side": ["a greeting card", "a postcard", "a letter", "a paper cover", "a photograph", "a postage stamp", "a banknote"],
    "flat-2side": ["an embroidered panel", "a two-sided embroidery picture", "an embroidered cloth", "a handkerchief",
                   "a flat embroidered cloth", "a flat piece of white fabric", "a crocheted lace doily", "a cross-stitch embroidery"],
    "fan": ["a cloth fan", "a paper fan", "an embroidered open fan"],
    "embroidery-cutout": ["an embroidered flower", "an embroidered applique", "an embroidered patch"],
    "large-soft": ["a hammock", "a blanket", "a curtain"],
}
_TEMPLATES = ("a photo of {}.", "a museum photo of {} on a table.")
_FLAT = {"flat-2side", "paper-2side", "embroidery-cutout", "cloth-1side"}


def pick_photos(photo_dirs: list[Path], total: int = 6) -> list[Path]:
    """Photos spread evenly over every pose folder."""
    dirs = [d for d in photo_dirs if Path(d).is_dir()]
    out: list[Path] = []
    for i, d in enumerate(dirs):
        n = total // len(dirs) + (i < total % len(dirs))
        files = sorted(p for p in Path(d).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        out += [files[int((k + 0.5) * len(files) / n)] for k in range(min(n, len(files)))]
    return out


def is_dark_table(images: list[Image.Image]) -> bool:
    """Same rule as the mask tool: a quarter of the frame border is near black in half of the photos."""
    hits = 0
    for im in images:
        v = np.asarray(im.resize((160, 107))).max(2)
        hits += np.concatenate([v[:5].ravel(), v[-5:].ravel(), v[:, :5].ravel(), v[:, -5:].ravel()]).__lt__(48).mean() >= 0.25
    return bool(images) and int(hits) >= max(1, len(images) // 2)


def auto_mask_model(preset_id: str | None, dark_table: bool) -> str:
    """Model for unattended masks. birefnet-table keeps the whole table on white turntables and solid objects."""
    if preset_id == "thin-long":
        return "sam2-auto"  # BiRefNet keeps the whole turntable; auto_mask falls back when the tool cannot do it
    return "birefnet-table" if preset_id in _FLAT and dark_table else "birefnet-general"


def mask_advice(preset_id: str, dark_table: bool) -> dict[str, str]:
    """Mask tool setting. Measured 2026-12-28 on 9 objects x 6 photos against the existing masks (DECISIONS.md)."""
    table = "bàn tối" if dark_table else "bàn sáng"
    if auto_mask_model(preset_id, dark_table) == "birefnet-table":
        return {"model": "birefnet-table", "why": "vải, giấy phẳng trên bàn tối; đồ ren thủng thì dùng birefnet-general"}
    if preset_id == "mannequin":
        return {"model": "SAM 2 · Manơcanh 360°", "why": "giữ khe tay, không dính đèn và kệ phía sau"}
    if preset_id == "transparent":
        return {"model": "SAM 2 (chấm điểm)", "why": "model tự động dễ khoét mất phần kính"}
    if preset_id == "thin-long":
        return {"model": "sam2-auto", "why": "vật mảnh: SAM 2 tự chấm điểm, không lấy nhầm bàn xoay như BiRefNet"}
    return {"model": "birefnet-general", "why": f"ổn định nhất cho loại này trên {table}"}


def rank(scores: list[float], owners: list[str]) -> list[tuple[str, float]]:
    """Category score = mean of its two best descriptions."""
    by: dict[str, list[float]] = {}
    for s, o in zip(scores, owners):
        by.setdefault(o, []).append(s)
    return sorted(((k, sum(sorted(v)[-2:]) / min(2, len(v))) for k, v in by.items()), key=lambda t: -t[1])


def _thumbs(photos: list[Path], folder: Path) -> tuple[list[str], list[Image.Image]]:
    folder.mkdir()
    paths, thumbs = [], []
    for i, p in enumerate(photos):
        with Image.open(p) as im:
            im.draft("RGB", (1024, 1024))
            im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((896, 896))
        paths.append(str(folder / f"{i}.jpg"))
        im.save(paths[-1], quality=92)
        thumbs.append(im)
    return paths, thumbs


def recognize_many(objects: list[tuple[list[Path], bool]], cfg: dict[str, Any] | None,
                   runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> list[dict[str, Any]]:
    """One answer per (photo folders, has STL). The model is loaded once for the whole list; one bad object spoils only itself."""
    def fail(reason: str) -> dict[str, Any]:
        return {"ok": False, "reason": reason}

    s = (cfg or {}).get("recognize") or {}
    if not s.get("enabled"):
        return [fail("Nhận diện từ ảnh đang tắt (recognize.enabled)") for _ in objects]
    py = Path(str(s.get("python") or ""))
    if not py.is_file():
        return [fail(f"Không thấy Python có PyTorch cho phần nhận diện: '{py}' (recognize.python trong config.local.yaml)") for _ in objects]
    owners = [k for k, looks in LOOKS.items() for _ in looks for _ in _TEMPLATES]
    prompts = [t.format(x) for looks in LOOKS.values() for x in looks for t in _TEMPLATES]
    answers: list[dict[str, Any]] = [fail("Không có ảnh để nhận diện") for _ in objects]
    with tempfile.TemporaryDirectory(prefix="nhan_dien_") as tmp:
        ready: list[tuple[int, list[str], bool, list[str]]] = []  # object index, thumbnails, dark table, photo names
        for n, (dirs, _) in enumerate(objects):
            photos = pick_photos([Path(d) for d in dirs])
            if not photos:
                continue
            try:
                paths, thumbs = _thumbs(photos, Path(tmp) / str(n))
            except OSError as exc:
                answers[n] = fail(f"Không đọc được ảnh: {type(exc).__name__}")
                continue
            ready.append((n, paths, is_dark_table(thumbs), [p.name for p in photos]))
        if not ready:
            return answers
        try:
            res = runner([str(py), "-B", str(RUNNER)],
                         input=json.dumps({"model": s.get("model"), "sets": [r[1] for r in ready], "prompts": prompts}),
                         capture_output=True, text=True, encoding="utf-8", errors="replace",
                         timeout=float(s.get("timeout_seconds") or 180) + 10 * (len(ready) - 1))
            out = json.loads((res.stdout or "").strip().splitlines()[-1])
        except (subprocess.TimeoutExpired, OSError, ValueError, IndexError) as exc:
            out = {"ok": False, "reason": type(exc).__name__}
    for k, (n, _, dark, names) in enumerate(ready):
        if not out.get("ok") or out["sets"][k] is None:
            answers[n] = fail(f"Phần nhận diện lỗi: {out.get('reason') or 'không đọc được ảnh'}")
            continue
        ranked = rank(out["sets"][k], owners)
        margin = ranked[0][1] - ranked[1][1]
        top = [{"preset": p, "label": get_preset(p)["label"], "score": round(v, 4),
                "mode": resolve_preset_mode(p, objects[n][1]), "mask": mask_advice(p, dark)} for p, v in ranked[:3]]
        answers[n] = {"ok": True, "sure": margin >= SURE_MARGIN, "margin": round(margin, 4),
                      "dark_table": dark, "suggestions": top, "photos": names}
    return answers


def recognize(photo_dirs: list[Path], has_stl: bool, cfg: dict[str, Any] | None,
              runner: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> dict[str, Any]:
    return recognize_many([(photo_dirs, has_stl)], cfg, runner=runner)[0]
