"""Optional exposure lift for under-exposed textures (off by default).

Photos shot too dark (e.g. dark object on black backdrop at 1/80 s f/8) give a faithful but dark
texture. This step raises exposure the way a camera would:
  - gain applied in LINEAR light, equal on R/G/B -> hue and saturation ratios are preserved;
  - soft highlight shoulder on luminance -> bright threads/specular never clip to flat white;
  - atlas gutters / never-seen black texels stay black (gain on 0 is 0);
  - non-cumulative: re-running with another EV starts again from the pre-brighten backup
    (`<tex>.pre_brighten_bak`), and `ev=0` restores it. If another tool changed the texture after
    brightening, that newer file becomes the new base.

CLI: python -m core.texture_brighten <textured.obj> [--ev auto|1.0] [--target 0.30]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from core.texture_despill import _find_obj_textures

Image.MAX_IMAGE_PIXELS = None

# Auto mode: lift the median luminance of seen texels to this linear value (~sRGB 150 / 255
# would be too bright for dark artifacts; 0.18 linear = classic mid-grey = sRGB ~118).
DEFAULT_TARGET_LINEAR = 0.12  # sRGB ~97 / 255
MAX_EV = 2.0
CONTENT_MIN_SRGB = 4  # texels darker than this (all channels) count as gutter / unseen


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _shoulder(y: np.ndarray, knee: float = 0.75) -> np.ndarray:
    """Identity below `knee`, smooth roll-off to 1.0 above it (C1-continuous)."""
    span = 1.0 - knee
    over = np.maximum(y - knee, 0.0)
    return np.where(y <= knee, y, knee + span * (1.0 - np.exp(-over / span)))


def _content_mask(rgb_u8: np.ndarray, alpha: np.ndarray | None) -> np.ndarray:
    m = rgb_u8.max(axis=2) >= CONTENT_MIN_SRGB
    if alpha is not None:
        m &= alpha > 0
    return m


def auto_ev_for(rgb_u8: np.ndarray, alpha: np.ndarray | None, target_linear: float = DEFAULT_TARGET_LINEAR) -> float:
    """EV that brings the median luminance of seen texels to `target_linear` (0..MAX_EV)."""
    mask = _content_mask(rgb_u8, alpha)
    if mask.sum() < 1000:
        return 0.0
    step = max(1, int(math.sqrt(mask.sum() / 2_000_000)))
    sub = rgb_u8[::step, ::step][mask[::step, ::step]].astype(np.float32) / 255.0
    y = _srgb_to_linear(sub) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    med = float(np.median(y))
    if med <= 1e-5:
        return 0.0
    return float(np.clip(math.log2(target_linear / med), 0.0, MAX_EV))


def apply_exposure(rgb_u8: np.ndarray, ev: float, knee: float = 0.75, chunk_rows: int = 1024) -> np.ndarray:
    """Return a brightened copy of an (H, W, 3) uint8 image (row chunks keep 8K memory low)."""
    if abs(ev) < 1e-6:
        return rgb_u8.copy()
    gain = float(2.0**ev)
    w_lum = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    out = np.empty_like(rgb_u8)
    for r0 in range(0, rgb_u8.shape[0], chunk_rows):
        blk = _srgb_to_linear(rgb_u8[r0 : r0 + chunk_rows].astype(np.float32) / 255.0) * gain
        y = blk @ w_lum
        y_t = _shoulder(y, knee)
        scale = np.where(y > 1e-8, y_t / np.maximum(y, 1e-8), 1.0)
        blk = blk * scale[..., None]
        # keep any single channel from clipping (hue-preserving desaturate-free compression)
        mx = blk.max(axis=2, keepdims=True)
        blk = blk / np.maximum(mx, 1.0)
        out[r0 : r0 + chunk_rows] = np.round(_linear_to_srgb(blk) * 255.0).astype(np.uint8)
    return out


def _sidecar(tex: Path) -> Path:
    return tex.with_name(f"{tex.name}.brighten.json")


def _backup(tex: Path) -> Path:
    return tex.with_name(f"{tex.name}.pre_brighten_bak")


def brighten_texture_image(
    tex_path: Path,
    ev: float | str = "auto",
    target_linear: float = DEFAULT_TARGET_LINEAR,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Brighten one texture in place (non-cumulative, reversible). Returns an info dict."""
    tex_path = Path(tex_path).resolve()
    bak, side = _backup(tex_path), _sidecar(tex_path)

    base = tex_path
    if bak.is_file() and side.is_file():
        try:
            rec = json.loads(side.read_text(encoding="utf-8"))
            st = tex_path.stat()
            if int(rec.get("out_size", -1)) == st.st_size and abs(float(rec.get("out_mtime", 0)) - st.st_mtime) < 2.0:
                base = bak  # texture untouched since our last pass -> restart from original
        except Exception:
            base = tex_path
    if base == tex_path:
        shutil.copy2(tex_path, bak)

    with Image.open(base) as im:
        orig_mode = im.mode
        rgba = np.array(im.convert("RGBA"))
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    has_alpha = orig_mode in ("RGBA", "LA", "PA") and bool((alpha < 255).any())

    ev_val = auto_ev_for(rgb, alpha if has_alpha else None, target_linear) if str(ev).lower() == "auto" else float(ev)
    ev_val = float(np.clip(ev_val, 0.0, MAX_EV))

    mask = _content_mask(rgb, alpha if has_alpha else None)
    lum_before = float(rgb[mask].astype(np.float32).mean()) if mask.any() else 0.0
    out_rgb = apply_exposure(rgb, ev_val)
    lum_after = float(out_rgb[mask].astype(np.float32).mean()) if mask.any() else 0.0

    rgba[..., :3] = out_rgb
    out_im = Image.fromarray(rgba, mode="RGBA")
    if not has_alpha or tex_path.suffix.lower() in {".jpg", ".jpeg"}:
        out_im = out_im.convert("RGB")
    save_kw: dict[str, Any] = {"quality": 95} if tex_path.suffix.lower() in {".jpg", ".jpeg"} else {}
    out_im.save(tex_path, **save_kw)

    st = tex_path.stat()
    info = {
        "texture_path": str(tex_path),
        "ev": round(ev_val, 3),
        "gain": round(2.0**ev_val, 3),
        "mode": "auto" if str(ev).lower() == "auto" else "manual",
        "base": "backup" if base == bak else "current",
        "mean_srgb_before": round(lum_before, 1),
        "mean_srgb_after": round(lum_after, 1),
        "changed": ev_val > 1e-6 or base == bak,
    }
    side.write_text(json.dumps({**info, "out_size": st.st_size, "out_mtime": st.st_mtime}, indent=2), encoding="utf-8")
    msg = (
        f"[Brighten] {tex_path.name}: EV {ev_val:+.2f} (x{2.0**ev_val:.2f}) | "
        f"mean {lum_before:.1f} -> {lum_after:.1f} / 255"
    )
    if logger:
        logger.info(msg)
    else:
        print(msg, flush=True)
    return info


def brighten_obj_textures(
    obj_path: Path,
    ev: float | str = "auto",
    target_linear: float = DEFAULT_TARGET_LINEAR,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Brighten every diffuse texture of a textured OBJ with ONE shared EV (pages stay matched)."""
    obj_path = Path(obj_path).resolve()
    if not obj_path.is_file():
        raise FileNotFoundError(f"OBJ not found: {obj_path}")
    texs = _find_obj_textures(obj_path)
    if not texs:
        return {"obj_path": str(obj_path), "textures": [], "changed": False, "reason": "No textures found for OBJ."}

    ev_shared: float | str = ev
    if str(ev).lower() == "auto":
        # one EV for all atlas pages: measured on the union (from backups when they are the base)
        samples = []
        for t in texs:
            src = _backup(t) if (_backup(t).is_file() and _sidecar(t).is_file()) else t
            try:
                rec = json.loads(_sidecar(t).read_text(encoding="utf-8")) if _sidecar(t).is_file() else {}
                st = t.stat()
                if not (int(rec.get("out_size", -1)) == st.st_size and abs(float(rec.get("out_mtime", 0)) - st.st_mtime) < 2.0):
                    src = t
            except Exception:
                src = t
            with Image.open(src) as im:
                im.draft("RGB", (im.width // 4, im.height // 4))
                a = np.array(im.convert("RGBA").reduce(4))
            samples.append(a.reshape(-1, 4))
        allpx = np.concatenate(samples)[None, ...]
        has_a = bool((allpx[..., 3] < 255).any())
        ev_shared = auto_ev_for(allpx[..., :3], allpx[..., 3] if has_a else None, target_linear)

    results = [brighten_texture_image(t, ev_shared, target_linear, logger) for t in texs]
    return {
        "obj_path": str(obj_path),
        "ev": results[0]["ev"] if results else 0.0,
        "textures": results,
        "changed": any(r.get("changed") for r in results),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Optional exposure lift for a textured OBJ (non-cumulative).")
    ap.add_argument("obj", type=Path)
    ap.add_argument("--ev", default="auto", help="'auto' or stops of exposure, 0..2 (0 = restore original)")
    ap.add_argument("--target", type=float, default=DEFAULT_TARGET_LINEAR, help="auto: target median linear luminance")
    a = ap.parse_args(argv)
    ev: float | str = a.ev if str(a.ev).lower() == "auto" else float(a.ev)
    print(json.dumps(brighten_obj_textures(a.obj, ev, a.target), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
