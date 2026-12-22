"""Post-fix for `photo-only-thin` deliverables: thinner sheet + uniform rim (edge) colour.

The analytical thin-sheet OBJ stores the front surface in vertices `[0, n)` and the back
surface in `[n, 2n)` with identical XY; rim (edge wall) faces join the two. This module

  * `set_thickness`: moves each front/back pair symmetrically about its mid-surface so the
    sheet is exactly `thickness_mm` thick (shape, size and UVs unchanged);
  * `recolor_rim`: repaints rim texels whose colour is far from the rim's dominant colour
    (e.g. the red face print bleeding onto one edge of a card) with that dominant colour,
    keeping a soft natural variation sampled from the good rim texels.

  * `round_edges`: soft rolled edge for cloth / embroidery (sheet thins towards the outline).

CLI: python -m core.thin_sheet_fix <output_dir> [--thickness 0.3] [--edge-round 1.5 --edge-ratio 0.3]
     [--no-rim] [--no-reexport]
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, gaussian_filter

Image.MAX_IMAGE_PIXELS = None


def read_obj(path: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    V, VT, FV, FT = [], [], [], []
    for ln in lines:
        if ln.startswith("v "):
            V.append(ln.split()[1:4])
        elif ln.startswith("vt "):
            VT.append(ln.split()[1:3])
        elif ln.startswith("f "):
            t = [x.split("/") for x in ln.split()[1:]]
            FV.append([int(a[0]) - 1 for a in t])
            FT.append([int(a[1]) - 1 if len(a) > 1 and a[1] else -1 for a in t])
    return lines, np.array(V, float), np.array(VT, float), np.array(FV, np.int64), np.array(FT, np.int64)


def write_obj_vertices(lines: list[str], V: np.ndarray, out_path: Path) -> None:
    it = iter(V)
    out = []
    for ln in lines:
        if ln.startswith("v "):
            x, y, z = next(it)
            out.append(f"v {x:.6f} {y:.6f} {z:.6f}")
        else:
            out.append(ln)
    Path(out_path).write_text("\n".join(out) + "\n", encoding="utf-8")


def sheet_pairs_ok(V: np.ndarray) -> bool:
    if len(V) % 2:
        return False
    n = len(V) // 2
    return bool(np.abs(V[:n, :2] - V[n:, :2]).max() < 1e-6 and np.all(V[:n, 2] > V[n:, 2]))


def set_thickness(V: np.ndarray, thickness_mm: float) -> np.ndarray:
    if not sheet_pairs_ok(V):
        raise ValueError("OBJ is not an analytical thin sheet (front/back vertex pairs not found)")
    n = len(V) // 2
    mid = 0.5 * (V[:n, 2] + V[n:, 2])
    out = V.copy()
    out[:n, 2] = mid + 0.5 * thickness_mm
    out[n:, 2] = mid - 0.5 * thickness_mm
    return out


def rim_faces(FV: np.ndarray, n: int) -> np.ndarray:
    return (FV < n).any(1) & (FV >= n).any(1)


def round_edges(V: np.ndarray, FV: np.ndarray, radius_mm: float = 1.5,
                edge_ratio: float = 0.3) -> tuple[np.ndarray, dict[str, Any]]:
    """Edge profile for cloth / embroidery.

    Within `radius_mm` of the outline each front/back pair moves along a quarter-circle profile so the
    thickness goes from the full value inside to `edge_ratio` x full at the outline:
      * edge_ratio < 1: soft rolled edge (cut-out embroidery: the rim shrinks to a thin lip instead of a
        hard, plastic-looking vertical cut);
      * edge_ratio > 1: hemmed edge (towel / handkerchief: folded hem thicker than the body).
    XY, topology and UVs are unchanged.
    """
    from scipy.spatial import cKDTree

    if not sheet_pairs_ok(V):
        raise ValueError("OBJ is not an analytical thin sheet (front/back vertex pairs not found)")
    n = len(V) // 2
    rim = rim_faces(FV, n)
    bidx = np.unique(FV[rim])
    bidx = bidx[bidx < n]
    if len(bidx) < 3 or radius_mm <= 0:
        return V.copy(), {"applied": False}
    d, _ = cKDTree(V[bidx, :2]).query(V[:n, :2])
    r = float(radius_mm)
    e = float(np.clip(edge_ratio, 0.02, 3.0))
    s = np.clip(d / r, 0.0, 1.0)
    f = e + (1.0 - e) * np.sqrt(1.0 - (1.0 - s) ** 2)  # quarter circle: vertical tangent at the lip
    mid = 0.5 * (V[:n, 2] + V[n:, 2])
    half = 0.5 * (V[:n, 2] - V[n:, 2]) * f
    out = V.copy()
    out[:n, 2] = mid + half
    out[n:, 2] = mid - half
    return out, {"applied": True, "radius_mm": r, "edge_ratio": e, "outline_vertices": int(len(bidx)),
                 "rounded_vertices": int((d < r).sum())}


def raster_faces(VT: np.ndarray, FT: np.ndarray, sel: np.ndarray, w: int, h: int) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    for tri in FT[sel]:
        pts = [(float(VT[i, 0]) * w, (1.0 - float(VT[i, 1])) * h) for i in tri]
        d.polygon(pts, fill=255, outline=255)
    return np.asarray(im) > 0


def clean_outline_bleed(tex: np.ndarray, face_mask: np.ndarray, outer_px: int = 80,
                        max_sat: float = 0.18, edge_px: int = 40, ds: int = 2,
                        hue_dist: float = 0.0) -> np.ndarray:
    """Replace background bleed along the face outline with the nearest clean face colour further
    inside: every texel in the outermost `edge_px` (smeared, stretched edge texels), plus neutral-grey
    texels (`sat < max_sat`) out to `outer_px`. `hue_dist` > 0 also takes texels whose brightness-free
    colour is that far from the face just inside `outer_px` (dark markers); shaded folds keep their hue."""
    from scipy.ndimage import binary_fill_holes, distance_transform_edt

    h, w = face_mask.shape
    hs, ws = h // ds, w // ds
    small = np.asarray(Image.fromarray(tex[..., :3]).resize((ws, hs), Image.Resampling.BOX), np.float32)
    fm = np.asarray(Image.fromarray(face_mask.astype(np.uint8) * 255).resize((ws, hs), Image.Resampling.NEAREST)) > 127
    depth = distance_transform_edt(fm)
    mx, mn = small.max(-1), small.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    bleed = fm & (((depth <= outer_px / ds) & (sat < max_sat)) | (depth <= edge_px / ds))
    if hue_dist > 0:
        # Outer outline only: trims around see-through holes (fan lace) really do change colour.
        near_outer = distance_transform_edt(binary_fill_holes(fm)) <= outer_px / ds
        inner = fm & (depth > outer_px / ds)
        if inner.any():
            far, (jy, jx) = distance_transform_edt(~inner, return_indices=True)
            soft = np.stack([gaussian_filter(small[..., c], 1.5) for c in range(3)], -1) + 1.0
            chroma = soft / soft.sum(-1, keepdims=True)
            off = np.linalg.norm(chroma - chroma[jy, jx], axis=-1) > hue_dist
            # far: thin parts (ribs) have no inside of their own, so nothing to compare with
            bleed |= fm & near_outer & ~inner & off & (far <= 1.3 * outer_px / ds)
    bleed = binary_dilation(bleed, iterations=1) & fm & (depth <= outer_px / ds + 1)
    if not bleed.any():
        return tex
    good = fm & ~bleed
    _, (iy, ix) = distance_transform_edt(~good, return_indices=True)
    fill = small[iy, ix]
    big_fill = np.asarray(Image.fromarray(np.clip(fill, 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR))
    big_bleed = np.asarray(Image.fromarray(bleed.astype(np.uint8) * 255).resize((w, h), Image.Resampling.BILINEAR)) / 255.0
    a = gaussian_filter(big_bleed.astype(np.float32), 1.5)[..., None] * face_mask[..., None]
    out = tex.copy()
    out[..., :3] = np.clip(tex[..., :3] * (1 - a) + big_fill * a, 0, 255).astype(np.uint8)
    return out


def _perimeter_fill(tex: np.ndarray, face_mask: np.ndarray, rim_mask: np.ndarray,
                    skip_px: int = 4, band_px: int = 40, ds: int = 4,
                    clean: dict[str, Any] | None = None) -> np.ndarray:
    """Colour each rim texel from the nearest face texel in a band just inside the face outline
    (skipping the outermost `skip_px`, where background bleed sits). Runs at 1/`ds` resolution."""
    from scipy.ndimage import distance_transform_edt

    h, w = face_mask.shape
    hs, ws = h // ds, w // ds
    tex = clean_outline_bleed(tex, face_mask, **(clean or {}))
    small = np.asarray(Image.fromarray(tex[..., :3]).resize((ws, hs), Image.Resampling.BOX), np.float32)
    fm = np.asarray(Image.fromarray(face_mask.astype(np.uint8) * 255).resize((ws, hs), Image.Resampling.NEAREST)) > 127
    depth = distance_transform_edt(fm)
    band = (depth > skip_px / ds) & (depth <= band_px / ds)
    _, (iy, ix) = distance_transform_edt(~band, return_indices=True)
    near = small[iy, ix]
    near = np.stack([gaussian_filter(near[..., c], 1.0) for c in range(3)], -1)
    big = np.asarray(Image.fromarray(np.clip(near, 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR))
    out = tex.copy()
    out[..., :3][rim_mask] = big[rim_mask]
    return out


def _metal_rim_fill(tex: np.ndarray, face_mask: np.ndarray, rim_mask: np.ndarray,
                    skip_px: int = 8, band_px: int = 60, ds: int = 4, smooth_px: float = 96.0,
                    lift: float = 1.06, desat: float = 0.35, grain: float = 0.8, grain_clip: float = 12.0,
                    line_energy: float = 7.0,
                    clean: dict[str, Any] | None = None) -> np.ndarray:
    """Rim colour for bare-metal plates (multiface.thin_rim_mode = "metal").

    "perimeter" copies the nearest outline texel across the whole wall: every detail of the face
    edge becomes a streak running through the thickness, which reads as moulded plastic. Here the
    wall gets (1) a base colour averaged over the face band and smoothed along the perimeter
    (`smooth_px`), slightly desaturated and lifted like a filed metal edge, plus (2) fine grain: the
    face texture's high-pass mirrored across the outline, so scratches vary over the wall as well
    (strong lines such as an engraved border are left out of the grain: `line_energy`).
    """
    from scipy.ndimage import distance_transform_edt

    h, w = face_mask.shape
    tex = clean_outline_bleed(tex, face_mask, **(clean or {}))
    rgb = tex[..., :3].astype(np.float32)
    # (1) base colour, low frequency only
    hs, ws = h // ds, w // ds
    small = np.asarray(Image.fromarray(tex[..., :3]).resize((ws, hs), Image.Resampling.BOX), np.float32)
    fm = np.asarray(Image.fromarray(face_mask.astype(np.uint8) * 255).resize((ws, hs), Image.Resampling.NEAREST)) > 127
    depth = distance_transform_edt(fm)
    band = ((depth > skip_px / ds) & (depth <= band_px / ds)).astype(np.float32)
    sig = max(smooth_px / ds, 1.0)
    den = gaussian_filter(band, sig)
    mean = np.stack([gaussian_filter(small[..., c] * band, sig) for c in range(3)], -1) / np.maximum(den, 1e-6)[..., None]
    _, (iy, ix) = distance_transform_edt(band <= 0, return_indices=True)
    base_s = mean[iy, ix]
    base = np.stack([np.asarray(Image.fromarray(base_s[..., c]).resize((w, h), Image.Resampling.BILINEAR)) for c in range(3)], -1)
    lum = (0.299 * base[..., 0] + 0.587 * base[..., 1] + 0.114 * base[..., 2])[..., None]
    base = (lum + (base - lum) * (1.0 - desat)) * lift
    out = tex.copy()
    ys, xs = np.nonzero(rim_mask)
    if len(ys) == 0:
        return out
    col = base[ys, xs]
    # (2) grain: face high-pass mirrored across the outline (crop around the rim keeps the EDT small)
    if grain > 0:
        pad = band_px + 4
        y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
        fmc = face_mask[y0:y1, x0:x1]
        g = 0.299 * rgb[y0:y1, x0:x1, 0] + 0.587 * rgb[y0:y1, x0:x1, 1] + 0.114 * rgb[y0:y1, x0:x1, 2]
        wf = gaussian_filter(fmc.astype(np.float32), 3.0)
        hp = (g - gaussian_filter(g * fmc, 3.0) / np.maximum(wf, 1e-6)) * fmc
        # keep fine scratches only: engraved lines / stains near the outline would be mirrored onto
        # the wall as a copy of the border pattern (comb: zig-zag engraving along the edge)
        hp *= gaussian_filter(np.abs(hp), 4.0) < line_energy
        _, (qy, qx) = distance_transform_edt(~fmc, return_indices=True)
        py, px = ys - y0, xs - x0
        qy, qx = qy[py, px], qx[py, px]
        dy, dx = (qy - py).astype(np.float32), (qx - px).astype(np.float32)
        nrm = np.maximum(np.hypot(dy, dx), 1e-6)
        my = np.clip(np.round(qy + dy + dy / nrm * skip_px), 0, y1 - y0 - 1).astype(int)
        mx = np.clip(np.round(qx + dx + dx / nrm * skip_px), 0, x1 - x0 - 1).astype(int)
        col = col + grain * np.clip(hp[my, mx] * fmc[my, mx], -grain_clip, grain_clip)[:, None]
    out[ys, xs, :3] = np.clip(col, 0, 255).astype(np.uint8)
    return out


def recolor_rim(
    tex: np.ndarray, VT: np.ndarray, FV: np.ndarray, FT: np.ndarray, n: int,
    dist_thresh: float = 55.0, seed: int = 0, mode: str = "perimeter",
    clean: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Make the rim (edge wall) colour consistent.

    mode="perimeter": every rim texel takes the colour of the nearest face texel just inside the
    outline (the paper border seen on the faces), so all edges match and local stains carry over.
    mode="bleed": same, but on the faces only off-colour texels (white table, black markers) close to
    the outline are replaced, so lace, hems and stitches at the edge stay (fans, coloured cloth).
    mode="metal": smooth perimeter base colour + mirrored face grain (bare metal plates, see
    `_metal_rim_fill`); "perimeter" streaks read as plastic on a comb.
    mode="outliers": only rim texels far from the rim's dominant colour are repainted with it.
    `clean`: overrides for `clean_outline_bleed` (multiface.thin_rim_clean). The defaults clean an
    80 px band of grey texels (paper on a white table); grey metal with 1 mm comb teeth needs ~4 px.
    """
    h, w = tex.shape[:2]
    rim = rim_faces(FV, n)
    face_mask = raster_faces(VT, FT, ~rim, w, h)
    rim_mask = raster_faces(VT, FT, rim, w, h)
    # include gutter, never the faces; "metal" paints a wider margin: the web GLB bake samples a few
    # texels past the rim strip, and the streaky Metashape padding there showed as a saw-tooth on the wall
    rim_mask = binary_dilation(rim_mask, iterations=12 if mode == "metal" else 3) & ~face_mask
    if mode in ("perimeter", "bleed", "metal"):
        base = {"max_sat": 0.10, "edge_px": 6, "hue_dist": 0.12} if mode == "bleed" else {}
        fill = _metal_rim_fill if mode == "metal" else _perimeter_fill
        out = fill(tex, face_mask, rim_mask, clean={**base, **(clean or {})})
        cols = out[..., :3][rim_mask].astype(np.float32)
        return out, {
            "mode": mode,
            "rim_texels": int(rim_mask.sum()),
            "repainted_texels": int(rim_mask.sum()),
            "dominant_rgb": np.median(cols, 0).round(1).tolist(),
        }
    rgb = tex[..., :3].astype(np.float32)
    cols = rgb[rim_mask]
    dom = np.median(cols, 0)
    dist = np.linalg.norm(cols - dom, axis=1)
    good = dist <= dist_thresh
    bad_mask = np.zeros(rim_mask.shape, bool)
    bad_mask[rim_mask] = ~good
    # close small gaps so a bad edge is repainted as one run
    bad_mask = binary_dilation(bad_mask, iterations=2) & rim_mask
    nb = int(bad_mask.sum())
    if nb == 0 or good.sum() < 50:
        return tex, {"rim_texels": int(rim_mask.sum()), "repainted_texels": 0, "dominant_rgb": dom.round(1).tolist()}
    rng = np.random.default_rng(seed)
    good_cols = cols[good]
    fill = np.zeros_like(rgb)
    ys, xs = np.nonzero(bad_mask)
    fill[ys, xs] = good_cols[rng.integers(0, len(good_cols), nb)]
    wgt = gaussian_filter(bad_mask.astype(np.float32), 2.5)
    fill_s = np.stack([gaussian_filter(fill[..., c], 2.5) for c in range(3)], -1) / np.maximum(wgt, 1e-6)[..., None]
    out = tex.copy()
    out[..., :3][bad_mask] = np.clip(fill_s[bad_mask], 0, 255).astype(np.uint8)
    return out, {
        "rim_texels": int(rim_mask.sum()),
        "repainted_texels": nb,
        "repainted_ratio": round(nb / max(1, int(rim_mask.sum())), 4),
        "dominant_rgb": dom.round(1).tolist(),
    }


def recolor_rim_file(obj_path: Path, png_path: Path, mode: str = "perimeter",
                     clean: dict[str, Any] | None = None) -> dict[str, Any]:
    """Recolour the rim of one texture page in place (pipeline hook). Skips non-sheet OBJs."""
    _, V, VT, FV, FT = read_obj(Path(obj_path))
    if not sheet_pairs_ok(V):
        return {"applied": False, "reason": "not an analytical thin sheet"}
    tex = np.asarray(Image.open(png_path).convert("RGBA"))
    if FT.min() < 0:
        return {"applied": False, "reason": "OBJ without UVs"}
    new, info = recolor_rim(tex, VT, FV, FT, len(V) // 2, mode=mode, clean=clean)
    Image.fromarray(new, "RGBA").save(png_path)
    return {"applied": True, **info}


def sheet_info(obj_path: Path) -> dict[str, Any]:
    """Current body / edge thickness of an analytical thin-sheet OBJ (for the Panel)."""
    _, V, _VT, FV, _FT = read_obj(Path(obj_path))
    if not sheet_pairs_ok(V):
        return {"is_sheet": False}
    n = len(V) // 2
    t = V[:n, 2] - V[n:, 2]
    b = np.unique(FV[rim_faces(FV, n)])
    b = b[b < n]
    if len(b) >= 3:
        from scipy.spatial import cKDTree

        d, _ = cKDTree(V[b, :2]).query(V[:n, :2])
        body = float(np.median(t[d >= np.percentile(d, 75)]))  # well away from the (rolled / hemmed) edge
        edge = float(np.median(t[b]))
    else:
        body = edge = float(np.median(t))
    return {"is_sheet": True, "thickness_mm": round(body, 3), "edge_mm": round(edge, 3),
            "edge_ratio": round(edge / body, 3) if body > 0 else 1.0}


def _rim_already_done(out_dir: Path) -> bool:
    """The rim colour pass cleans a band along the outline; running it twice eats further into the faces."""
    rep = out_dir / "work" / "thin_sheet_fix.json"
    try:
        if rep.is_file() and json.loads(rep.read_text(encoding="utf-8")).get("rim"):
            return True
    except (OSError, ValueError):
        pass
    cfg = out_dir / "ui_run_config.yaml"
    try:
        import yaml

        mf = (yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}).get("multiface", {}) or {}
        return str(mf.get("thin_rim_mode", "")).lower() in ("perimeter", "bleed", "metal", "outliers")
    except Exception:
        return False


def fix_output_dir(out_dir: Path, thickness_mm: float | None = 0.3, rim: bool | str = True,
                   reexport: bool = True, logger: logging.Logger | None = None,
                   edge_round_mm: float = 0.0, edge_ratio: float = 0.3) -> dict[str, Any]:
    from core.blender_polish import build_polish_workspace, discover_artifact_bundle, reexport_from_polish

    log = logger or logging.getLogger("thin_sheet_fix")
    out_dir = Path(out_dir).resolve()
    b = discover_artifact_bundle(out_dir)
    obj, png = Path(b["master_obj"]), Path(b["master_png"])
    bak = out_dir / "work" / "backup_before_thin_fix"
    bak.mkdir(parents=True, exist_ok=True)
    stl_out = next(iter(sorted(out_dir.glob("*_reconstructed.stl"))), None)
    for p in [obj, png, stl_out, *out_dir.glob("*_textured.glb")]:
        if p and p.is_file() and not (bak / p.name).is_file():
            shutil.copy2(p, bak / p.name)

    lines, V, VT, FV, FT = read_obj(obj)
    n = len(V) // 2
    prev: dict[str, Any] = {}
    try:
        prev = json.loads((out_dir / "work" / "thin_sheet_fix.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if rim == "auto":
        rim = not _rim_already_done(out_dir)
        if not rim:
            log.info("Rim colour already applied earlier: skipped (it would eat further into the faces)")
    rep: dict[str, Any] = {"obj": str(obj)}
    if not rim and prev.get("rim"):
        rep["rim"] = prev["rim"]
    if thickness_mm is not None or edge_round_mm > 0:
        old_t = float(np.median(V[:n, 2] - V[n:, 2]))
        if thickness_mm is not None:
            V = set_thickness(V, float(thickness_mm))
            rep.update(thickness_before_mm=round(old_t, 4), thickness_after_mm=float(thickness_mm))
            log.info("Sheet thickness %.3f -> %.3f mm", old_t, thickness_mm)
        if edge_round_mm > 0:
            V, rep["edge_round"] = round_edges(V, FV, edge_round_mm, edge_ratio)
            log.info("Soft edge: %s", rep["edge_round"])
        write_obj_vertices(lines, V, obj)
        if stl_out is not None:
            import trimesh

            trimesh.Trimesh(vertices=V, faces=FV, process=False).export(str(stl_out))
    if rim:
        tex = np.asarray(Image.open(png).convert("RGBA"))
        new, info = recolor_rim(tex, VT, FV, FT, n)
        Image.fromarray(new, "RGBA").save(png)
        rep["rim"] = info
        log.info("Rim recolour: %s", info)
    if reexport:
        edit = out_dir / "work" / "polish" / f"{b['artifact_id']}_edit_8k.png"
        edit.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png, edit)
        rep["reexport"] = {k: v for k, v in reexport_from_polish(out_dir, logger=log).items() if k != "web_glb_info"}
        build_polish_workspace(out_dir, overwrite_edit_canvas=True, logger=log)
    (out_dir / "work" / "thin_sheet_fix.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("output_dir")
    ap.add_argument("--thickness", type=float, default=0.3, help="sheet thickness in mm (<=0: keep)")
    ap.add_argument("--edge-round", type=float, default=0.0,
                    help="soft rolled edge: thin the sheet within this many mm of the outline (cloth: 1.5)")
    ap.add_argument("--edge-ratio", type=float, default=0.3, help="thickness at the outline / full thickness")
    ap.add_argument("--rim", choices=["auto", "on", "off"], default="auto",
                    help="recolour the edge wall (auto: only if not done before)")
    ap.add_argument("--no-rim", action="store_true", help="same as --rim off")
    ap.add_argument("--no-reexport", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rim: bool | str = False if a.no_rim or a.rim == "off" else (True if a.rim == "on" else "auto")
    rep = fix_output_dir(Path(a.output_dir), a.thickness if a.thickness > 0 else None,
                         rim=rim, reexport=not a.no_reexport,
                         edge_round_mm=a.edge_round, edge_ratio=a.edge_ratio)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
