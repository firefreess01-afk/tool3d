"""thin-2sided: sharp-camera selection + front/back pattern synchronisation.

Two problems this module addresses on 2-sided embroidered cloth scanned as one STL:

1. Blur. Every aligned photo of a pose is offered to Metashape's buildTexture. Oblique
   views (45-70 deg) and soft near-nadir frames feed the low-frequency mosaic layer and
   lower the texture's detail. `select_sharp_texture_cameras` scores each near-nadir photo
   by its detail measured on the same cloth area (ortho domain), so a "sharp" texture pass
   can use only the crisp frames. The normal pass with all cameras is still used for the
   rim and any texel the sharp pass did not reach.

2. Pattern mismatch between faces. Each face is registered to the STL from its own photo
   outline only, so the interior of the cloth (which shifts when the cloth is flipped) can
   be off by 0.5-3 mm. Stitches go through the fabric, so the front and back patterns must
   coincide in STL space. `sync_two_sided_patterns` renders each face's best photo onto a
   common STL plane grid, measures the dense in-plane offset between the two patterns and
   moves each face's projection mesh half way, so both meet in the middle.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import RBFInterpolator

from core.silhouette_qa import decompose_rigid_camera_in_stl, project_points_metashape

Image.MAX_IMAGE_PIXELS = None


# ---------------------------------------------------------------------------
# Plane frame / height field / ortho rendering
# ---------------------------------------------------------------------------
class PlaneGrid:
    """Shared in-plane grid over a thin sheet (STL mm space)."""

    def __init__(self, verts: np.ndarray, thin_axis: np.ndarray, res_px_per_mm: float = 6.0, cell_mm: float = 1.0):
        verts = np.asarray(verts, dtype=np.float64)
        n = np.asarray(thin_axis, dtype=np.float64)
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        self.pivot = verts.mean(axis=0)
        rel = verts[:: max(1, len(verts) // 200000)] - self.pivot
        rel_p = rel - np.outer(rel @ n, n)
        _, _, vt = np.linalg.svd(rel_p, full_matrices=False)
        e1 = vt[0] - (vt[0] @ n) * n
        e1 /= np.linalg.norm(e1)
        self.e1, self.e2, self.n = e1, np.cross(n, e1), n
        uv = self.to_uv(verts)
        self.lo = uv.min(axis=0) - 2.0
        self.hi = uv.max(axis=0) + 2.0
        self.res = float(res_px_per_mm)
        self.cell = float(cell_mm)
        self.W = int(np.ceil((self.hi[0] - self.lo[0]) * self.res))
        self.H = int(np.ceil((self.hi[1] - self.lo[1]) * self.res))

    def to_uv(self, pts: np.ndarray) -> np.ndarray:
        rel = np.asarray(pts, dtype=np.float64) - self.pivot
        return np.stack([rel @ self.e1, rel @ self.e2], axis=1)

    def height(self, pts: np.ndarray) -> np.ndarray:
        return (np.asarray(pts, dtype=np.float64) - self.pivot) @ self.n

    def grid_uv(self) -> tuple[np.ndarray, np.ndarray]:
        gx = self.lo[0] + (np.arange(self.W) + 0.5) / self.res
        gy = self.lo[1] + (np.arange(self.H) + 0.5) / self.res
        return np.meshgrid(gx, gy)  # (H, W) each

    def inplane_offset_field(self, base: np.ndarray, moved: np.ndarray) -> np.ndarray:
        """(H, W, 2) in-plane displacement `moved - base` (same vertex order) on the fine grid."""
        uv = self.to_uv(base)
        d = self.to_uv(moved) - uv
        cw = int(np.ceil((self.hi[0] - self.lo[0]) / self.cell))
        ch = int(np.ceil((self.hi[1] - self.lo[1]) / self.cell))
        ix = np.clip(((uv[:, 0] - self.lo[0]) / self.cell).astype(np.int64), 0, cw - 1)
        iy = np.clip(((uv[:, 1] - self.lo[1]) / self.cell).astype(np.int64), 0, ch - 1)
        cnt = np.zeros((ch, cw))
        np.add.at(cnt, (iy, ix), 1.0)
        GX, GY = self.grid_uv()
        cx = (GX - self.lo[0]) / self.cell - 0.5
        cy = (GY - self.lo[1]) / self.cell - 0.5
        out = np.zeros((self.H, self.W, 2))
        if not np.any(cnt > 0):
            return out
        _, idx = ndimage.distance_transform_edt(cnt == 0, return_indices=True)
        for k in range(2):
            acc = np.zeros((ch, cw))
            np.add.at(acc, (iy, ix), d[:, k])
            mean = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), 0.0)
            mean = ndimage.gaussian_filter(mean[idx[0], idx[1]], 1.0)
            out[..., k] = ndimage.map_coordinates(mean, [cy, cx], order=1, mode="nearest")
        return out

    def side_height_field(self, verts: np.ndarray, side: float) -> tuple[np.ndarray, np.ndarray]:
        """Surface height (along n) of the face looking to `side` (+1/-1) on the fine grid + support mask."""
        uv = self.to_uv(verts)
        h = self.height(verts) * side
        cw = int(np.ceil((self.hi[0] - self.lo[0]) / self.cell))
        ch = int(np.ceil((self.hi[1] - self.lo[1]) / self.cell))
        ix = np.clip(((uv[:, 0] - self.lo[0]) / self.cell).astype(np.int64), 0, cw - 1)
        iy = np.clip(((uv[:, 1] - self.lo[1]) / self.cell).astype(np.int64), 0, ch - 1)
        top = np.full((ch, cw), -np.inf)
        np.maximum.at(top, (iy, ix), h)
        occ = np.isfinite(top)
        occ = ndimage.binary_fill_holes(ndimage.binary_closing(occ, iterations=2))
        if not np.any(np.isfinite(top)):
            return np.zeros((self.H, self.W)), np.zeros((self.H, self.W), dtype=bool)
        _, idx = ndimage.distance_transform_edt(~np.isfinite(top), return_indices=True)
        filled = top[idx[0], idx[1]]
        filled = ndimage.gaussian_filter(filled, 1.0)
        GX, GY = self.grid_uv()
        cx = (GX - self.lo[0]) / self.cell - 0.5
        cy = (GY - self.lo[1]) / self.cell - 0.5
        hf = ndimage.map_coordinates(filled, [cy, cx], order=1, mode="nearest") * side
        sup = ndimage.map_coordinates(occ.astype(np.float32), [cy, cx], order=0, mode="constant") > 0.5
        return hf, sup


def _aligned_cameras(cams: dict[str, Any], T: np.ndarray) -> list[dict[str, Any]]:
    out = []
    sensors = cams.get("sensors", {})
    for c in cams.get("cameras", []):
        if not (c.get("aligned") and c.get("enabled") and c.get("transform_c2w") and c.get("photo_path")):
            continue
        sensor = sensors.get(str(c.get("sensor_key"))) or sensors.get(c.get("sensor_key"))
        if sensor is None or not Path(c["photo_path"]).exists():
            continue
        M = np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)
        R_c, c_stl = decompose_rigid_camera_in_stl(M, T)
        out.append({"cam": c, "label": c["label"], "sensor": sensor, "R_c": R_c, "c_stl": c_stl})
    return out


def _load_gray(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float32)


def render_ortho(
    view: dict[str, Any],
    grid: PlaneGrid,
    height: np.ndarray,
    region: np.ndarray,
    offset_uv: np.ndarray | None = None,
    gray: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample one photo onto the plane grid (grey). `offset_uv` (H, W, 2) moves sample points in-plane."""
    GX, GY = grid.grid_uv()
    if offset_uv is not None:
        GX = GX + offset_uv[..., 0]
        GY = GY + offset_uv[..., 1]
    sel = np.nonzero(region.ravel())[0]
    P = (
        grid.pivot
        + GX.ravel()[sel, None] * grid.e1
        + GY.ravel()[sel, None] * grid.e2
        + height.ravel()[sel, None] * grid.n
    )
    u, v, front = project_points_metashape(P, view["R_c"], view["c_stl"], view["sensor"])
    img = gray if gray is not None else _load_gray(view["cam"]["photo_path"])
    out = np.zeros(grid.H * grid.W, dtype=np.float32)
    ok = np.zeros(grid.H * grid.W, dtype=bool)
    fsel = sel[front]
    inside = (u > 1) & (u < img.shape[1] - 2) & (v > 1) & (v < img.shape[0] - 2)
    out[fsel[inside]] = ndimage.map_coordinates(img, [v[inside], u[inside]], order=1)
    ok[fsel[inside]] = True
    return out.reshape(grid.H, grid.W), ok.reshape(grid.H, grid.W)


def _detail(img: np.ndarray, ok: np.ndarray) -> float:
    lap = np.abs(ndimage.laplace(ndimage.gaussian_filter(img, 0.5)))
    okk = ndimage.binary_erosion(ok, iterations=3)
    return float(lap[okk].mean()) if np.any(okk) else 0.0


# ---------------------------------------------------------------------------
# 1. Sharp camera selection
# ---------------------------------------------------------------------------
def score_texture_cameras(
    verts: np.ndarray,
    cameras_json_path: Path,
    T_ms_to_stl: np.ndarray,
    thin_axis: np.ndarray,
    min_cos: float = 0.85,
    res_px_per_mm: float = 6.0,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Detail score of every near-nadir photo of one face, measured on the same inner cloth area."""
    cams = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    views = _aligned_cameras(cams, np.asarray(T_ms_to_stl, dtype=np.float64))
    grid = PlaneGrid(verts, thin_axis, res_px_per_mm=res_px_per_mm)
    if not views:
        return {"scores": [], "side": 1.0}
    rel_c = [float((v["c_stl"] - grid.pivot) @ grid.n) for v in views]
    side = 1.0 if np.median(rel_c) >= 0 else -1.0
    height, sup = grid.side_height_field(verts, side)
    # Inner ~70% of the cloth (rim and hem shadows excluded); every score uses the same pixels
    inner = ndimage.binary_erosion(sup, iterations=int(round(0.15 * min(grid.W, grid.H))))
    if inner.sum() < 1000:
        inner = ndimage.binary_erosion(sup, iterations=int(4 * grid.res))
    scores = []
    for v in views:
        cos = float(-(v["R_c"][:, 2] @ grid.n) * side)  # camera looks along R_c[:,2] toward the face
        if cos < min_cos:
            continue
        img, ok = render_ortho(v, grid, height, inner)
        if ok.sum() < 0.95 * inner.sum():
            continue
        scores.append({"label": v["label"], "cos": round(cos, 4), "detail": round(_detail(img, ok & inner), 4)})
    scores.sort(key=lambda s: -s["detail"])
    return {"scores": scores, "side": side}


def select_sharp_texture_cameras(
    scores: list[dict[str, Any]],
    keep_ratio: float = 0.65,
    min_keep: int = 6,
    min_cos: float = 0.9,
) -> list[str]:
    """Labels of the crisp near-nadir frames (>= keep_ratio x best detail); [] if too few."""
    nadir = [s for s in scores if s["cos"] >= min_cos]
    if not nadir:
        return []
    best = max(s["detail"] for s in nadir)
    keep = [s["label"] for s in nadir if s["detail"] >= keep_ratio * best]
    if len(keep) < min_keep:
        extra = [s["label"] for s in sorted(nadir, key=lambda s: -s["detail"]) if s["label"] not in keep]
        keep += extra[: min_keep - len(keep)]
    return keep if len(keep) >= min_keep else []


def closeup_texture_cameras(
    verts: np.ndarray,
    cameras_json_path: Path,
    T_ms_to_stl: np.ndarray,
    thin_axis: np.ndarray,
    kept: list[str],
    min_zoom: float = 1.25,
    min_cos: float = 0.9,
    min_cover: float = 0.04,
    res_px_per_mm: float = 6.0,
) -> list[dict[str, Any]]:
    """Near-nadir photos taken closer than the kept frames that show only part of the sheet.

    `score_texture_cameras` wants the whole cloth in the frame, so the operator's close-ups of the
    embroidery (9172D-2105: 28.8 px/mm against 7.4) never reached the texture. One is taken when it
    is at least as detailed as the best kept frame over the area it shows.
    """
    cams = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    views = _aligned_cameras(cams, np.asarray(T_ms_to_stl, dtype=np.float64))
    full = [v for v in views if v["label"] in set(kept)]
    if not full:
        return []
    grid = PlaneGrid(verts, thin_axis, res_px_per_mm=res_px_per_mm)
    side = 1.0 if np.median([float((v["c_stl"] - grid.pivot) @ grid.n) for v in views]) >= 0 else -1.0

    def zoom(v: dict[str, Any]) -> float:
        return float(v["sensor"]["f"]) / max(abs(float((v["c_stl"] - grid.pivot) @ grid.n)), 1e-6)

    base_zoom = float(np.median([zoom(v) for v in full]))
    height, sup = grid.side_height_field(verts, side)
    inner = ndimage.binary_erosion(sup, iterations=int(round(4 * grid.res)))
    best = render_ortho(next(v for v in full if v["label"] == kept[0]), grid, height, inner)
    out = []
    for v in views:
        cos = float(-(v["R_c"][:, 2] @ grid.n) * side)
        if v["label"] in set(kept) or cos < min_cos or zoom(v) < min_zoom * base_zoom:
            continue
        img, ok = render_ortho(v, grid, height, inner)
        cover = float(ok.sum()) / max(float(inner.sum()), 1.0)
        both = ok & best[1]
        if cover < min_cover or not both.any():
            continue
        d, d0 = _detail(img, both), _detail(best[0], both)
        if d >= d0:
            out.append({"label": v["label"], "zoom": round(zoom(v), 1), "base_zoom": round(base_zoom, 1),
                        "cover": round(cover, 3), "detail": round(d, 2), "detail_best_full": round(d0, 2)})
    return sorted(out, key=lambda r: -r["zoom"])


# ---------------------------------------------------------------------------
# 2. Front/back pattern offset field
# ---------------------------------------------------------------------------
def _edge_map(img: np.ndarray) -> np.ndarray:
    g = ndimage.gaussian_filter(img, 1.0)
    gm = np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1))
    gm = gm - ndimage.gaussian_filter(gm, 8)
    return gm / (ndimage.gaussian_filter(np.abs(gm), 16) + 1e-3)


def estimate_offset_field(
    A: np.ndarray,
    B: np.ndarray,
    valid: np.ndarray,
    res_px_per_mm: float,
    tile_mm: float = 20.0,
    step_mm: float = 10.0,
    search_mm: float = 4.0,
    min_conf: float = 0.3,
    min_texture_std: float = 8.0,
) -> np.ndarray:
    """Tiles where B(p) ~ A(p + d). Returns rows (y_px, x_px, dx_mm, dy_mm, conf)."""
    Ea, Eb = _edge_map(A), _edge_map(B)
    H, W = A.shape
    T = int(round(tile_mm * res_px_per_mm))
    R = int(round(search_mm * res_px_per_mm))
    st = max(1, int(round(step_mm * res_px_per_mm)))
    rows = []
    for y in range(R, H - T - R, st):
        for x in range(R, W - T - R, st):
            if not valid[y - R : y + T + R, x - R : x + T + R].all():
                continue
            if B[y : y + T, x : x + T].std() < min_texture_std:
                continue
            b = Eb[y : y + T, x : x + T]
            a = Ea[y - R : y + T + R, x - R : x + T + R]
            b0 = b - b.mean()
            pa = np.zeros_like(a)
            pa[:T, :T] = b0
            c = np.real(np.fft.ifft2(np.fft.fft2(a - a.mean()) * np.conj(np.fft.fft2(pa))))[: 2 * R + 1, : 2 * R + 1]
            ky, kx = np.unravel_index(int(np.argmax(c)), c.shape)
            ac = a[ky : ky + T, kx : kx + T]
            denom = np.sqrt(float((b0**2).sum()) * float(((ac - ac.mean()) ** 2).sum())) + 1e-9
            conf = float(c[ky, kx]) / denom
            if conf < min_conf or ky in (0, 2 * R) or kx in (0, 2 * R):
                continue
            # sub-pixel parabola
            def _sub(cm, c0, cp):
                d = cm - 2 * c0 + cp
                return 0.0 if abs(d) < 1e-12 else 0.5 * (cm - cp) / d
            sy = _sub(c[ky - 1, kx], c[ky, kx], c[ky + 1, kx])
            sx = _sub(c[ky, kx - 1], c[ky, kx], c[ky, kx + 1])
            rows.append((y + T / 2.0, x + T / 2.0, (kx + sx - R) / res_px_per_mm, (ky + sy - R) / res_px_per_mm, conf))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 5)


def _reject_outliers(rows: np.ndarray, res: float, radius_mm: float = 25.0, tol_mm: float = 0.8) -> np.ndarray:
    if len(rows) < 5:
        return rows
    from scipy.spatial import cKDTree

    pts = rows[:, :2] / res
    tree = cKDTree(pts)
    keep = np.ones(len(rows), dtype=bool)
    for i, nb in enumerate(tree.query_ball_point(pts, r=radius_mm)):
        nb = [j for j in nb if j != i]
        if len(nb) < 3:
            continue
        med = np.median(rows[nb, 2:4], axis=0)
        if np.hypot(*(rows[i, 2:4] - med)) > tol_mm:
            keep[i] = False
    return rows[keep]


def _stats(rows: np.ndarray) -> dict[str, float]:
    if len(rows) == 0:
        return {"tiles": 0}
    m = np.hypot(rows[:, 2], rows[:, 3])
    return {
        "tiles": int(len(rows)),
        "median_mm": round(float(np.median(m)), 3),
        "p90_mm": round(float(np.percentile(m, 90)), 3),
        "max_mm": round(float(m.max()), 3),
    }


def sync_two_sided_patterns(
    verts_a: np.ndarray,
    verts_b: np.ndarray,
    cameras_a: Path,
    cameras_b: Path,
    T_a: np.ndarray,
    T_b: np.ndarray,
    thin_axis: np.ndarray,
    best_a: str | None = None,
    best_b: str | None = None,
    res_px_per_mm: float = 6.0,
    max_offset_mm: float = 4.0,
    min_tiles: int = 25,
    min_gain: float = 0.25,
    base_verts: np.ndarray | None = None,
    logger: logging.Logger | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    """Move both faces' projection meshes half way so front and back patterns coincide in STL space.

    `verts_a`/`verts_b` are the faces' projection meshes (same vertex order as `base_verts`, the
    final master geometry). The final texture of face k at master point p is the photo seen at
    the projection-mesh point of p, so patterns are compared in master space: each face's photo
    is sampled at `p + (verts_k - base)(p)`.
    """
    log = logger or logging.getLogger(__name__)
    base = np.asarray(verts_a if base_verts is None else base_verts, dtype=np.float64)
    grid = PlaneGrid(base, thin_axis, res_px_per_mm=res_px_per_mm)

    def _pick(cams_path: Path, T: np.ndarray, want: str | None) -> tuple[dict[str, Any] | None, float]:
        views = _aligned_cameras(json.loads(Path(cams_path).read_text(encoding="utf-8")), np.asarray(T, dtype=np.float64))
        if not views:
            return None, 1.0
        side = 1.0 if np.median([float((v["c_stl"] - grid.pivot) @ grid.n) for v in views]) >= 0 else -1.0
        if want:
            for v in views:
                if v["label"] == want:
                    return v, side
        views.sort(key=lambda v: float((v["R_c"][:, 2] @ grid.n) * side))  # most nadir first
        return views[0], side

    va, side_a = _pick(cameras_a, T_a, best_a)
    vb, side_b = _pick(cameras_b, T_b, best_b)
    if va is None or vb is None or side_a == side_b:
        return None, None, {"applied": False, "reason": "no_views_or_same_side"}
    ha, sup_a = grid.side_height_field(base, side_a)
    hb, sup_b = grid.side_height_field(base, side_b)
    region = ndimage.binary_erosion(sup_a & sup_b, iterations=int(round(6 * grid.res)))
    if region.sum() < 10000:
        return None, None, {"applied": False, "reason": "small_overlap"}
    off_a = grid.inplane_offset_field(base, verts_a)
    off_b = grid.inplane_offset_field(base, verts_b)

    gray_a = _load_gray(va["cam"]["photo_path"])
    gray_b = _load_gray(vb["cam"]["photo_path"])
    A, ok_a = render_ortho(va, grid, ha, region, offset_uv=off_a, gray=gray_a)
    B, ok_b = render_ortho(vb, grid, hb, region, offset_uv=off_b, gray=gray_b)
    valid = ok_a & ok_b & region
    rows = _reject_outliers(estimate_offset_field(A, B, valid, grid.res), grid.res)
    before = _stats(rows)
    info: dict[str, Any] = {"camera_a": va["label"], "camera_b": vb["label"], "before": before}
    if len(rows) < min_tiles:
        info.update(applied=False, reason="too_few_confident_tiles")
        log.info("Two-sided pattern sync: skipped (%d confident tiles)", len(rows))
        return None, None, info

    # Smooth in-plane offset field d(p): B(p) ~ A(p + d)
    ctr_uv = np.stack([grid.lo[0] + rows[:, 1] / grid.res, grid.lo[1] + rows[:, 0] / grid.res], axis=1)
    rbf = RBFInterpolator(ctr_uv, rows[:, 2:4], kernel="thin_plate_spline", smoothing=float(len(rows)) * 0.5, degree=1)

    def _eval(uv: np.ndarray) -> np.ndarray:
        out = np.empty((len(uv), 2))
        for s in range(0, len(uv), 200000):
            out[s : s + 200000] = rbf(uv[s : s + 200000])
        mag = np.hypot(out[:, 0], out[:, 1])
        f = np.minimum(1.0, max_offset_mm / np.maximum(mag, 1e-9))
        return out * f[:, None]

    # Verify on the grid: A sampled at p + d/2, B at p - d/2
    GX, GY = grid.grid_uv()
    d_grid = np.zeros((grid.H, grid.W, 2))
    sel = np.nonzero(region.ravel())[0]
    d_grid.reshape(-1, 2)[sel] = _eval(np.stack([GX.ravel()[sel], GY.ravel()[sel]], axis=1))
    A2, ok_a2 = render_ortho(va, grid, ha, region, offset_uv=off_a + 0.5 * d_grid, gray=gray_a)
    B2, ok_b2 = render_ortho(vb, grid, hb, region, offset_uv=off_b - 0.5 * d_grid, gray=gray_b)
    rows2 = _reject_outliers(estimate_offset_field(A2, B2, ok_a2 & ok_b2 & region, grid.res), grid.res)
    after = _stats(rows2)
    info["after"] = after
    info["field_median_mm"] = round(float(np.median(np.hypot(rows[:, 2], rows[:, 3]))), 3)
    gain_ok = (
        after.get("tiles", 0) >= min_tiles
        and after["median_mm"] <= (1.0 - min_gain) * before["median_mm"]
        and after["p90_mm"] <= before["p90_mm"]
    )
    if not gain_ok:
        info.update(applied=False, reason="no_verified_gain")
        log.info(
            "Two-sided pattern sync: front/back offset med %.2f -> %.2f mm (p90 %.2f -> %.2f) | rejected",
            before["median_mm"], after.get("median_mm", float("nan")), before["p90_mm"], after.get("p90_mm", float("nan")),
        )
        return None, None, info

    d_base = _eval(grid.to_uv(base)) * 0.5  # field lives in master space

    def _apply(verts: np.ndarray, sign: float) -> np.ndarray:
        d = d_base * sign
        return verts + d[:, :1] * grid.e1 + d[:, 1:] * grid.e2

    info["applied"] = True
    log.info(
        "Two-sided pattern sync: front/back offset med %.2f -> %.2f mm (p90 %.2f -> %.2f, %d tiles) | applied",
        before["median_mm"], after["median_mm"], before["p90_mm"], after["p90_mm"], before["tiles"],
    )
    return _apply(verts_a, +1.0), _apply(verts_b, -1.0), info


# ---------------------------------------------------------------------------
# 3. Back-face 0/90/180/270 orientation check by through-fabric pattern NCC
# ---------------------------------------------------------------------------
def _fft_peak_ncc(ea: np.ndarray, eb: np.ndarray, mask: np.ndarray, max_shift_px: int) -> float:
    """Peak normalized cross-correlation between edge maps `ea` and `eb` within +/- max_shift_px."""
    m = mask.astype(np.float32)
    if float(m.sum()) < 400.0:
        return 0.0
    a = np.where(mask, ea, 0.0).astype(np.float32)
    b = np.where(mask, eb, 0.0).astype(np.float32)
    # Zero-mean over valid region
    a = np.where(mask, a - float(a[mask].mean()), 0.0)
    b = np.where(mask, b - float(b[mask].mean()), 0.0)
    na = float(np.sqrt(np.sum(a * a)))
    nb = float(np.sqrt(np.sum(b * b)))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    H, W = a.shape
    fh = 1 << int(np.ceil(np.log2(max(2, H + 2 * max_shift_px))))
    fw = 1 << int(np.ceil(np.log2(max(2, W + 2 * max_shift_px))))
    cc = np.fft.irfft2(np.fft.rfft2(a, (fh, fw)) * np.conj(np.fft.rfft2(b, (fh, fw))), (fh, fw))
    r = max(1, int(max_shift_px))
    # Gather circular shift window [-r..+r] in both axes
    ys = np.concatenate([np.arange(fh - r, fh), np.arange(0, r + 1)])
    xs = np.concatenate([np.arange(fw - r, fw), np.arange(0, r + 1)])
    win = cc[np.ix_(ys, xs)]
    return float(win.max() / (na * nb))


def _inplane_rotation_about_pivot(axis: np.ndarray, pivot: np.ndarray, deg: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    R = Rotation.from_rotvec(np.radians(float(deg)) * ax).as_matrix()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = pivot - R @ pivot
    return T


def _polish_inplane_4dof(
    stl_pts: np.ndarray,
    cameras_json_path: Path,
    T_init: np.ndarray,
    grid: PlaneGrid,
    max_views: int = 10,
) -> np.ndarray:
    """Fast local 4-DOF in-plane Powell refinement (scale, du, dv, dyaw) around `T_init`."""
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation
    from core.silhouette_qa import preload_camera_masks, score_transform_on_cached_masks, select_spread_cameras

    cam_data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    spread = select_spread_cameras(cam_data, max_views=max_views)
    if not spread:
        return T_init
    cached = preload_camera_masks(spread, cam_data.get("sensors", {}), render_scale=0.15)
    if not cached:
        return T_init
    pts_sub = stl_pts[:: max(1, len(stl_pts) // 20000)]

    def _make_T(params: np.ndarray) -> np.ndarray:
        ds, du, dv, dyaw = params
        R_y = Rotation.from_rotvec(np.radians(float(dyaw)) * grid.n).as_matrix()
        sc = 1.0 + float(ds)
        T_d = np.eye(4, dtype=np.float64)
        T_d[:3, :3] = sc * R_y
        T_d[:3, 3] = grid.pivot - sc * (R_y @ grid.pivot) + float(du) * grid.e1 + float(dv) * grid.e2
        return T_d @ T_init

    def _obj(params: np.ndarray) -> float:
        if abs(params[0]) > 0.08 or abs(params[1]) > 15.0 or abs(params[2]) > 15.0 or abs(params[3]) > 8.0:
            return 1.0
        iou, _ = score_transform_on_cached_masks(pts_sub, cached, _make_T(params), dilate_radius=1)
        return -float(iou)

    res = minimize(_obj, np.zeros(4), method="Powell", options={"maxfev": 140, "xtol": 1e-3, "ftol": 1e-4})
    return _make_T(res.x)


def verify_thin_back_orientation_by_pattern(
    stl_pts: np.ndarray,
    cameras_a: Path,
    T_a: np.ndarray,
    cameras_b: Path,
    T_b: np.ndarray,
    thin_axis: np.ndarray,
    res_px_per_mm: float = 1.5,
    min_ncc: float = 0.12,
    min_ncc_gain: float = 0.06,
    max_iou_drop: float = 0.04,
    refine_on_flip: bool = True,
    logger: logging.Logger | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect & fix 180 deg (or 90/270 deg on near-square sheets) back-face rotation errors.

    Silhouette registration alone cannot tell 0 deg from 180 deg on symmetric rectangular cloth
    (e.g. 9352D-2127, 9185D-2117). Because stitches pierce through the fabric, edge-magnitude
    correlation between face A and face B spikes strongly ONLY at the true orientation — even
    when front and back have different background thread colors.
    """
    from core.silhouette_qa import preload_camera_masks, score_transform_on_cached_masks, select_spread_cameras

    log = logger or logging.getLogger(__name__)
    pts = np.asarray(stl_pts, dtype=np.float64)
    T_a = np.asarray(T_a, dtype=np.float64)
    T_b = np.asarray(T_b, dtype=np.float64)
    grid = PlaneGrid(pts, thin_axis, res_px_per_mm=res_px_per_mm, cell_mm=2.0)

    def _most_nadir(cams_path: Path, T: np.ndarray) -> tuple[dict[str, Any] | None, float]:
        views = _aligned_cameras(json.loads(Path(cams_path).read_text(encoding="utf-8")), T)
        if not views:
            return None, 1.0
        side = 1.0 if np.median([float((v["c_stl"] - grid.pivot) @ grid.n) for v in views]) >= 0 else -1.0
        views.sort(key=lambda v: float((v["R_c"][:, 2] @ grid.n) * side))
        return views[0], side

    va, side_a = _most_nadir(cameras_a, T_a)
    vb0, side_b = _most_nadir(cameras_b, T_b)
    if va is None or vb0 is None or side_a == side_b:
        return T_b, {"applied": False, "reason": "no_views_or_same_side"}

    ha, sup_a = grid.side_height_field(pts, side_a)
    hb, sup_b = grid.side_height_field(pts, side_b)
    erode_px = max(3, int(round(0.08 * min(grid.W, grid.H))))
    region = ndimage.binary_erosion(sup_a & sup_b, iterations=erode_px)
    if int(region.sum()) < 400:
        region = ndimage.binary_erosion(sup_a & sup_b, iterations=2)
    if int(region.sum()) < 400:
        return T_b, {"applied": False, "reason": "small_overlap"}

    gray_a = _load_gray(va["cam"]["photo_path"])
    gray_b = _load_gray(vb0["cam"]["photo_path"])
    # Render the whole overlap, score only the inner region: rendering `region` itself left a black
    # frame around it whose edges matched at every rotation (9172D-2105: 0.48 / 0.49 / 0.52 / 0.49).
    overlap = sup_a & sup_b
    A, ok_a = render_ortho(va, grid, ha, overlap, gray=gray_a)
    Ea = ndimage.gaussian_filter(_edge_map(A), 2.0)

    # Candidate rotations: always 0 & 180; add 90 & 270 when nearly square (aspect < 1.25)
    ext_uv = grid.hi - grid.lo
    aspect = float(max(ext_uv) / max(min(ext_uv), 1e-6))
    cand_degs = [0, 90, 180, 270] if aspect < 1.25 else [0, 180]

    # Optional fast silhouette IoU guard on pose_2 masks so asymmetric cutouts are never wrongly rotated
    cached_b = []
    try:
        cam_b_data = json.loads(Path(cameras_b).read_text(encoding="utf-8"))
        spread_b = select_spread_cameras(cam_b_data, max_views=6)
        if spread_b:
            cached_b = preload_camera_masks(spread_b, cam_b_data.get("sensors", {}), render_scale=0.12)
    except Exception:
        cached_b = []
    pts_sub = pts[:: max(1, len(pts) // 15000)]

    max_shift_px = max(4, int(round(8.0 * grid.res)))  # allow +/- 8 mm pre-refine offset
    scores: list[dict[str, Any]] = []
    for deg in cand_degs:
        T_cand = _inplane_rotation_about_pivot(grid.n, grid.pivot, deg) @ T_b if deg else T_b.copy()
        vb, _ = _most_nadir(cameras_b, T_cand)
        if vb is None:
            continue
        B, ok_b = render_ortho(vb, grid, hb, overlap, gray=gray_b if vb["label"] == vb0["label"] else None)
        Eb = ndimage.gaussian_filter(_edge_map(B), 2.0)
        ncc = _fft_peak_ncc(Ea, Eb, ok_a & ok_b & region, max_shift_px=max_shift_px)
        iou = None
        if cached_b:
            iou_v, _ = score_transform_on_cached_masks(pts_sub, cached_b, T_cand, dilate_radius=1)
            iou = round(float(iou_v), 4)
        scores.append({"deg": deg, "ncc": round(float(ncc), 4), "iou": iou, "T": T_cand})

    s0 = next((s for s in scores if s["deg"] == 0), None)
    if s0 is None:
        return T_b, {"applied": False, "reason": "missing_base"}

    eligible = [
        s for s in scores
        if s["deg"] != 0
        and (s0["iou"] is None or s["iou"] is None or s["iou"] >= s0["iou"] - max_iou_drop)
    ]
    best_alt = max(eligible, key=lambda s: s["ncc"]) if eligible else None
    public_scores = [{k: v for k, v in s.items() if k != "T"} for s in scores]
    info: dict[str, Any] = {
        "applied": False,
        "aspect": round(aspect, 3),
        "chosen_deg": 0,
        "ncc_0": s0["ncc"],
        "candidates": public_scores,
    }
    clear = best_alt is not None and best_alt["ncc"] >= min_ncc and (best_alt["ncc"] - s0["ncc"]) >= min_ncc_gain
    if best_alt is not None and not clear:
        # small motif on plain cloth: weak peak, but nothing at the other rotations (true rotation
        # scored >= 1.8x the runner-up on 14 cloths, wrong ones 0.02-0.09 unless the motif repeats)
        others = max(s["ncc"] for s in scores if s is not best_alt)
        clear = best_alt["ncc"] >= 0.07 and best_alt["ncc"] >= 2.0 * max(others, 0.0) and best_alt["ncc"] - s0["ncc"] >= 0.04
    if clear:
        T_out = best_alt["T"]
        if refine_on_flip:
            T_out = _polish_inplane_4dof(pts, cameras_b, T_out, grid)
        info["applied"] = True
        info["chosen_deg"] = best_alt["deg"]
        info["ncc_best"] = best_alt["ncc"]
        log.info(
            "Thin-2sided pattern orientation check: rotated pose_2 by %d deg (NCC %.4f -> %.4f | aspect=%.2f)",
            best_alt["deg"], s0["ncc"], best_alt["ncc"], aspect,
        )
        return T_out, info

    log.info(
        "Thin-2sided pattern orientation check: kept 0 deg (NCC_0=%.4f, best_alt=%s)",
        s0["ncc"],
        f"{best_alt['deg']}deg:{best_alt['ncc']:.4f}" if best_alt else "none",
    )
    return T_b, info


def outline_iou(stl_pts: np.ndarray, cameras_json: Path, T: np.ndarray, max_views: int = 10, render_scale: float = 0.25) -> float:
    """Mean silhouette IoU of the scan against the masks of one pose."""
    from core.silhouette_qa import preload_camera_masks, score_transform_on_cached_masks, select_spread_cameras

    data = json.loads(Path(cameras_json).read_text(encoding="utf-8"))
    cached = preload_camera_masks(select_spread_cameras(data, max_views=max_views), data.get("sensors", {}), render_scale=render_scale)
    if not cached:
        return 0.0
    pts = np.asarray(stl_pts, dtype=np.float64)
    return float(score_transform_on_cached_masks(pts[:: max(1, len(pts) // 60000)], cached, T, dilate_radius=1)[0])


def turn_front_instead(
    stl_pts: np.ndarray,
    cameras_a: Path,
    T_a: np.ndarray,
    cameras_b: Path,
    T_b: np.ndarray,
    T_b_turned: np.ndarray,
    thin_axis: np.ndarray,
    deg: float,
    min_gain: float = 0.002,
) -> tuple[np.ndarray | None, dict[str, float]]:
    """The pattern check says the faces are `deg` apart, not which one is turned. Return a new pose_1
    transform when turning the front back (keeping `T_b`) fits the scanned outline better, else None."""
    grid = PlaneGrid(np.asarray(stl_pts, dtype=np.float64), thin_axis, res_px_per_mm=1.5, cell_mm=2.0)
    T_a2 = _inplane_rotation_about_pivot(grid.n, grid.pivot, -deg) @ np.asarray(T_a, dtype=np.float64)
    T_a2 = _polish_inplane_4dof(np.asarray(stl_pts, dtype=np.float64), cameras_a, T_a2, grid)
    back = 0.5 * (outline_iou(stl_pts, cameras_a, T_a) + outline_iou(stl_pts, cameras_b, T_b_turned))
    front = 0.5 * (outline_iou(stl_pts, cameras_a, T_a2) + outline_iou(stl_pts, cameras_b, T_b))
    rep = {"iou_turn_back": round(back, 4), "iou_turn_front": round(front, 4)}
    return (T_a2 if front >= back + min_gain else None), rep
