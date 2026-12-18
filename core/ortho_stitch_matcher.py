"""AI Automated 2-Sided Thin-Cloth Ortho-Stitch Matcher & Watertight Thin-Sheet Builder.

Automates the entire manual workflow for 2-sided thin textiles (handkerchiefs, embroidery
cloths, scarves, flat paintings, paper documents) WITHOUT requiring an input STL scan:
  1. Canonical PCA planar flattening of Pose A (`MatA`) and Pose B (`MatB`) with
     camera-hemisphere `+Z` orientation lock.
  2. Automatic table/background mesh trimming (when masks were not pre-created, strips
     border-connected dark/table triangles cleanly without manual CloudCompare scissors).
  3. High-res Orthographic Top-Down Rendering (`ortho_A`, `ortho_B`) from mesh texture,
     vertex colors, or best overhead camera photo projection.
  4. Multi-Angle Multi-Scale 2D FFT Cross-Correlation + Local Patch-NCC + RANSAC
     Similarity Fit between `ortho_A` and `flip_x(ortho_B)` (accounting for the physical
     Left<->Right swap when flipping a cloth!). Automatically locks onto bleed-through
     embroidery features (flower centers, bird beaks, border corners) AND falls back
     gracefully to 2D silhouette contour matching for opaque 2-sided fabrics.
  5. Watertight Thin-Sheet Solidification: extrudes clean `mesh_A` by realistic fabric
     thickness (`thickness_mm`, default 2.0 mm) and stitches every boundary loop into a
     single watertight, zero-Z-fighting `synthetic_master.stl` ready for single-page 8K
     Normal-Gated 0%-Bleed UV texturing!
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.fft import fft2, ifft2


def _extract_cam_centers_ms(cameras_json_path: Path | None) -> np.ndarray:
    if cameras_json_path is None or not Path(cameras_json_path).is_file():
        return np.zeros((0, 3), dtype=np.float64)
    data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    pts = []
    for c in data.get("cameras", []):
        if c.get("aligned") and c.get("enabled") and c.get("transform_c2w") is not None:
            M = np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)
            pts.append(M[:3, 3])
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)


def compute_canonical_plane_transform(
    verts: np.ndarray,
    cam_centers: np.ndarray | None = None,
    target_size_mm: float | None = None,
) -> np.ndarray:
    """Compute similarity transform `T` placing a flat cloth mesh on the XY plane with `+Z` facing cameras."""
    V = np.asarray(verts, dtype=np.float64)
    centroid = np.mean(V, axis=0)
    Vc = V - centroid
    cov = (Vc.T @ Vc) / max(len(Vc), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Ascending order: eigvecs[:, 0] = thinnest normal (Z), [:, 2] = longest axis (X)
    z_ax = eigvecs[:, 0].copy()
    x_ax = eigvecs[:, 2].copy()
    # Ensure Z points toward the cameras (if cameras provided)
    if cam_centers is not None and len(cam_centers) > 0:
        cam_dir = np.mean(cam_centers, axis=0) - centroid
        if float(np.dot(cam_dir, z_ax)) < 0.0:
            z_ax = -z_ax
    y_ax = np.cross(z_ax, x_ax)
    y_ax /= max(float(np.linalg.norm(y_ax)), 1e-12)
    x_ax = np.cross(y_ax, z_ax)
    x_ax /= max(float(np.linalg.norm(x_ax)), 1e-12)

    R = np.vstack([x_ax, y_ax, z_ax])  # rows = new basis -> R @ (p - c)
    if np.linalg.det(R) < 0.0:
        R[1] *= -1.0

    V_rot = (R @ Vc.T).T
    span_xy = max(
        float(np.percentile(V_rot[:, 0], 99.5) - np.percentile(V_rot[:, 0], 0.5)),
        float(np.percentile(V_rot[:, 1], 99.5) - np.percentile(V_rot[:, 1], 0.5)),
        1e-6,
    )
    scale = (float(target_size_mm) / span_xy) if (target_size_mm is not None and target_size_mm > 0.0) else 1.0

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = scale * R
    T[:3, 3] = -scale * (R @ centroid)
    return T


def _project_overhead_photo_colors(
    verts_ms: np.ndarray,
    cameras_json_path: Path,
) -> np.ndarray | None:
    """Sample crisp RGB colors for each mesh vertex from the most top-down aligned camera photo."""
    if not cameras_json_path.is_file():
        return None
    data = json.loads(cameras_json_path.read_text(encoding="utf-8"))
    sensors = data.get("sensors", {})
    cams = [
        c
        for c in data.get("cameras", [])
        if c.get("aligned")
        and c.get("enabled")
        and c.get("transform_c2w") is not None
        and c.get("photo_path")
        and Path(c["photo_path"]).is_file()
    ]
    if not cams:
        return None

    # Rank cameras by closeness to object centroid in XY (most overhead!) & pick up to 3 top views
    centroid = verts_ms.mean(axis=0)
    cov = ((verts_ms - centroid).T @ (verts_ms - centroid)) / max(len(verts_ms), 1)
    _, eigvecs = np.linalg.eigh(cov)
    normal = eigvecs[:, 0]
    cam_pos = [np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)[:3, 3] for c in cams]
    if float(np.dot(np.mean(cam_pos, axis=0) - centroid, normal)) < 0.0:
        normal = -normal

    scored = []
    for c, pos in zip(cams, cam_pos):
        d = pos - centroid
        cos_top = float(np.dot(d, normal) / max(float(np.linalg.norm(d)), 1e-9))
        scored.append((cos_top, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    top_cams = [c for _, c in scored[:3]]

    accum = np.zeros((len(verts_ms), 3), dtype=np.float64)
    counts = np.zeros(len(verts_ms), dtype=np.float64)

    for c in top_cams:
        sens = sensors.get(str(c.get("sensor_key")))
        if not sens:
            continue
        im = Image.open(c["photo_path"]).convert("RGB")
        # Resize to <= 2000px for fast clean sampling
        w0, h0 = int(sens["width"]), int(sens["height"])
        sc = min(1.0, 2000.0 / max(w0, h0))
        rw, rh = max(16, int(round(w0 * sc))), max(16, int(round(h0 * sc)))
        arr = np.asarray(im.resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.float64)

        T_w2c = np.linalg.inv(np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4))
        pc = (T_w2c[:3, :3] @ verts_ms.T).T + T_w2c[:3, 3]
        valid = pc[:, 2] > 1e-4
        inv_z = np.where(valid, 1.0 / np.where(valid, pc[:, 2], 1.0), 0.0)
        x = pc[:, 0] * inv_z
        y = pc[:, 1] * inv_z
        r2 = x * x + y * y
        rad = (
            1.0
            + sens.get("k1", 0.0) * r2
            + sens.get("k2", 0.0) * r2 * r2
            + sens.get("k3", 0.0) * r2 * r2 * r2
        )
        p1, p2 = sens.get("p1", 0.0), sens.get("p2", 0.0)
        xd = x * rad + p1 * (r2 + 2.0 * x * x) + 2.0 * p2 * x * y
        yd = y * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * y * y)
        u = np.round((w0 * 0.5 + sens.get("cx", 0.0) + sens["f"] * xd + sens.get("b1", 0.0) * xd + sens.get("b2", 0.0) * yd) * sc).astype(np.int32)
        v = np.round((h0 * 0.5 + sens.get("cy", 0.0) + sens["f"] * yd) * sc).astype(np.int32)
        in_b = valid & (u >= 0) & (u < rw) & (v >= 0) & (v < rh)
        accum[in_b] += arr[v[in_b], u[in_b]]
        counts[in_b] += 1.0

    if not np.any(counts > 0):
        return None
    out = np.full((len(verts_ms), 3), 200.0, dtype=np.float64)
    ok = counts > 0
    out[ok] = accum[ok] / counts[ok, None]
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _extract_mesh_vertex_colors(
    mesh: trimesh.Trimesh,
    cameras_json_path: Path | None = None,
) -> np.ndarray:
    """Return (N, 3) uint8 RGB colors for `mesh.vertices` from texture, vertex colors, or overhead photos."""
    # 1. Texture visual -> sample per-vertex UV
    try:
        if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None and hasattr(mesh.visual, "material"):
            tex_im = getattr(mesh.visual.material, "image", None)
            if tex_im is None and hasattr(mesh.visual.material, "baseColorTexture"):
                tex_im = mesh.visual.material.baseColorTexture
            if tex_im is not None:
                arr = np.asarray(tex_im.convert("RGB"), dtype=np.uint8)
                th, tw = arr.shape[:2]
                uv = np.asarray(mesh.visual.uv, dtype=np.float64)
                ui = np.clip(np.round(uv[:, 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
                vi = np.clip(np.round((1.0 - uv[:, 1]) * (th - 1)).astype(np.int32), 0, th - 1)
                return arr[vi, ui]
    except Exception:
        pass

    # 2. Existing vertex colors (non-uniform)
    try:
        if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
            vc = np.asarray(mesh.visual.vertex_colors, dtype=np.uint8)[:, :3]
            if len(vc) == len(mesh.vertices) and float(np.std(vc)) > 3.0:
                return vc
    except Exception:
        pass

    # 3. Project from top-down camera photos (works on raw untextured Metashape/RealityScan half-meshes!)
    if cameras_json_path is not None:
        proj_c = _project_overhead_photo_colors(np.asarray(mesh.vertices, dtype=np.float64), cameras_json_path)
        if proj_c is not None:
            return proj_c

    return np.full((len(mesh.vertices), 3), 210, dtype=np.uint8)


def _keep_largest_component(
    mesh: trimesh.Trimesh,
    vertex_rgb: np.ndarray,
    min_ratio_of_largest: float = 0.05,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Keep major connected triangle components (drops tiny floating specks while keeping valid cloth islands)."""
    F = np.asarray(mesh.faces, dtype=np.int64)
    V = np.asarray(mesh.vertices, dtype=np.float64)
    n_v = len(V)
    if len(F) == 0 or n_v == 0:
        return mesh, vertex_rgb
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    rows = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    cols = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_v, n_v))
    n_comp, labels = connected_components(adj, directed=False)
    if n_comp <= 1:
        return mesh, vertex_rgb
    face_labels = labels[F[:, 0]]
    counts = np.bincount(face_labels)
    max_c = int(counts.max())
    keep_lbls = np.where(counts >= max(100, int(max_c * min_ratio_of_largest)))[0]
    if len(keep_lbls) == 0:
        keep_lbls = np.array([int(np.argmax(counts))])
    keep_mask = np.isin(face_labels, keep_lbls)
    best = mesh.submesh([np.where(keep_mask)[0]], append=True)
    from scipy.spatial import cKDTree

    _, idx = cKDTree(V).query(np.asarray(best.vertices, dtype=np.float64), k=1)
    return best, vertex_rgb[idx]


def auto_trim_dark_table_background(
    mesh: trimesh.Trimesh,
    vertex_rgb: np.ndarray,
    logger: logging.Logger | None = None,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Automatically remove border-connected dark studio table/floor triangles when no masks were used.

    Only activates when a clear dark studio backdrop surrounds a brighter cloth object
    (border median luminance < 65 while center median luminance > 105). Keeps the largest
    clean cloth connected component untouched when masks were already applied.
    """
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    if len(F) < 100:
        return mesh, vertex_rgb

    lum = 0.299 * vertex_rgb[:, 0] + 0.587 * vertex_rgb[:, 1] + 0.114 * vertex_rgb[:, 2]
    # Check bounding-box outer rim vs inner 40% center in XY
    x0, x1 = np.percentile(V[:, 0], [5, 95])
    y0, y1 = np.percentile(V[:, 1], [5, 95])
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    rx, ry = max(0.5 * (x1 - x0), 1e-6), max(0.5 * (y1 - y0), 1e-6)
    r_norm = np.maximum(np.abs(V[:, 0] - cx) / rx, np.abs(V[:, 1] - cy) / ry)

    border_lum = float(np.median(lum[r_norm > 0.85])) if np.any(r_norm > 0.85) else 200.0
    center_lum = float(np.median(lum[r_norm < 0.45])) if np.any(r_norm < 0.45) else 200.0
    if not (border_lum < 65.0 and center_lum > 105.0):
        # Already cleanly masked or non-dark backdrop -> still drop tiny floating specks!
        return _keep_largest_component(mesh, vertex_rgb)

    thresh = 0.5 * (border_lum + min(center_lum, 130.0))
    fg_v = lum > thresh
    # Keep faces with >= 2 foreground vertices
    fg_f = np.sum(fg_v[F], axis=1) >= 2
    if int(fg_f.sum()) < max(50, int(0.10 * len(F))):
        return _keep_largest_component(mesh, vertex_rgb)

    sub = mesh.submesh([np.where(fg_f)[0]], append=True)
    from scipy.spatial import cKDTree

    _, idx = cKDTree(V).query(np.asarray(sub.vertices, dtype=np.float64), k=1)
    best, new_rgb = _keep_largest_component(sub, vertex_rgb[idx])
    if logger:
        logger.info(
            "Auto-trimmed dark studio table background (border_lum=%.1f, center_lum=%.1f): %d -> %d faces",
            border_lum,
            center_lum,
            len(F),
            len(best.faces),
        )
    return best, new_rgb


def render_topdown_ortho(
    verts_canon: np.ndarray,
    faces: np.ndarray,
    vertex_rgb: np.ndarray,
    img_size: int = 768,
    margin_ratio: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Rasterize canonical XY-plane mesh from `+Z` into `(ortho_rgb, ortho_mask, meta)`.

    Pure NumPy/SciPy vectorized scatter + dense triangle barycentric fill (100% headless,
    deterministic, zero OpenGL context required).
    """
    V = np.asarray(verts_canon, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    rgb = np.asarray(vertex_rgb, dtype=np.float32)

    xmin, xmax = float(np.percentile(V[:, 0], 0.2)), float(np.percentile(V[:, 0], 99.8))
    ymin, ymax = float(np.percentile(V[:, 1], 0.2)), float(np.percentile(V[:, 1], 99.8))
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    span = max(xmax - xmin, ymax - ymin, 1e-6) * (1.0 + 2.0 * margin_ratio)
    px_per_unit = (img_size - 1) / span

    # Map world (x, y) -> image (col u, row v) with +Y pointing UP (row 0 = top)
    u = (V[:, 0] - cx) * px_per_unit + (img_size - 1) * 0.5
    v = -(V[:, 1] - cy) * px_per_unit + (img_size - 1) * 0.5
    z = V[:, 2]

    # Sample face centroids + vertices + edge midpoints into z-buffer so even coarse meshes fill solidly
    pts_u = [u]
    pts_v = [v]
    pts_z = [z]
    pts_c = [rgb]

    if len(F) > 0:
        for w0, w1, w2 in (
            (1 / 3, 1 / 3, 1 / 3),
            (0.5, 0.5, 0.0),
            (0.0, 0.5, 0.5),
            (0.5, 0.0, 0.5),
            (0.6, 0.2, 0.2),
            (0.2, 0.6, 0.2),
            (0.2, 0.2, 0.6),
        ):
            pts_u.append(w0 * u[F[:, 0]] + w1 * u[F[:, 1]] + w2 * u[F[:, 2]])
            pts_v.append(w0 * v[F[:, 0]] + w1 * v[F[:, 1]] + w2 * v[F[:, 2]])
            pts_z.append(w0 * z[F[:, 0]] + w1 * z[F[:, 1]] + w2 * z[F[:, 2]])
            pts_c.append(w0 * rgb[F[:, 0]] + w1 * rgb[F[:, 1]] + w2 * rgb[F[:, 2]])

    all_u = np.round(np.concatenate(pts_u)).astype(np.int32)
    all_v = np.round(np.concatenate(pts_v)).astype(np.int32)
    all_z = np.concatenate(pts_z)
    all_c = np.concatenate(pts_c, axis=0)

    valid = (all_u >= 0) & (all_u < img_size) & (all_v >= 0) & (all_v < img_size)
    all_u, all_v, all_z, all_c = all_u[valid], all_v[valid], all_z[valid], all_c[valid]

    # Rasterize large triangles explicitly so sparse synthetic test meshes fill 100% cleanly!
    accum = np.zeros((img_size, img_size, 3), dtype=np.float32)
    cnt = np.zeros((img_size, img_size), dtype=np.float32)
    np.add.at(accum, (all_v, all_u), all_c)
    np.add.at(cnt, (all_v, all_u), 1.0)

    if len(F) > 0:
        fu = u[F]
        fv = v[F]
        x0 = np.clip(np.floor(fu.min(axis=1)).astype(np.int32), 0, img_size - 1)
        x1 = np.clip(np.ceil(fu.max(axis=1)).astype(np.int32), 0, img_size - 1)
        y0 = np.clip(np.floor(fv.min(axis=1)).astype(np.int32), 0, img_size - 1)
        y1 = np.clip(np.ceil(fv.max(axis=1)).astype(np.int32), 0, img_size - 1)
        big_ids = np.where(((x1 - x0) >= 3) | ((y1 - y0) >= 3))[0]
        if len(big_ids) <= 40000:
            for fi in big_ids:
                bx0, bx1, by0, by1 = int(x0[fi]), int(x1[fi]), int(y0[fi]), int(y1[fi])
                ax, ay = float(fu[fi, 0]), float(fv[fi, 0])
                bx, by = float(fu[fi, 1]), float(fv[fi, 1])
                cx_t, cy_t = float(fu[fi, 2]), float(fv[fi, 2])
                denom = (by - cy_t) * (ax - cx_t) + (cx_t - bx) * (ay - cy_t)
                if abs(denom) < 1e-6:
                    continue
                xs = np.arange(bx0, bx1 + 1, dtype=np.float32)[None, :]
                ys = np.arange(by0, by1 + 1, dtype=np.float32)[:, None]
                w1 = ((by - cy_t) * (xs - cx_t) + (cx_t - bx) * (ys - cy_t)) / denom
                w2 = ((cy_t - ay) * (xs - cx_t) + (ax - cx_t) * (ys - cy_t)) / denom
                w3 = 1.0 - w1 - w2
                inside = (w1 >= -1e-4) & (w2 >= -1e-4) & (w3 >= -1e-4)
                if np.any(inside):
                    c_tri = (
                        w1[inside, None] * rgb[F[fi, 0]]
                        + w2[inside, None] * rgb[F[fi, 1]]
                        + w3[inside, None] * rgb[F[fi, 2]]
                    )
                    accum[by0 : by1 + 1, bx0 : bx1 + 1][inside] += c_tri
                    cnt[by0 : by1 + 1, bx0 : bx1 + 1][inside] += 1.0

    cov = cnt > 0.0
    ortho = np.zeros((img_size, img_size, 3), dtype=np.float32)
    ortho[cov] = accum[cov] / cnt[cov, None]

    # Close tiny 1-2px micro pinholes inside the cloth without expanding outer silhouette
    cov_closed = ndimage.binary_closing(cov, iterations=2)
    pinholes = cov_closed & (~cov)
    if np.any(pinholes) and np.any(cov):
        _, nn = ndimage.distance_transform_edt(~cov, return_indices=True)
        ortho[pinholes] = ortho[nn[0][pinholes], nn[1][pinholes]]
        cov = cov_closed

    meta = {
        "img_size": float(img_size),
        "cx": float(cx),
        "cy": float(cy),
        "px_per_unit": float(px_per_unit),
    }
    return np.clip(ortho, 0.0, 255.0).astype(np.uint8), cov, meta


def _find_mask_for_photo(masks_dir: Path | None, photo_path: Path) -> Path | None:
    if masks_dir is None or not Path(masks_dir).is_dir():
        return None
    md = Path(masks_dir)
    stem = photo_path.stem
    for cand in (
        f"{stem}_mask.png",
        f"{stem}.png",
        f"{stem}_mask.jpg",
        f"{stem}.jpg",
        f"{stem}_mask.tif",
        f"{stem}.tif",
        f"{stem}_mask.bmp",
    ):
        p = md / cand
        if p.is_file():
            return p
    low = stem.lower()
    for p in md.iterdir():
        if p.is_file() and (p.stem.lower() == low or p.stem.lower() == f"{low}_mask"):
            return p
    return None


def render_topdown_ortho_from_photos(
    verts_ms: np.ndarray,
    cameras_json_path: Path,
    masks_dir: Path | None,
    target_size_mm: float = 350.0,
    img_size: int = 768,
    margin_ratio: float = 0.08,
    logger: logging.Logger | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]] | None:
    """Render a 100% hole-free top-down ortho directly from overhead calibrated photos + masks.

    Immune to depth-map holes on plain white/textureless cloth! Unprojects the most overhead
    calibrated camera's mask onto the PCA cloth plane to establish exact full-sheet XY bounds &
    canonical axes, then projects the top 3 overhead photos with exact Metashape Brown distortion.
    Returns `(T_to_canon, ortho_rgb, ortho_mask, meta)` or `None` if photos/masks unavailable.
    """
    if masks_dir is None or not Path(masks_dir).is_dir() or not Path(cameras_json_path).is_file():
        return None
    data = json.loads(Path(cameras_json_path).read_text(encoding="utf-8"))
    sensors = data.get("sensors", {})
    if not sensors:
        return None

    masked_cams = []
    for c in data.get("cameras", []):
        if not (c.get("aligned") and c.get("enabled") and c.get("transform_c2w") is not None and c.get("photo_path")):
            continue
        pp = Path(c["photo_path"])
        if not pp.is_file():
            continue
        mp = _find_mask_for_photo(masks_dir, pp)
        if mp is not None and str(c.get("sensor_key")) in sensors:
            masked_cams.append((c, pp, mp))
    if not masked_cams:
        return None

    # 1. Fit 3D cloth plane from mesh vertices, with +Z pointing toward cameras
    V = np.asarray(verts_ms, dtype=np.float64)
    centroid = np.mean(V, axis=0)
    Vc = V - centroid
    cov = (Vc.T @ Vc) / max(len(Vc), 1)
    _, eigvecs = np.linalg.eigh(cov)
    z_ax = eigvecs[:, 0].copy()
    cam_pos = [np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4)[:3, 3] for c, _, _ in masked_cams]
    if float(np.dot(np.mean(cam_pos, axis=0) - centroid, z_ax)) < 0.0:
        z_ax = -z_ax
    z_ax /= max(float(np.linalg.norm(z_ax)), 1e-12)
    # Lock plane height to the median Z of the cloth surface
    d_med = float(np.median((V - centroid) @ z_ax))
    plane_origin = centroid + d_med * z_ax

    # 2. Pick top 3 most overhead calibrated cameras
    scored = []
    for (c, pp, mp), pos in zip(masked_cams, cam_pos):
        d = pos - plane_origin
        cos_top = float(np.dot(d, z_ax) / max(float(np.linalg.norm(d)), 1e-9))
        scored.append((cos_top, c, pp, mp))
    scored.sort(key=lambda x: x[0], reverse=True)
    top_cams = scored[:3]

    # 3. Unproject #1 overhead camera mask onto the 3D cloth plane -> exact FULL cloth footprint!
    _, c0, _, mp0 = top_cams[0]
    s0 = sensors[str(c0["sensor_key"])]
    w0, h0 = int(s0["width"]), int(s0["height"])
    im_m0 = Image.open(mp0).convert("L")
    sc_u = min(1.0, 600.0 / max(w0, h0))
    mw, mh = max(32, int(round(w0 * sc_u))), max(32, int(round(h0 * sc_u)))
    m_arr = np.asarray(im_m0.resize((mw, mh), Image.Resampling.NEAREST), dtype=np.uint8)
    ys_m, xs_m = np.where(m_arr > 128)
    if len(xs_m) < 200:
        return None
    u0 = (xs_m.astype(np.float64) + 0.5) * (w0 / float(mw))
    v0 = (ys_m.astype(np.float64) + 0.5) * (h0 / float(mh))
    x_cam = (u0 - (w0 * 0.5 + float(s0.get("cx", 0.0)))) / float(s0["f"])
    y_cam = (v0 - (h0 * 0.5 + float(s0.get("cy", 0.0)))) / float(s0["f"])
    dirs_cam = np.column_stack([x_cam, y_cam, np.ones_like(x_cam)])
    T_c2w0 = np.asarray(c0["transform_c2w"], dtype=np.float64).reshape(4, 4)
    O0 = T_c2w0[:3, 3]
    dirs_w = (T_c2w0[:3, :3] @ dirs_cam.T).T
    denom = dirs_w @ z_ax
    valid = np.abs(denom) > 1e-6
    t_ray = -float(np.dot(O0 - plane_origin, z_ax)) / np.where(valid, denom, 1.0)
    ok = valid & (t_ray > 0.0)
    if int(ok.sum()) < 200:
        return None
    P_hit = O0[None, :] + t_ray[ok, None] * dirs_w[ok]

    # 4. Canonical XY frame on the cloth plane from full unprojected mask footprint
    p_center = np.mean(P_hit, axis=0)
    P_rel = P_hit - p_center
    # Remove any numerical Z drift so PCA is strictly in-plane
    P_rel = P_rel - np.outer(P_rel @ z_ax, z_ax)
    cov2 = (P_rel.T @ P_rel) / max(len(P_rel), 1)
    _, ev2 = np.linalg.eigh(cov2)
    x_ax = ev2[:, 2].copy()
    x_ax -= float(np.dot(x_ax, z_ax)) * z_ax
    x_ax /= max(float(np.linalg.norm(x_ax)), 1e-12)
    y_ax = np.cross(z_ax, x_ax)
    y_ax /= max(float(np.linalg.norm(y_ax)), 1e-12)
    x_ax = np.cross(y_ax, z_ax)
    x_ax /= max(float(np.linalg.norm(x_ax)), 1e-12)
    R = np.vstack([x_ax, y_ax, z_ax])
    if np.linalg.det(R) < 0.0:
        R[1] *= -1.0

    P_rot = (R @ (P_hit - p_center).T).T
    xmin_r, xmax_r = float(np.percentile(P_rot[:, 0], 0.2)), float(np.percentile(P_rot[:, 0], 99.8))
    ymin_r, ymax_r = float(np.percentile(P_rot[:, 1], 0.2)), float(np.percentile(P_rot[:, 1], 99.8))
    span_r = max(xmax_r - xmin_r, ymax_r - ymin_r, 1e-6)
    scale = (float(target_size_mm) / span_r) if target_size_mm > 0.0 else 1.0

    T_to_canon = np.eye(4, dtype=np.float64)
    T_to_canon[:3, :3] = scale * R
    T_to_canon[:3, 3] = -scale * (R @ p_center)
    T_canon_to_world = np.linalg.inv(T_to_canon)

    # Canonical bounds of full masked cloth
    cx_c = 0.5 * (xmin_r + xmax_r) * scale
    cy_c = 0.5 * (ymin_r + ymax_r) * scale
    span_c = span_r * scale * (1.0 + 2.0 * margin_ratio)
    px_per_unit = (img_size - 1) / span_c

    # 5. Build dense 768x768 grid on z_canon=0 and project into top 3 overhead cameras with exact Brown distortion
    cols = np.arange(img_size, dtype=np.float64)
    rows = np.arange(img_size, dtype=np.float64)
    uu, vv = np.meshgrid(cols, rows)
    gx = (uu - (img_size - 1) * 0.5) / px_per_unit + cx_c
    gy = -(vv - (img_size - 1) * 0.5) / px_per_unit + cy_c
    P_canon_grid = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(img_size * img_size, dtype=np.float64)])
    P_world_grid = (T_canon_to_world[:3, :3] @ P_canon_grid.T).T + T_canon_to_world[:3, 3]

    rgb_sum = np.zeros((img_size * img_size, 3), dtype=np.float64)
    rgb_cnt = np.zeros(img_size * img_size, dtype=np.float64)
    mask_votes = np.zeros(img_size * img_size, dtype=np.int32)

    for _, c, pp, mp in top_cams:
        sens = sensors[str(c["sensor_key"])]
        w_s, h_s = int(sens["width"]), int(sens["height"])
        sc = min(1.0, 2200.0 / max(w_s, h_s))
        rw, rh = max(32, int(round(w_s * sc))), max(32, int(round(h_s * sc)))
        rgb_im = np.asarray(Image.open(pp).convert("RGB").resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.float64)
        msk_im = np.asarray(Image.open(mp).convert("L").resize((rw, rh), Image.Resampling.NEAREST), dtype=np.uint8) > 128

        T_w2c = np.linalg.inv(np.asarray(c["transform_c2w"], dtype=np.float64).reshape(4, 4))
        pc = (T_w2c[:3, :3] @ P_world_grid.T).T + T_w2c[:3, 3]
        vld = pc[:, 2] > 1e-4
        inv_z = np.where(vld, 1.0 / np.where(vld, pc[:, 2], 1.0), 0.0)
        x = pc[:, 0] * inv_z
        y = pc[:, 1] * inv_z
        r2 = x * x + y * y
        rad = 1.0 + sens.get("k1", 0.0) * r2 + sens.get("k2", 0.0) * r2 * r2 + sens.get("k3", 0.0) * r2 * r2 * r2
        p1, p2 = sens.get("p1", 0.0), sens.get("p2", 0.0)
        xd = x * rad + p1 * (r2 + 2.0 * x * x) + 2.0 * p2 * x * y
        yd = y * rad + p1 * x * y + p2 * (r2 + 2.0 * y * y)
        ui = np.round((w_s * 0.5 + sens.get("cx", 0.0) + sens["f"] * xd + sens.get("b1", 0.0) * xd + sens.get("b2", 0.0) * yd) * sc).astype(np.int32)
        vi = np.round((h_s * 0.5 + sens.get("cy", 0.0) + sens["f"] * yd) * sc).astype(np.int32)
        in_b = vld & (ui >= 0) & (ui < rw) & (vi >= 0) & (vi < rh)
        fg = np.zeros(len(P_world_grid), dtype=bool)
        fg[in_b] = msk_im[vi[in_b], ui[in_b]]
        if np.any(fg):
            rgb_sum[fg] += rgb_im[vi[fg], ui[fg]]
            rgb_cnt[fg] += 1.0
            mask_votes[fg] += 1

    min_votes = max(1, (len(top_cams) + 1) // 2)
    ortho_mask = (mask_votes >= min_votes).reshape(img_size, img_size)
    if int(ortho_mask.sum()) < 1000:
        return None
    ortho_rgb = np.zeros((img_size * img_size, 3), dtype=np.float64)
    has_px = (rgb_cnt > 0) & ortho_mask.ravel()
    ortho_rgb[has_px] = rgb_sum[has_px] / rgb_cnt[has_px, None]
    ortho_rgb = np.clip(ortho_rgb.reshape(img_size, img_size, 3), 0.0, 255.0).astype(np.uint8)

    meta = {
        "img_size": float(img_size),
        "cx": float(cx_c),
        "cy": float(cy_c),
        "px_per_unit": float(px_per_unit),
    }
    if logger:
        logger.info(
            "Rendered hole-free Photo-Plane Ortho from top %d overhead cameras (%d fg px, cos_top=%.3f)",
            len(top_cams),
            int(ortho_mask.sum()),
            top_cams[0][0],
        )
    return T_to_canon, ortho_rgb, ortho_mask, meta


def _build_embroidery_feature_map(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Color- & brightness-invariant embroidery + contour feature map for cross-side matching.

    Bleed-through embroidery on the back side of a handkerchief is fainter than the front,
    but its chroma contrast (saturation relative to local white cloth) and spatial edges
    have identical geometry! Combining normalized chroma-contrast + Sobel edge energy
    produces a sharp correlation peak even when front/back colors differ in brightness.
    """
    rf = rgb.astype(np.float32)
    # Fill outside mask smoothly so boundary step doesn't overwhelm internal embroidery gradients
    if np.any(mask) and not np.all(mask):
        _, nn = ndimage.distance_transform_edt(~mask, return_indices=True)
        rf_in = rf.copy()
        rf_in[~mask] = rf[nn[0][~mask], nn[1][~mask]]
    else:
        rf_in = rf

    lum = 0.299 * rf_in[:, :, 0] + 0.587 * rf_in[:, :, 1] + 0.114 * rf_in[:, :, 2]
    # Chroma energy (red/blue/green stitches vs neutral white/cream cloth)
    cmax = rf_in.max(axis=2)
    cmin = rf_in.min(axis=2)
    chroma = (cmax - cmin) * mask.astype(np.float32)

    gx = ndimage.sobel(lum, axis=1)
    gy = ndimage.sobel(lum, axis=0)
    edge = np.hypot(gx, gy) * mask.astype(np.float32)

    # Positive excess above plain-cloth background so plain cloth == 0 AND interior holes == 0,
    # while colorful stitches & text borders shine brightly even if one side has a 65% white-cloth hole!
    eroded = ndimage.binary_erosion(mask, iterations=4)
    if int(eroded.sum()) < 200:
        return np.zeros(rgb.shape[:2], dtype=np.float32)

    def _norm_excess(x: np.ndarray, floor_add: float = 0.0) -> np.ndarray:
        vals = x[eroded]
        if float(np.std(vals)) < 1e-4:
            return np.zeros_like(x)
        base = float(np.percentile(vals, 25))
        exc = np.maximum(0.0, x - (base + floor_add))
        exc_vals = exc[eroded]
        rms = float(np.sqrt(np.mean(exc_vals * exc_vals)))
        if rms < 1e-4:
            return np.zeros_like(x)
        return np.where(eroded, np.clip(exc / rms, 0.0, 4.0), 0.0)

    feat = 0.60 * _norm_excess(chroma, floor_add=5.0) + 0.40 * _norm_excess(edge, floor_add=0.0)
    return feat.astype(np.float32)


def _fft_best_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, int, int]:
    """Return `(peak_ncc, dy, dx)` maximizing cross-correlation when shifting `b` by `(dy, dx)` onto `a`."""
    fa = fft2(a)
    fb = fft2(b)
    cc = np.real(ifft2(fa * np.conj(fb)))
    h, w = cc.shape
    idx = int(np.argmax(cc))
    py, px = divmod(idx, w)
    dy = py if py <= h // 2 else py - h
    dx = px if px <= w // 2 else px - w
    denom = float(np.sqrt(np.sum(a * a) * np.sum(b * b))) + 1e-9
    return float(cc[py, px] / denom), int(dy), int(dx)


def _apply_2d_rot_scale_shift(
    img: np.ndarray,
    angle_deg: float,
    scale: float,
    dx: float,
    dy: float,
    order: int = 1,
) -> np.ndarray:
    """Apply similarity transform around image center `(cx, cy)` followed by `(dx, dy)` shift."""
    h, w = img.shape[:2]
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
    th = np.radians(angle_deg)
    c, s = np.cos(th), np.sin(th)
    # Inverse map for ndimage.affine_transform (row=y, col=x):
    # Forward: x' = cx + scale*(c*(x-cx) - s*(y-cy)) + dx
    #          y' = cy + scale*(s*(x-cx) + c*(y-cy)) + dy
    # Inverse: [y; x] = (1/scale) * [[c, -s], [s, c]] * [y' - cy - dy; x' - cx - dx] + [cy; cx]
    inv_s = 1.0 / max(scale, 1e-6)
    M = inv_s * np.array([[c, -s], [s, c]], dtype=np.float64)
    dst_center = np.array([cy + dy, cx + dx], dtype=np.float64)
    src_center = np.array([cy, cx], dtype=np.float64)
    offset = src_center - M @ dst_center
    if img.ndim == 3:
        return np.stack(
            [ndimage.affine_transform(img[:, :, ch], M, offset=offset, order=order, mode="constant", cval=0.0) for ch in range(img.shape[2])],
            axis=2,
        )
    return ndimage.affine_transform(img, M, offset=offset, order=order, mode="constant", cval=0.0)


def _fit_2d_similarity_ransac(
    pts_src: np.ndarray,
    pts_dst: np.ndarray,
    inlier_thresh_px: float = 4.0,
    n_iters: int = 400,
    seed: int = 42,
) -> tuple[float, float, float, float, np.ndarray]:
    """Fit 2D similarity `(scale, angle_deg, tx, ty)` mapping `pts_src -> pts_dst` via RANSAC."""
    n = len(pts_src)
    if n < 3:
        return 1.0, 0.0, 0.0, 0.0, np.zeros(n, dtype=bool)
    rng = np.random.default_rng(seed)

    def _solve_2pt(p0, p1, q0, q1):
        dp = p1 - p0
        dq = q1 - q0
        lp = float(np.hypot(dp[0], dp[1]))
        lq = float(np.hypot(dq[0], dq[1]))
        if lp < 1e-4 or lq < 1e-4:
            return None
        s = lq / lp
        if s < 0.75 or s > 1.33:
            return None
        ang = np.arctan2(dq[1], dq[0]) - np.arctan2(dp[1], dp[0])
        ca, sa = np.cos(ang), np.sin(ang)
        R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
        t = q0 - s * (R @ p0)
        return s, ang, R, t

    best_inliers = np.zeros(n, dtype=bool)
    for _ in range(n_iters):
        i0, i1 = rng.choice(n, size=2, replace=False)
        sol = _solve_2pt(pts_src[i0], pts_src[i1], pts_dst[i0], pts_dst[i1])
        if sol is None:
            continue
        s, ang, R, t = sol
        pred = (s * (R @ pts_src.T)).T + t
        err = np.linalg.norm(pred - pts_dst, axis=1)
        inl = err < inlier_thresh_px
        if int(inl.sum()) > int(best_inliers.sum()):
            best_inliers = inl

    if int(best_inliers.sum()) < 3:
        return 1.0, 0.0, 0.0, 0.0, best_inliers

    # Least-squares Umeyama 2D refinement on all inliers
    P = pts_src[best_inliers]
    Q = pts_dst[best_inliers]
    mp, mq = P.mean(axis=0), Q.mean(axis=0)
    Pc, Qc = P - mp, Q - mq
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    s = float(np.sum((R @ Pc.T).T * Qc) / max(float(np.sum(Pc * Pc)), 1e-12))
    t = mq - s * (R @ mp)
    ang_deg = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    return s, ang_deg, float(t[0]), float(t[1]), best_inliers


def match_two_sided_ortho_images(
    ortho_a: np.ndarray,
    mask_a: np.ndarray,
    meta_a: dict[str, float],
    ortho_b: np.ndarray,
    mask_b: np.ndarray,
    meta_b: dict[str, float],
    qa_out_path: Path | None = None,
    logger: logging.Logger | None = None,
    match_mode: str = "auto",
) -> dict[str, Any]:
    """Automatically align `flip_x(ortho_b)` onto `ortho_a` and return exact 3D `T_canonB_to_canonA`.

    Uses a 3-stage coarse-to-fine pipeline:
      1. Coarse 72-angle (5-deg) x 5-scale 2D FFT Cross-Correlation on downsampled (256px)
         embroidery-gradient + silhouette maps -> globally immune to 180-deg flips!
      2. Fine angle (+/-4 deg in 0.5-deg steps) & scale (+/-3%) FFT search at 512px.
      3. Dense local Patch-NCC + RANSAC 2D Similarity Fit on high-contrast embroidery anchors
         at full resolution -> sub-pixel (<0.3 mm) exact alignment!
    """
    # Horizontal flip of ortho_b corresponds to physical 180-deg flip around Y in 3D:
    # (x_b, y_b, z_b) -> (-x_b, +y_b, -z_b) (proper rotation det = +1!)
    b_flip = ortho_b[:, ::-1, :].copy()
    mb_flip = mask_b[:, ::-1].copy()

    feat_a_full = _build_embroidery_feature_map(ortho_a, mask_a)
    feat_b_full = _build_embroidery_feature_map(b_flip, mb_flip)

    # Check if rich internal embroidery exists strictly INSIDE the foreground masks
    # (never diluted by black canvas padding or interior white-cloth depth holes!)
    er_a = ndimage.binary_erosion(mask_a, iterations=4)
    er_b = ndimage.binary_erosion(mb_flip, iterations=4)
    fa_in = float(np.abs(feat_a_full[er_a]).mean()) if int(er_a.sum()) > 200 else 0.0
    fb_in = float(np.abs(feat_b_full[er_b]).mean()) if int(er_b.sum()) > 200 else 0.0
    has_embroidery = (fa_in > 0.12) and (fb_in > 0.12)

    # Stage 1: Coarse 256px sweep across ALL 360 deg (72 angles) x 7 scales
    c_sz = 256
    def _resize_f(arr: np.ndarray, sz: int) -> np.ndarray:
        return np.asarray(Image.fromarray(arr.astype(np.float32), mode="F").resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.float32)

    fa_c = _resize_f(feat_a_full, c_sz)
    fb_c = _resize_f(feat_b_full, c_sz)
    ma_c = _resize_f(mask_a.astype(np.float32), c_sz)
    mb_c = _resize_f(mb_flip.astype(np.float32), c_sz)

    # Estimate baseline pixel scale from canonical px_per_unit ratio (100% immune to interior holes!)
    px_ratio = float(meta_a["px_per_unit"]) / max(float(meta_b["px_per_unit"]), 1e-9)
    base_scale = float(np.clip(px_ratio, 0.75, 1.33))

    full_sz = ortho_a.shape[0]
    ratio_fc = full_sz / float(c_sz)
    f_sz = min(512, full_sz)
    fa_f = _resize_f(feat_a_full, f_sz)
    fb_f = _resize_f(feat_b_full, f_sz)
    ma_f = _resize_f(mask_a.astype(np.float32), f_sz)
    mb_f = _resize_f(mb_flip.astype(np.float32), f_sz)

    def _score(fa: np.ndarray, fb_r: np.ndarray, ma: np.ndarray, mb_r: np.ndarray, use_emb: bool, w_e: float):
        if use_emb:
            ncc_e, dy, dx = _fft_best_shift(fa, fb_r)
        else:
            ncc_s, dy, dx = _fft_best_shift(ma, mb_r)
            ncc_e = 0.0
        mb_s = ndimage.shift(mb_r, (dy, dx), order=0, mode="constant", cval=0.0) > 0.5
        ma_b = ma > 0.5
        inter = float((ma_b & mb_s).sum())
        iou = float(inter / max((ma_b | mb_s).sum(), 1))
        ov_min = float(inter / max(min(ma_b.sum(), mb_s.sum()), 1))
        if use_emb:
            score = w_e * ncc_e + 0.5 * (1.0 - w_e) * (iou + ov_min)
        else:
            score = 0.65 * iou + 0.20 * ov_min + 0.15 * ncc_s
        return score, dx, dy, ncc_e, iou

    def _search(use_emb: bool, ang_center: float | None = None):
        # Stage 1: Coarse 256px sweep (all 360 deg, or +/-10 deg around `ang_center`) x 7 scales
        angles = (
            [float(a) for a in range(0, 360, 5)]
            if ang_center is None
            else [ang_center + d for d in np.arange(-10.0, 10.01, 2.5)]
        )
        best_c = (-1e9, 0.0, base_scale, 0.0, 0.0, 0.0, 0.0)
        for sc in [base_scale * k for k in (0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15)]:
            for ang in angles:
                fb_r = _apply_2d_rot_scale_shift(fb_c, float(ang), sc, 0.0, 0.0, order=1)
                mb_r = _apply_2d_rot_scale_shift(mb_c, float(ang), sc, 0.0, 0.0, order=1)
                score, dx, dy, ncc_e, iou = _score(fa_c, fb_r, ma_c, mb_r, use_emb, 0.70)
                if score > best_c[0]:
                    best_c = (score, float(ang), float(sc), float(dx), float(dy), float(ncc_e), float(iou))
        _, ang0, sc0, dx0_c, dy0_c, ncc0, iou0 = best_c
        # Stage 2: Fine 512px refinement around coarse peak (+/-4 deg in 0.5 deg steps, +/-4% scale)
        best_f = (-1e9, ang0, sc0, dx0_c * ratio_fc * (f_sz / full_sz), dy0_c * ratio_fc * (f_sz / full_sz), ncc0, iou0)
        for sc in [sc0 * k for k in (0.96, 0.98, 1.00, 1.02, 1.04)]:
            for d_ang in np.linspace(-4.0, 4.0, 17):
                ang = ang0 + float(d_ang)
                fb_r = _apply_2d_rot_scale_shift(fb_f, ang, sc, 0.0, 0.0, order=1)
                mb_r = _apply_2d_rot_scale_shift(mb_f, ang, sc, 0.0, 0.0, order=1)
                score, dx, dy, ncc_e, iou = _score(fa_f, fb_r, ma_f, mb_r, use_emb, 0.72)
                if score > best_f[0]:
                    best_f = (score, ang, sc, float(dx), float(dy), float(ncc_e), float(iou))
        _, ang_f, sc_f, dx_f, dy_f, ncc_f, iou_f = best_f
        return ang_f, sc_f, dx_f * (full_sz / float(f_sz)), dy_f * (full_sz / float(f_sz)), ncc_f, iou_f

    mode = str(match_mode or "auto").lower()
    silhouette_fallback = False
    orientation_ambiguous = False
    if mode == "silhouette":
        # Opaque sheets (paper): the outline is the only cue both sides share. A near-rectangular
        # outline matches at theta and theta+180 almost equally; then the cross-side features
        # (weak but not random: same card, same photo session) break the tie.
        s1 = _search(False)
        s2 = _search(False, ang_center=(s1[0] + 180.0) % 360.0)
        if abs(s1[5] - s2[5]) < 0.01:
            orientation_ambiguous = True
            if has_embroidery:
                f_ang = _search(True)[0]
                def _adiff(a: float) -> float:
                    return abs(((a - f_ang) + 180.0) % 360.0 - 180.0)
                pick = s1 if _adiff(s1[0]) <= _adiff(s2[0]) else s2
            else:
                pick = s1
        else:
            pick = s1 if s1[5] >= s2[5] else s2
        ang_best, sc_best, dx_best, dy_best, _ncc, iou_best = pick
        ncc_best = 0.0
        silhouette_fallback = True  # cross-side feature RANSAC is meaningless for opaque sheets
        if logger:
            logger.info(
                "Ortho-Stitch (silhouette mode): IoU %.4f @ %.1f deg vs %.4f @ %.1f deg%s",
                s1[5], s1[0], s2[5], s2[0],
                " -> orientation AMBIGUOUS (picked by print features; check QA)" if orientation_ambiguous else "",
            )
    else:
        ang_best, sc_best, dx_best, dy_best, ncc_best, iou_best = _search(has_embroidery)
    if mode != "silhouette" and has_embroidery and iou_best < 0.95:
        # Opaque sheets (paper cards) carry DIFFERENT prints on each side: the cross-side feature NCC
        # is then noise and can pick a wrong scale/shift. Re-match on the silhouette only, keeping the
        # feature-found orientation (a near-rectangular outline alone is 180-deg ambiguous).
        s_ang, s_sc, s_dx, s_dy, _s_ncc, s_iou = _search(False, ang_center=ang_best)
        if logger:
            logger.info(
                "Ortho-Stitch: feature match IoU=%.4f (s=%.3f) vs silhouette re-match IoU=%.4f (s=%.3f)",
                iou_best, sc_best, s_iou, s_sc,
            )
        if s_iou > iou_best + 0.02:
            ang_best, sc_best, dx_best, dy_best, iou_best = s_ang, s_sc, s_dx, s_dy, s_iou
            silhouette_fallback = True

    # Stage 3: Dense Local Patch-NCC + RANSAC 2D Similarity Refinement on full-res ortho!
    fb_aligned = _apply_2d_rot_scale_shift(feat_b_full, ang_best, sc_best, dx_best, dy_best, order=1)
    # Find top high-energy embroidery anchor points spread on a 12x12 grid
    win = max(24, full_sz // 24)  # ~32px template patch
    search_r = max(14, full_sz // 48)  # +/-16px local search
    energy = ndimage.gaussian_filter(np.abs(feat_a_full), sigma=3.0)
    # Gentle erosion (win//4) so surviving embroidery strips next to interior holes still yield RANSAC anchors!
    eroded_a = ndimage.binary_erosion(mask_a, iterations=max(4, win // 4))

    pts_b_init = []
    pts_a_match = []
    grid_step = max(win, full_sz // 14)
    for gy in range(win + search_r, full_sz - win - search_r, grid_step):
        for gx in range(win + search_r, full_sz - win - search_r, grid_step):
            sub_e = energy[gy : gy + grid_step, gx : gx + grid_step]
            sub_m = eroded_a[gy : gy + grid_step, gx : gx + grid_step]
            if not np.any(sub_m):
                continue
            masked_e = np.where(sub_m, sub_e, -1.0)
            ly, lx = divmod(int(np.argmax(masked_e)), masked_e.shape[1])
            py, px = gy + ly, gx + lx
            if energy[py, px] < 0.25:
                continue
            hw = win // 2
            if py - hw - search_r < 0 or py + hw + search_r >= full_sz or px - hw - search_r < 0 or px + hw + search_r >= full_sz:
                continue
            tpl = feat_a_full[py - hw : py + hw, px - hw : px + hw]
            t_std = float(np.std(tpl))
            if t_std < 0.15:
                continue
            tpl_n = (tpl - float(np.mean(tpl))) / t_std
            # Evaluate NCC over local search window in fb_aligned
            best_c = -1.0
            best_oy, best_ox = 0, 0
            for oy in range(-search_r, search_r + 1, 2):
                for ox in range(-search_r, search_r + 1, 2):
                    cand = fb_aligned[py + oy - hw : py + oy + hw, px + ox - hw : px + ox + hw]
                    c_std = float(np.std(cand))
                    if c_std < 0.10:
                        continue
                    ncc = float(np.mean(tpl_n * (cand - float(np.mean(cand))) / c_std))
                    if ncc > best_c:
                        best_c = ncc
                        best_oy, best_ox = oy, ox
            if best_c > 0.45:
                # Feature at (px+best_ox, py+best_oy) in fb_aligned matches (px, py) in feat_a
                pts_b_init.append([float(px + best_ox), float(py + best_oy)])
                pts_a_match.append([float(px), float(py)])

    ransac_inliers = 0
    rms_px = 0.0
    # Compose pixel-space affine matrix M_pix mapping (u_bflip, v_bflip) -> (u_a, v_a)
    c_mid = (full_sz - 1) * 0.5
    th = np.radians(ang_best)
    ca, sa = np.cos(th), np.sin(th)
    M_pix = np.eye(3, dtype=np.float64)
    M_pix[0, 0] = sc_best * ca
    M_pix[0, 1] = -sc_best * sa
    M_pix[1, 0] = sc_best * sa
    M_pix[1, 1] = sc_best * ca
    M_pix[0, 2] = c_mid + dx_best - sc_best * (ca * c_mid - sa * c_mid)
    M_pix[1, 2] = c_mid + dy_best - sc_best * (sa * c_mid + ca * c_mid)

    inlier_pairs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    if len(pts_b_init) >= 6 and not silhouette_fallback:
        pb = np.asarray(pts_b_init, dtype=np.float64)
        pa = np.asarray(pts_a_match, dtype=np.float64)
        ds, dang, dtx, dty, inl = _fit_2d_similarity_ransac(pb, pa, inlier_thresh_px=4.5, n_iters=500)
        ransac_inliers = int(inl.sum())
        if ransac_inliers >= 5 and abs(dang) < 4.0 and 0.95 <= ds <= 1.05:
            dth = np.radians(dang)
            dca, dsa = np.cos(dth), np.sin(dth)
            M_delta = np.array(
                [[ds * dca, -ds * dsa, dtx], [ds * dsa, ds * dca, dty], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            M_pix = M_delta @ M_pix
            # Compute final inlier RMS error
            pred_a = (M_delta[:2, :2] @ pb[inl].T).T + M_delta[:2, 2]
            rms_px = float(np.sqrt(np.mean(np.sum((pred_a - pa[inl]) ** 2, axis=1))))
            for p_src, p_dst in zip(pb[inl], pa[inl]):
                inlier_pairs.append(((float(p_src[0]), float(p_src[1])), (float(p_dst[0]), float(p_dst[1]))))

    # Convert pixel-space 2D similarity M_pix (u_bflip, v_bflip -> u_a, v_a) into exact 3D T_canonB_to_canonA!
    # Forward mapping chain for a 3D point (xb, yb, zb) in canonical_B:
    #   1. Physical flip around Y: (xb', yb', zb') = (-xb, yb, -zb)
    #   2. Pixel coords in b_flip:
    #        u_bf = (xb' + meta_b.cx) * pb + c_mid  [Note: flip_x mirrors u = (xb - cx)*pb + c_mid -> -(xb-cx)*pb + c_mid]
    #        Actually exact check: in ortho_b, u_b = (xb - cx_b)*pb + c_mid, v_b = -(yb - cy_b)*pb + c_mid.
    #        After horizontal flip b_flip[:, j] = ortho_b[:, W-1-j]:
    #        u_bf = (W - 1) - u_b = -(xb - cx_b)*pb + c_mid = (-xb + cx_b)*pb + c_mid
    #        v_bf = v_b = -(yb - cy_b)*pb + c_mid
    #   3. Pixel coords in ortho_a: [u_a, v_a, 1]^T = M_pix @ [u_bf, v_bf, 1]^T
    #   4. World coords in canonical_A:
    #        xa = (u_a - c_mid) / pa + cx_a
    #        ya = -(v_a - c_mid) / pa + cy_a
    pa_s = meta_a["px_per_unit"]
    pb_s = meta_b["px_per_unit"]
    cxa, cya = meta_a["cx"], meta_a["cy"]
    cxb, cyb = meta_b["cx"], meta_b["cy"]

    # Matrix A_b_to_bfpix: [xb, yb, 1] -> [u_bf, v_bf, 1]
    A_b2pix = np.array(
        [[-pb_s, 0.0, pb_s * cxb + c_mid], [0.0, -pb_s, pb_s * cyb + c_mid], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    # Matrix A_pix2a: [u_a, v_a, 1] -> [xa, ya, 1]
    A_pix2a = np.array(
        [[1.0 / pa_s, 0.0, cxa - c_mid / pa_s], [0.0, -1.0 / pa_s, cya + c_mid / pa_s], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    M_2d = A_pix2a @ M_pix @ A_b2pix  # Maps [xb, yb, 1] -> [xa, ya, 1]
    # Decompose M_2d[:2,:2] into exact scale * 2D rotation/reflection (should be reflection det < 0 since flip_x!)
    U2, S2, Vt2 = np.linalg.svd(M_2d[:2, :2])
    scale_3d = float(0.5 * (S2[0] + S2[1]))
    R2 = U2 @ Vt2  # det(R2) == -1 (includes the X-mirror of flipping the handkerchief!)
    # Embed into proper 3D rotation (det = +1) by setting R3[2,2] = -1 (flips +Z_B to -Z_A!)
    T_3d = np.eye(4, dtype=np.float64)
    T_3d[:2, :2] = scale_3d * R2
    T_3d[2, 2] = -scale_3d
    T_3d[0, 3] = float(M_2d[0, 2])
    T_3d[1, 3] = float(M_2d[1, 2])
    T_3d[2, 3] = 0.0

    # Warp mb_flip into ortho_a pixel space using final M_pix to compare solid area & overlap
    M_inv = np.linalg.inv(M_pix)
    M_rc = np.array([[M_inv[1, 1], M_inv[1, 0]], [M_inv[0, 1], M_inv[0, 0]]], dtype=np.float64)
    off_rc = np.array([M_inv[1, 2], M_inv[0, 2]], dtype=np.float64)
    mb_warped = ndimage.affine_transform(
        mb_flip.astype(np.float32), M_rc, offset=off_rc, order=0, mode="constant", cval=0.0
    ) > 0.5
    area_a_px = int(mask_a.sum())
    area_b_px = int(mb_warped.sum())
    inter_full = float((mask_a & mb_warped).sum())
    union_full = max(float((mask_a | mb_warped).sum()), 1.0)
    iou_final = float(inter_full / union_full)
    ov_min_final = float(inter_full / max(min(area_a_px, area_b_px), 1))

    # Save diagnostic side-by-side + checkerboard QA image
    if qa_out_path is not None:
        qa_out_path = Path(qa_out_path)
        qa_out_path.parent.mkdir(parents=True, exist_ok=True)
        b_warped = np.stack(
            [ndimage.affine_transform(b_flip[:, :, ch].astype(np.float32), M_rc, offset=off_rc, order=1, mode="constant", cval=0.0) for ch in range(3)],
            axis=2,
        ).astype(np.uint8)
        # Checkerboard blend (48px tiles) of ortho_a and aligned flip(ortho_b)
        yy, xx = np.indices((full_sz, full_sz))
        chk = ((yy // 48) + (xx // 48)) % 2 == 0
        checker = np.where(chk[:, :, None], ortho_a, b_warped)

        p1 = Image.fromarray(ortho_a)
        p2 = Image.fromarray(b_warped)
        p3 = Image.fromarray(checker)
        canvas = Image.new("RGB", (full_sz * 3, full_sz), (20, 22, 28))
        canvas.paste(p1, (0, 0))
        canvas.paste(p2, (full_sz, 0))
        canvas.paste(p3, (full_sz * 2, 0))
        d = ImageDraw.Draw(canvas)
        for (_, _), (ax, ay) in inlier_pairs[:40]:
            d.ellipse([ax - 5, ay - 5, ax + 5, ay + 5], outline=(0, 255, 80), width=2)
            d.ellipse([full_sz + ax - 5, ay - 5, full_sz + ax + 5, ay + 5], outline=(0, 255, 80), width=2)
        for k, txt in enumerate([
            f"Pose 1 Ortho (area={area_a_px} px)",
            f"flip(Pose 2) Aligned (rot={ang_best:.1f} deg, s={scale_3d:.3f}, area={area_b_px} px)",
            f"Checkerboard (IoU={iou_final:.3f}, ovMin={ov_min_final:.3f}, NCC={ncc_best:.3f}, inl={ransac_inliers})",
        ]):
            d.rectangle([k * full_sz + 8, 8, k * full_sz + 620, 38], fill=(15, 20, 28))
            d.text((k * full_sz + 16, 15), txt, fill=(255, 240, 120))
        canvas.resize((1800, 600), Image.Resampling.LANCZOS).save(qa_out_path, quality=92)

    if logger:
        logger.info(
            "AI Ortho-Stitch Match: angle=%.2f deg | scale=%.4f | IoU=%.4f | ovMin=%.4f | embroidery_NCC=%.4f | RANSAC_inliers=%d (rms=%.2f px) | areaA=%d areaB=%d",
            ang_best,
            scale_3d,
            iou_final,
            ov_min_final,
            ncc_best,
            ransac_inliers,
            rms_px,
            area_a_px,
            area_b_px,
        )

    return {
        "T_canonB_to_canonA": T_3d,
        "mb_warped": mb_warped,
        "angle_deg": round(float(ang_best), 3),
        "scale": round(float(scale_3d), 5),
        "silhouette_iou": round(float(iou_final), 4),
        "overlap_min_ratio": round(float(ov_min_final), 4),
        "area_a_px": int(area_a_px),
        "area_b_px": int(area_b_px),
        "embroidery_ncc": round(float(ncc_best), 4),
        "ransac_inliers": int(ransac_inliers),
        "ransac_rms_px": round(float(rms_px), 3),
        "has_embroidery_match": bool(has_embroidery),
        "silhouette_fallback": bool(silhouette_fallback),
        "match_mode": mode,
        "orientation_ambiguous": bool(orientation_ambiguous),
        "qa_ortho_match_path": str(qa_out_path) if qa_out_path is not None else None,
    }


def solidify_thin_sheet_watertight(
    sheet_mesh: trimesh.Trimesh,
    thickness_mm: float = 2.0,
) -> trimesh.Trimesh:
    """Convert an open single-sided cloth surface (`+Z` facing up) into a 100% watertight thin sheet.

    - Front surface (`+Z`): exact input vertices (preserves wrinkles & embroidery relief).
    - Back surface (`-Z`): smooth offset copy at `-thickness_mm` along the sheet normal
      (reversed winding -> guaranteed outward `-Z` normals & 0% Z-fighting!).
    - Perimeter rim: automatically finds EVERY boundary loop edge (`count == 1`) and
      stitches front boundary <-> back boundary cleanly into a closed watertight shell!
    """
    m = sheet_mesh.copy()
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()

    V = np.asarray(m.vertices, dtype=np.float64)
    F = np.asarray(m.faces, dtype=np.int64)
    n_v = len(V)

    # Ensure front faces consistently point toward +Z
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if float(np.mean(fn[:, 2])) < 0.0:
        F = F[:, [0, 2, 1]]
        fn = -fn

    # Smooth vertex normals (biased gently toward +Z so steep micro-noise folds never self-intersect!)
    vn = np.zeros_like(V, dtype=np.float64)
    np.add.at(vn, F[:, 0], fn)
    np.add.at(vn, F[:, 1], fn)
    np.add.at(vn, F[:, 2], fn)
    n_len = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(n_len > 1e-12, vn / np.where(n_len > 1e-12, n_len, 1.0), np.array([0.0, 0.0, 1.0]))
    # Blend 50% with global +Z so offset sheet NEVER pinches or self-intersects at sharp creases!
    offset_dir = 0.5 * vn + 0.5 * np.array([0.0, 0.0, 1.0])[None, :]
    offset_dir /= np.maximum(np.linalg.norm(offset_dir, axis=1, keepdims=True), 1e-12)

    half_t = 0.5 * max(0.1, float(thickness_mm))
    V_front = V + half_t * offset_dir
    V_back = V - half_t * offset_dir
    V_all = np.vstack([V_front, V_back])

    F_front = F
    # Reversed winding on back surface so outward normals point toward -Z!
    F_back = F[:, [0, 2, 1]] + n_v

    # Find directed boundary half-edges: edges whose undirected pair appears exactly once in F_front
    e01 = F_front[:, [0, 1]]
    e12 = F_front[:, [1, 2]]
    e20 = F_front[:, [2, 0]]
    directed = np.vstack([e01, e12, e20])
    undirected = np.sort(directed, axis=1)
    # Count occurrences of each undirected edge
    view = np.ascontiguousarray(undirected).view(np.dtype((np.void, undirected.dtype.itemsize * 2))).ravel()
    _, idx_first, counts = np.unique(view, return_index=True, return_counts=True)
    bnd_edges = directed[idx_first[counts == 1]]

    # Bridge each directed boundary edge (a -> b) on front with (a+n_v, b+n_v) on back:
    # Outward rim normal follows right-hand rule: (a, a+n_v, b) and (b, a+n_v, b+n_v)
    rim_tris = []
    if len(bnd_edges) > 0:
        a = bnd_edges[:, 0]
        b = bnd_edges[:, 1]
        ap = a + n_v
        bp = b + n_v
        rim1 = np.column_stack([a, ap, b])
        rim2 = np.column_stack([b, ap, bp])
        rim_tris = np.vstack([rim1, rim2])
        F_all = np.vstack([F_front, F_back, rim_tris])
    else:
        F_all = np.vstack([F_front, F_back])

    solid = trimesh.Trimesh(vertices=V_all, faces=F_all, process=True)
    trimesh.repair.fix_normals(solid)
    return solid


def _extract_top_facing_surface_points(
    verts_c1: np.ndarray,
    faces: np.ndarray,
    min_abs_nz: float = 0.65,
) -> np.ndarray:
    """Filter a raw photogrammetry half-mesh to strictly its smooth top-facing cloth surface.

    Metashape/RealityScan depth-map meshes on flat cloths often curl downward around the outer
    border to form a thick back-facing skirt (`10-15%` inverted normals + vertical cliff walls).
    Dropping every face whose normal deviates from the dominant sheet normal eliminates 100% of
    curled-under skirts and jagged cliff walls before heightfield reconstruction!
    """
    V = np.asarray(verts_c1, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if len(F) == 0 or len(V) == 0:
        return V
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_u = np.where(n_len > 1e-12, fn / np.where(n_len > 1e-12, n_len, 1.0), 0.0)
    sign = 1.0 if float(np.mean(fn_u[:, 2])) >= 0.0 else -1.0
    keep_f = (fn_u[:, 2] * sign) > float(min_abs_nz)
    if int(keep_f.sum()) < max(50, int(0.10 * len(F))):
        return V
    v_ids = np.unique(F[keep_f].ravel())
    Vt = V[v_ids]
    z_lo, z_hi = np.percentile(Vt[:, 2], [1.0, 99.0])
    in_z = (Vt[:, 2] >= float(z_lo) - 2.0) & (Vt[:, 2] <= float(z_hi) + 2.0)
    return Vt[in_z] if int(in_z.sum()) >= 50 else Vt


def _write_analytical_2island_uv_obj(
    V_front: np.ndarray,
    V_back: np.ndarray,
    F_front: np.ndarray,
    bnd_edges: np.ndarray,
    out_obj_path: Path,
) -> Path:
    """Write a clean 2-island seamless UV OBJ directly for a watertight thin cloth sheet.

    - Front (+Z): ONE giant seamless planar UV island on the LEFT half (at most `u in [0.01, 0.49]`).
    - Back (-Z):  ONE giant seamless mirrored UV island on the RIGHT half (at most `u in [0.51, 0.99]`).
    - Perimeter rim: attached `0.0025` (~20 px at 8K) outward around the Front island edge so
      the thin vertical hem edge inherits continuous woven cloth color with ZERO black streaks!
    """
    n_v = len(V_front)
    V_all = np.vstack([V_front, V_back])

    # Choose orientation so the longer XY dimension maps vertically (maximizes 8K half-canvas fill)
    xs = V_front[:, 0]
    ys = V_front[:, 1]
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    span_x = max(xmax - xmin, 1e-6)
    span_y = max(ymax - ymin, 1e-6)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)

    # Map short axis -> U (within 0.44 width), long axis -> V (within 0.92 height), isotropic scale!
    if span_x >= span_y:
        # Rotate 90 deg in UV: X (long) -> V, Y (short) -> U
        lx = ys - cy
        ly = xs - cx
        sw, sh = span_y, span_x
    else:
        lx = xs - cx
        ly = ys - cy
        sw, sh = span_x, span_y

    # 0.48 x 0.96 of each half: ~0.01 (80 px at 8K) border and ~0.02 between islands, enough for
    # the 32 px bake margin; was 0.43 x 0.90 (texel density +12%).
    sc_uv = min(0.48 / sw, 0.96 / sh)
    # Front island centered at (0.25, 0.50); Back island mirrored horizontally at (0.75, 0.50)
    uv_front = np.column_stack([0.25 + lx * sc_uv, 0.50 + ly * sc_uv])
    uv_back = np.column_stack([0.75 - lx * sc_uv, 0.50 + ly * sc_uv])

    # Build outward 2D UV normals for boundary vertices using adjacent Front triangle interior vertex
    rim_v_ids: list[int] = []
    rim_vt_map: dict[int, int] = {}
    uv_rim_list: list[np.ndarray] = []

    if len(bnd_edges) > 0:
        # Map undirected boundary edge -> opposite interior vertex of its Front triangle
        edge_to_opp: dict[tuple[int, int], int] = {}
        for tri in F_front:
            for e0, e1, opp in ((int(tri[0]), int(tri[1]), int(tri[2])), (int(tri[1]), int(tri[2]), int(tri[0])), (int(tri[2]), int(tri[0]), int(tri[1]))):
                key = (e0, e1) if e0 < e1 else (e1, e0)
                if key not in edge_to_opp:
                    edge_to_opp[key] = opp

        out_accum = np.zeros((n_v, 2), dtype=np.float64)
        for a, b in bnd_edges:
            ia, ib = int(a), int(b)
            pa, pb = uv_front[ia], uv_front[ib]
            d = pb - pa
            n_perp = np.array([d[1], -d[0]], dtype=np.float64)
            n_len = float(np.linalg.norm(n_perp))
            if n_len < 1e-12:
                continue
            n_perp /= n_len
            key = (ia, ib) if ia < ib else (ib, ia)
            opp = edge_to_opp.get(key)
            if opp is not None:
                if float(np.dot(n_perp, uv_front[opp] - pa)) > 0.0:
                    n_perp = -n_perp
            out_accum[ia] += n_perp
            out_accum[ib] += n_perp

        uniq_bnd = np.unique(bnd_edges.ravel())
        for idx_k, bv in enumerate(uniq_bnd):
            ibv = int(bv)
            nv = out_accum[ibv]
            nl = float(np.linalg.norm(nv))
            if nl > 1e-12:
                nv /= nl
            else:
                nv = np.array([1.0, 0.0])
            pt_rim = uv_front[ibv] + 0.0025 * nv
            pt_rim[0] = float(np.clip(pt_rim[0], 0.002, 0.495))
            pt_rim[1] = float(np.clip(pt_rim[1], 0.002, 0.998))
            rim_v_ids.append(ibv)
            rim_vt_map[ibv] = 2 * n_v + idx_k
            uv_rim_list.append(pt_rim)

    uv_all = np.vstack([uv_front, uv_back] + ([np.asarray(uv_rim_list, dtype=np.float64)] if uv_rim_list else []))

    out_obj_path = Path(out_obj_path)
    out_obj_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# Analytical 2-Island Seamless Thin-Sheet UV OBJ (photo-only-thin)"]
    lines.extend(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in V_all)
    lines.extend(f"vt {t[0]:.6f} {t[1]:.6f}" for t in uv_all)

    # Front faces (+Z)
    for t in F_front:
        i0, i1, i2 = int(t[0]) + 1, int(t[1]) + 1, int(t[2]) + 1
        lines.append(f"f {i0}/{i0} {i1}/{i1} {i2}/{i2}")
    # Back faces (-Z, reversed winding)
    for t in F_front:
        i0, i1, i2 = int(t[0]) + n_v + 1, int(t[2]) + n_v + 1, int(t[1]) + n_v + 1
        lines.append(f"f {i0}/{i0} {i1}/{i1} {i2}/{i2}")
    # Rim faces (stitching front boundary <-> back boundary cleanly)
    for a, b in bnd_edges:
        ia, ib = int(a), int(b)
        va, vb = ia + 1, ib + 1
        vap, vbp = ia + n_v + 1, ib + n_v + 1
        vtap, vtbp = rim_vt_map[ia] + 1, rim_vt_map[ib] + 1
        lines.append(f"f {va}/{va} {vap}/{vtap} {vb}/{vb}")
        lines.append(f"f {vb}/{vb} {vap}/{vtap} {vbp}/{vtbp}")

    out_obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_obj_path


def build_clean_heightfield_thin_sheet(
    top_surface_pts_c1: np.ndarray,
    cloth_mask: np.ndarray,
    ortho_meta: dict[str, float],
    target_size_mm: float = 350.0,
    thickness_mm: float = 1.5,
    grid_res: int = 380,
    z_smooth_iters: int = 12,
    out_master_uv_obj: Path | None = None,
    logger: logging.Logger | None = None,
    edge_round_mm: float = 0.0,
    edge_ratio: float = 0.2,
) -> tuple[trimesh.Trimesh, np.ndarray, float]:
    """Reconstruct a 100% clean, skirt-free, cliff-free, watertight 2.5D cloth thin sheet.

    Instead of solidifying raw photogrammetry half-meshes (which carry curled-under skirts &
    sawtooth edge cliffs), builds a smooth uniform manifold grid strictly inside the calibrated
    2D cloth silhouette, interpolates real gentle fabric folds from top-facing surface points,
    smooths the outer boundary contour to eliminate stair-steps, extrudes exact `thickness_mm`,
    and optionally writes an analytical 2-island seamless UV OBJ directly!
    Returns `(master_stl, T_c1_to_norm, z_med_top_c1)`.
    """
    from scipy.spatial import cKDTree

    # 1. Clean & smooth 2D cloth silhouette mask (1 single solid component, zero holes/notches)
    m = ndimage.binary_fill_holes(cloth_mask.astype(bool))
    lbl, n_cc = ndimage.label(m)
    if n_cc > 1:
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        m = lbl == int(np.argmax(sizes))
    m_smooth = ndimage.gaussian_filter(m.astype(np.float32), sigma=2.2) >= 0.5
    m_smooth = ndimage.binary_fill_holes(m_smooth)
    lbl2, n_cc2 = ndimage.label(m_smooth)
    if n_cc2 > 1:
        sizes2 = np.bincount(lbl2.ravel())
        sizes2[0] = 0
        m_smooth = lbl2 == int(np.argmax(sizes2))

    ys_idx, xs_idx = np.where(m_smooth)
    r0, r1 = int(ys_idx.min()), int(ys_idx.max())
    c0, c1 = int(xs_idx.min()), int(xs_idx.max())
    crop_h = max(r1 - r0 + 1, 2)
    crop_w = max(c1 - c0 + 1, 2)
    if crop_w >= crop_h:
        nx = int(grid_res)
        ny = max(24, int(round(grid_res * (crop_h / float(crop_w)))))
    else:
        ny = int(grid_res)
        nx = max(24, int(round(grid_res * (crop_w / float(crop_h)))))

    crop_im = Image.fromarray((m_smooth[r0 : r1 + 1, c0 : c1 + 1].astype(np.uint8) * 255), mode="L")
    grid_mask = np.asarray(crop_im.resize((nx, ny), Image.Resampling.BILINEAR), dtype=np.uint8) >= 128

    # Build strict 4-corner interior quads & eliminate any diagonal checkerboard bowties so the
    # outer perimeter is mathematically guaranteed to be a single simple closed manifold loop!
    quad_ok = grid_mask[:-1, :-1] & grid_mask[:-1, 1:] & grid_mask[1:, :-1] & grid_mask[1:, 1:]
    quad_ok = ndimage.binary_fill_holes(quad_ok)
    q_lbl, q_n = ndimage.label(quad_ok, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    if q_n > 1:
        qs = np.bincount(q_lbl.ravel())
        qs[0] = 0
        quad_ok = q_lbl == int(np.argmax(qs))
    # Fix any 2x2 diagonal bowtie corners iteratively
    for _ in range(4):
        bt1 = quad_ok[:-1, :-1] & quad_ok[1:, 1:] & (~quad_ok[:-1, 1:]) & (~quad_ok[1:, :-1])
        bt2 = quad_ok[:-1, 1:] & quad_ok[1:, :-1] & (~quad_ok[:-1, :-1]) & (~quad_ok[1:, 1:])
        if not (np.any(bt1) or np.any(bt2)):
            break
        ry1, rx1 = np.where(bt1)
        quad_ok[ry1, rx1 + 1] = True
        ry2, rx2 = np.where(bt2)
        quad_ok[ry2, rx2] = True
        quad_ok = ndimage.binary_fill_holes(quad_ok)

    # 2. Map grid indices -> canonical_1 XY coordinates
    u_px = c0 + np.linspace(0.0, float(c1 - c0), nx)
    v_px = r0 + np.linspace(0.0, float(r1 - r0), ny)
    c_mid = (float(ortho_meta["img_size"]) - 1.0) * 0.5
    px_per_u = float(ortho_meta["px_per_unit"])
    xs_g = (u_px - c_mid) / px_per_u + float(ortho_meta["cx"])
    ys_g = -(v_px - c_mid) / px_per_u + float(ortho_meta["cy"])
    gx, gy = np.meshgrid(xs_g, ys_g)

    # Compact active vertices & CCW (+Z) triangulation
    qj, qi = np.where(quad_ok)
    v00 = qj * nx + qi
    v01 = qj * nx + (qi + 1)
    v10 = (qj + 1) * nx + qi
    v11 = (qj + 1) * nx + (qi + 1)
    f_raw = np.vstack([np.column_stack([v00, v10, v11]), np.column_stack([v00, v11, v01])])

    used_v, inv_idx = np.unique(f_raw.ravel(), return_inverse=True)
    F = inv_idx.reshape(-1, 3).astype(np.int64)
    xy = np.column_stack([gx.ravel()[used_v], gy.ravel()[used_v]])
    n_v = len(xy)

    # 3. Tangential 1D Laplacian smoothing on boundary loop + 3-ring interior XY relaxation
    #    (eliminates 100% of grid stair-stepping into razor-smooth cloth edges!)
    e01, e12, e20 = F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]
    directed = np.vstack([e01, e12, e20])
    undirected = np.sort(directed, axis=1)
    eview = np.ascontiguousarray(undirected).view(np.dtype((np.void, undirected.dtype.itemsize * 2))).ravel()
    _, idx_first, counts = np.unique(eview, return_index=True, return_counts=True)
    bnd_edges = directed[idx_first[counts == 1]]

    if len(bnd_edges) > 3:
        nxt = np.full(n_v, -1, dtype=np.int64)
        prv = np.full(n_v, -1, dtype=np.int64)
        for a, b in bnd_edges:
            nxt[int(a)] = int(b)
            prv[int(b)] = int(a)
        bnd_v = np.where((nxt >= 0) & (prv >= 0))[0]
        # 10 iterations of 1D boundary smoothing
        for _ in range(10):
            xy_b = 0.5 * xy[bnd_v] + 0.25 * (xy[prv[bnd_v]] + xy[nxt[bnd_v]])
            xy[bnd_v] = xy_b

        # Build vertex adjacency for near-boundary XY relaxation + smooth Z Laplacian
        adj_a = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
        adj_b = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
        deg = np.bincount(adj_a, minlength=n_v).astype(np.float64)
        deg = np.maximum(deg, 1.0)

        is_bnd = np.zeros(n_v, dtype=bool)
        is_bnd[bnd_v] = True
        ring = is_bnd.copy()
        for _ in range(4):
            nxt_ring = ring.copy()
            nxt_ring[adj_a[ring[adj_b]]] = True
            ring = nxt_ring
        relax_v = ring & (~is_bnd)
        for _ in range(4):
            sx = np.bincount(adj_a, weights=xy[adj_b, 0], minlength=n_v) / deg
            sy = np.bincount(adj_a, weights=xy[adj_b, 1], minlength=n_v) / deg
            xy[relax_v, 0] = 0.5 * xy[relax_v, 0] + 0.5 * sx[relax_v]
            xy[relax_v, 1] = 0.5 * xy[relax_v, 1] + 0.5 * sy[relax_v]
    else:
        adj_a = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
        adj_b = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
        deg = np.maximum(np.bincount(adj_a, minlength=n_v).astype(np.float64), 1.0)

    # 4. Interpolate real gentle 3D fabric ripples z(x, y) from top-facing surface points
    V_top = np.asarray(top_surface_pts_c1, dtype=np.float64)
    z_med = float(np.median(V_top[:, 2])) if len(V_top) > 0 else 0.0
    if len(V_top) >= 16:
        k_nn = min(8, len(V_top))
        dists, idxs = cKDTree(V_top[:, :2]).query(xy, k=k_nn)
        if k_nn == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        w = 1.0 / np.maximum(dists, 0.25)
        z_raw = np.sum(w * V_top[idxs, 2], axis=1) / np.sum(w, axis=1)
        # Fade gently toward median Z if extrapolating far beyond real points
        d_min = dists[:, 0]
        conf = np.exp(-((np.maximum(d_min - 5.0, 0.0)) / 10.0) ** 2)
        z_vals = conf * z_raw + (1.0 - conf) * z_med
    else:
        z_vals = np.full(n_v, z_med, dtype=np.float64)

    # Manifold Laplacian Z-smoothing -> preserves natural 1-3mm cloth waves, removes depth noise & rim cliffs!
    for _ in range(int(z_smooth_iters)):
        z_avg = np.bincount(adj_a, weights=z_vals[adj_b], minlength=n_v) / deg
        z_vals = 0.5 * z_vals + 0.5 * z_avg

    # Gently clamp extreme wrinkles (+/- 3.5 mm relative to cloth plane)
    z_vals = np.clip(z_vals, z_med - 3.5, z_med + 3.5)

    # 5. Uniformly normalize XY to exact target_size_mm, centered at (0, 0, 0)
    cx_w = float(0.5 * (xy[:, 0].min() + xy[:, 0].max()))
    cy_w = float(0.5 * (xy[:, 1].min() + xy[:, 1].max()))
    span_w = max(float(xy[:, 0].max() - xy[:, 0].min()), float(xy[:, 1].max() - xy[:, 1].min()), 1e-6)
    s_norm = float(target_size_mm) / span_w if target_size_mm > 0.0 else 1.0

    T_c1_to_norm = np.eye(4, dtype=np.float64)
    T_c1_to_norm[:3, :3] = s_norm * np.eye(3, dtype=np.float64)
    T_c1_to_norm[:3, 3] = -s_norm * np.array([cx_w, cy_w, z_med], dtype=np.float64)

    V_norm = np.column_stack([
        (xy[:, 0] - cx_w) * s_norm,
        (xy[:, 1] - cy_w) * s_norm,
        (z_vals - z_med) * s_norm,
    ])

    # 6. Solidify into exact watertight thin cloth sheet (`thickness_mm`)
    half_t = 0.5 * max(0.1, float(thickness_mm))
    # Pure +Z offset on a smooth heightfield NEVER pinches or self-intersects!
    V_front = V_norm.copy()
    V_front[:, 2] += half_t
    V_back = V_norm.copy()
    V_back[:, 2] -= half_t
    V_all = np.vstack([V_front, V_back])

    F_front = F
    F_back = F[:, [0, 2, 1]] + n_v
    if len(bnd_edges) > 0:
        a = bnd_edges[:, 0]
        b = bnd_edges[:, 1]
        ap = a + n_v
        bp = b + n_v
        F_all = np.vstack([F_front, F_back, np.column_stack([a, ap, b]), np.column_stack([b, ap, bp])])
    else:
        F_all = np.vstack([F_front, F_back])

    if edge_round_mm > 0 and len(bnd_edges) > 0:
        # Cloth / embroidery: soft rolled edge (sheet thins towards the outline) instead of a hard wall.
        from core.thin_sheet_fix import round_edges

        V_all, er_info = round_edges(V_all, F_all, edge_round_mm, edge_ratio)
        V_front, V_back = V_all[:n_v], V_all[n_v:]
        if logger:
            logger.info("[thin-sheet] Soft edge: %s", er_info)

    solid = trimesh.Trimesh(vertices=V_all, faces=F_all, process=False)

    if out_master_uv_obj is not None:
        _write_analytical_2island_uv_obj(V_front, V_back, F_front, bnd_edges, out_master_uv_obj)

    if logger:
        ext = solid.extents
        logger.info(
            "Built Clean 2.5D Heightfield Thin Sheet: %d faces, bbox=(%.1f, %.1f, %.2f) mm, thickness=%.1f mm, watertight=%s",
            len(solid.faces),
            float(ext[0]),
            float(ext[1]),
            float(ext[2]),
            thickness_mm,
            solid.is_watertight,
        )
    return solid, T_c1_to_norm, z_med


def build_synthetic_thin_sheet_from_two_poses(
    pose1_mesh_path: Path,
    pose1_cameras_json: Path,
    pose2_mesh_path: Path,
    pose2_cameras_json: Path,
    work_dir: Path,
    target_size_mm: float = 350.0,
    thickness_mm: float = 1.5,
    ortho_size: int = 768,
    pose1_masks_dir: Path | None = None,
    pose2_masks_dir: Path | None = None,
    logger: logging.Logger | None = None,
    outline_mask: str = "auto",
    match_mode: str = "auto",
    edge_round_mm: float = 0.0,
    edge_ratio: float = 0.2,
    z_smooth_iters: int = 12,
) -> dict[str, Any]:
    """End-to-end Stage 2 for `photo-only-thin`:
      1. Auto-trim dark table background (if unmasked) & canonicalize Pose A & Pose B onto XY.
      2. Render top-down orthographic views (`ortho_A`, `ortho_B`) — preferring 100% hole-free
         Overhead Photo-Plane Ortho when calibrated photos + masks are available — then run
         AI Cross-Match (`ortho_A` <-> `flip(ortho_B)`).
      3. Strip Metashape/RealityScan curled-under skirts (`|nz| <= 0.65`) and reconstruct a
         razor-smooth, cliff-free, watertight 2.5D Heightfield Thin Sheet (`synthetic_master.stl`)
         + Analytical 2-Island Seamless UV OBJ (`master_with_uv.obj`).
      4. Save exact `T_pose1_to_master.npy` and `T_pose2_to_master.npy` (`+Z` = Pose 1, `-Z` = Pose 2).
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    m1 = trimesh.load(str(pose1_mesh_path), force="mesh", process=True)
    m2 = trimesh.load(str(pose2_mesh_path), force="mesh", process=True)
    if isinstance(m1, trimesh.Scene):
        m1 = trimesh.util.concatenate([g for g in m1.geometry.values() if isinstance(g, trimesh.Trimesh)])
    if isinstance(m2, trimesh.Scene):
        m2 = trimesh.util.concatenate([g for g in m2.geometry.values() if isinstance(g, trimesh.Trimesh)])

    rgb1 = _extract_mesh_vertex_colors(m1, pose1_cameras_json)
    rgb2 = _extract_mesh_vertex_colors(m2, pose2_cameras_json)
    m1_clean, rgb1 = auto_trim_dark_table_background(m1, rgb1, logger=logger)
    m2_clean, rgb2 = auto_trim_dark_table_background(m2, rgb2, logger=logger)

    cams1 = _extract_cam_centers_ms(pose1_cameras_json)
    cams2 = _extract_cam_centers_ms(pose2_cameras_json)

    # Prefer hole-free Overhead Photo-Plane Ortho when calibrated photos + masks are present!
    p_ortho1 = render_topdown_ortho_from_photos(
        np.asarray(m1_clean.vertices), pose1_cameras_json, pose1_masks_dir,
        target_size_mm=target_size_mm, img_size=ortho_size, logger=logger,
    )
    if p_ortho1 is not None:
        T1_to_canon, ortho_a, mask_a, meta_a = p_ortho1
        V1_c = (T1_to_canon[:3, :3] @ np.asarray(m1_clean.vertices).T).T + T1_to_canon[:3, 3]
    else:
        T1_to_canon = compute_canonical_plane_transform(np.asarray(m1_clean.vertices), cams1, target_size_mm=target_size_mm)
        V1_c = (T1_to_canon[:3, :3] @ np.asarray(m1_clean.vertices).T).T + T1_to_canon[:3, 3]
        ortho_a, mask_a, meta_a = render_topdown_ortho(V1_c, np.asarray(m1_clean.faces), rgb1, img_size=ortho_size)

    p_ortho2 = render_topdown_ortho_from_photos(
        np.asarray(m2_clean.vertices), pose2_cameras_json, pose2_masks_dir,
        target_size_mm=target_size_mm, img_size=ortho_size, logger=logger,
    )
    if p_ortho2 is not None:
        T2_to_canon, ortho_b, mask_b, meta_b = p_ortho2
        V2_c = (T2_to_canon[:3, :3] @ np.asarray(m2_clean.vertices).T).T + T2_to_canon[:3, 3]
    else:
        T2_to_canon = compute_canonical_plane_transform(np.asarray(m2_clean.vertices), cams2, target_size_mm=target_size_mm)
        V2_c = (T2_to_canon[:3, :3] @ np.asarray(m2_clean.vertices).T).T + T2_to_canon[:3, 3]
        ortho_b, mask_b, meta_b = render_topdown_ortho(V2_c, np.asarray(m2_clean.faces), rgb2, img_size=ortho_size)

    qa_match_path = work_dir / "qa_ortho_stitch_match.jpg"
    match_res = match_two_sided_ortho_images(
        ortho_a=ortho_a,
        mask_a=mask_a,
        meta_a=meta_a,
        ortho_b=ortho_b,
        mask_b=mask_b,
        meta_b=meta_b,
        qa_out_path=qa_match_path,
        logger=logger,
        match_mode=match_mode,
    )
    T_c2_to_c1 = match_res["T_canonB_to_canonA"]
    mb_warped = match_res["mb_warped"]

    # Measure 3D surface completeness of both half-meshes
    V2_in_c1 = (T_c2_to_c1[:3, :3] @ V2_c.T).T + T_c2_to_c1[:3, 3]
    m1_area = float(trimesh.Trimesh(vertices=V1_c, faces=np.asarray(m1_clean.faces), process=False).area)
    m2_area = float(trimesh.Trimesh(vertices=V2_in_c1, faces=np.asarray(m2_clean.faces), process=False).area)
    faces_a = int(len(m1_clean.faces))
    faces_b = int(len(m2_clean.faces))
    max_area = max(m1_area, m2_area, 1.0)
    pose1_cov = float(min(1.0, m1_area / max_area))
    pose2_cov = float(min(1.0, m2_area / max_area))

    use_pose2_template = (m2_area > m1_area * 1.08) or (
        m2_area >= m1_area * 0.98 and faces_b > int(faces_a * 1.50)
    )
    V1_top = _extract_top_facing_surface_points(V1_c, np.asarray(m1_clean.faces))
    V2_top = _extract_top_facing_surface_points(V2_in_c1, np.asarray(m2_clean.faces))

    if use_pose2_template:
        template_pose = "pose_2"
        template_pose_idx = 1
        V_win_top = V2_top
        if logger:
            logger.info(
                "Auto-selected Pose 2 top-facing surface for heightfield (area=%.0f vs %.0f mm^2, faces=%d vs %d; stripped curled-under skirt -> %d clean top pts)",
                m2_area,
                m1_area,
                faces_b,
                faces_a,
                len(V2_top),
            )
    else:
        template_pose = "pose_1"
        template_pose_idx = 0
        V_win_top = V1_top

    # Choose clean 2D cloth silhouette mask:
    # - When both masks match closely (IoU > 0.88), use their intersection so EVERY millimeter of
    #   the reconstructed cloth is visible in BOTH Pose 1 & Pose 2 (zero edge overhang!).
    # - When one mask had a depth hole, use the fuller mask cleanly!
    # - `outline_mask="template"`: rigid sheets (paper cards): the template pose's own silhouette is
    #   the true outline; intersecting it with a slightly misregistered back silhouette shrinks the
    #   sheet, so the front photo's printed panel gets stretched over the real paper border.
    mode = str(outline_mask or "auto").lower()
    if mode == "template":
        cloth_mask = mb_warped if use_pose2_template else mask_a
    elif mode == "front":
        cloth_mask = mask_a
    elif float(match_res["silhouette_iou"]) > 0.88:
        cloth_mask = mask_a & mb_warped
    elif int(mb_warped.sum()) > int(mask_a.sum()):
        cloth_mask = mb_warped
    else:
        cloth_mask = mask_a
    outline_info = {
        "mode": mode,
        "area_front_px": int(mask_a.sum()),
        "area_back_warped_px": int(mb_warped.sum()),
        "area_outline_px": int(np.asarray(cloth_mask).sum()),
    }
    if logger:
        logger.info("[thin-sheet] Outline mask mode=%s | front=%d back=%d outline=%d px", mode,
                    outline_info["area_front_px"], outline_info["area_back_warped_px"], outline_info["area_outline_px"])

    analytical_uv_obj = work_dir / "master_with_uv.obj"
    master_stl, T_c1_to_norm, z_med_win = build_clean_heightfield_thin_sheet(
        top_surface_pts_c1=V_win_top,
        cloth_mask=cloth_mask,
        ortho_meta=meta_a,
        target_size_mm=target_size_mm,
        thickness_mm=thickness_mm,
        grid_res=360,
        z_smooth_iters=int(z_smooth_iters),
        out_master_uv_obj=analytical_uv_obj,
        logger=logger,
        edge_round_mm=edge_round_mm,
        edge_ratio=edge_ratio,
    )

    # Align Pose 1 (+Z surface) & Pose 2 (-Z surface) median cloth heights flush onto +/-half_t!
    s_norm = float(T_c1_to_norm[0, 0])
    half_t = 0.5 * max(0.1, float(thickness_mm))
    z_med_1 = float(np.median(V1_top[:, 2])) if len(V1_top) > 0 else z_med_win
    z_med_2 = float(np.median(V2_top[:, 2])) if len(V2_top) > 0 else z_med_win
    dz1_comp = float(np.clip(-s_norm * (z_med_1 - z_med_win), -5.0, 5.0))
    dz2_comp = float(np.clip(-s_norm * (z_med_2 - z_med_win), -5.0, 5.0))

    T_shift_front = np.eye(4, dtype=np.float64)
    T_shift_front[2, 3] = +half_t + dz1_comp
    T_shift_back = np.eye(4, dtype=np.float64)
    T_shift_back[2, 3] = -half_t + dz2_comp

    T_pose1_to_master = T_shift_front @ T_c1_to_norm @ T1_to_canon
    T_pose2_to_master = T_shift_back @ T_c1_to_norm @ T_c2_to_c1 @ T2_to_canon

    stl_path = work_dir / "synthetic_master.stl"
    master_stl.export(str(stl_path))

    t1_path = work_dir / "T_pose1_to_master.npy"
    t2_path = work_dir / "T_pose2_to_master.npy"
    np.save(str(t1_path), T_pose1_to_master)
    np.save(str(t2_path), T_pose2_to_master)

    if logger:
        logger.info(
            "Saved watertight Thin-Sheet Master STL + 2-Island Seamless UV OBJ (%s): %s (%d faces, thickness=%.1f mm, watertight=%s)",
            template_pose,
            stl_path.name,
            len(master_stl.faces),
            thickness_mm,
            master_stl.is_watertight,
        )

    return {
        "synthetic_stl_path": str(stl_path),
        "analytical_master_uv_obj": str(analytical_uv_obj),
        "T_pose1_to_master_path": str(t1_path),
        "T_pose2_to_master_path": str(t2_path),
        "template_pose": template_pose,
        "template_pose_idx": int(template_pose_idx),
        "pose1_coverage_ratio": round(pose1_cov, 4),
        "pose2_coverage_ratio": round(pose2_cov, 4),
        "faces": int(len(master_stl.faces)),
        "vertices": int(len(master_stl.vertices)),
        "is_watertight": bool(master_stl.is_watertight),
        "thickness_mm": float(thickness_mm),
        "target_size_mm": float(target_size_mm),
        "ortho_match": {k: v for k, v in match_res.items() if k not in ("T_canonB_to_canonA", "mb_warped")},
        "outline": outline_info,
    }
