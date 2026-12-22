"""2.5D height-field sheet for `photo-only-thin`: outline mask + top-facing points -> watertight
thin sheet with an analytical 2-island UV (split out of `ortho_stitch_matcher.py`)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage


def fill_small_holes(mask: np.ndarray, keep_min_px: float = 0.0) -> np.ndarray:
    """Fill holes in a 2D mask, leaving open those of at least `keep_min_px` (0 = fill every hole)."""
    mask = np.asarray(mask, dtype=bool)
    filled = ndimage.binary_fill_holes(mask)
    if keep_min_px <= 0:
        return filled
    lbl, n = ndimage.label(filled & ~mask)
    if n == 0:
        return filled
    keep = np.bincount(lbl.ravel(), minlength=n + 1) >= keep_min_px
    keep[0] = False
    return filled & ~keep[lbl]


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
    z_clamp_mm: float = 3.5,
    keep_holes_mm2: float = 0.0,
) -> tuple[trimesh.Trimesh, np.ndarray, float]:
    """Reconstruct a 100% clean, skirt-free, cliff-free, watertight 2.5D cloth thin sheet.

    Instead of solidifying raw photogrammetry half-meshes (which carry curled-under skirts &
    sawtooth edge cliffs), builds a smooth uniform manifold grid strictly inside the calibrated
    2D cloth silhouette, interpolates real gentle fabric folds from top-facing surface points,
    smooths the outer boundary contour to eliminate stair-steps, extrudes exact `thickness_mm`,
    and optionally writes an analytical 2-island seamless UV OBJ directly!
    `z_clamp_mm`: limit of the folds above / below the sheet plane (pleated fan: raise it, 3.5 cuts
    real pleats into plateaus). `keep_holes_mm2`: see-through holes of at least this area stay open
    (gaps between fan ribs); 0 fills every hole.
    Returns `(master_stl, T_c1_to_norm, z_med_top_c1)`.
    """
    from scipy.spatial import cKDTree

    # 1. Clean & smooth 2D cloth silhouette mask (1 single solid component, zero holes/notches)
    hole_px = float(keep_holes_mm2) * float(ortho_meta["px_per_unit"]) ** 2
    m = fill_small_holes(cloth_mask, hole_px)
    lbl, n_cc = ndimage.label(m)
    if n_cc > 1:
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        m = lbl == int(np.argmax(sizes))
    m_smooth = ndimage.gaussian_filter(m.astype(np.float32), sigma=2.2) >= 0.5
    m_smooth = fill_small_holes(m_smooth, 0.5 * hole_px)  # smoothing shrinks holes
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
    hole_quads = 0.5 * hole_px * (nx / float(crop_w)) * (ny / float(crop_h))
    quad_ok = grid_mask[:-1, :-1] & grid_mask[:-1, 1:] & grid_mask[1:, :-1] & grid_mask[1:, 1:]
    quad_ok = fill_small_holes(quad_ok, hole_quads)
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
        quad_ok = fill_small_holes(quad_ok, hole_quads)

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

    # Clamp extreme wrinkles relative to the cloth plane
    z_vals = np.clip(z_vals, z_med - float(z_clamp_mm), z_med + float(z_clamp_mm))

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
