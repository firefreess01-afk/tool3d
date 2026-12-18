"""Deformation-aware fusion of two flipped poses of a soft object (bag, pouch, stuffed toy).

Automates the operator workflow "free-form select away the table-contact zone -> markers on the
shared walls -> merge", but non-rigidly: a soft object changes shape slightly when flipped, so a
rigid alignment always leaves a visible step/double edge at the seam.

1. Both pose meshes live in one frame (joint / chunk-merged alignment); up = pose-1 cameras.
2. Each pose keeps only the zone it saw well: pose 1 above the cut, pose 2 below (its table
   contact zones are dropped).
3. On the wall band both poses saw, pose 2 is warped onto pose 1 with a smooth deformation graph
   (point-to-plane, robust, Laplacian-regularised; the rest of pose 2 follows smoothly).
4. Screened Poisson over uniform samples of both trimmed pieces -> one seamless mesh.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np


def _pose_up(cameras_json: Path, labels: set[str], center: np.ndarray) -> np.ndarray | None:
    cams = json.loads(Path(cameras_json).read_text(encoding="utf-8")).get("cameras", [])
    cc = [np.asarray(c["transform_c2w"], dtype=float).reshape(4, 4)[:3, 3]
          for c in cams if c.get("transform_c2w") is not None and str(c.get("label", "")) in labels]
    if len(cc) < 3:
        return None
    up = np.mean(cc, axis=0) - center
    n = np.linalg.norm(up)
    return up / n if n > 1e-12 else None


def nonrigid_register(
    src_v: np.ndarray,
    src_n: np.ndarray,
    dst_v: np.ndarray,
    dst_n: np.ndarray,
    band_idx: np.ndarray,
    node_spacing: float,
    iterations: int = 6,
    smooth: float = 4.0,
    max_dist: float | None = None,
    min_dist: float | None = None,
    band_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Warp `src_v` so its `band_idx` vertices land on the `dst` surface. Returns (displacement, report)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from scipy.spatial import cKDTree

    pts = src_v[:: max(1, len(src_v) // 400000)]
    vox = np.floor((pts - pts.min(0)) / node_spacing).astype(np.int64)
    _, first = np.unique(vox, axis=0, return_index=True)
    nodes = pts[first]
    tn = cKDTree(nodes)
    k = min(8, len(nodes) - 1)
    _, jn = tn.query(nodes, k + 1)
    rows = np.repeat(np.arange(len(nodes)), k)
    W = sp.coo_matrix((np.ones(len(rows)), (rows, jn[:, 1:].ravel())), shape=(len(nodes),) * 2).tocsr()
    W = ((W + W.T) > 0).astype(float)
    lap = sp.diags(np.asarray(W.sum(1)).ravel()) - W

    def interp(P: np.ndarray) -> Any:
        kk = min(4, len(nodes))
        d, j = tn.query(P, kk)
        d = d.reshape(len(P), kk); j = j.reshape(len(P), kk)
        w = np.exp(-(d / node_spacing) ** 2)
        w /= w.sum(1, keepdims=True) + 1e-12
        return sp.coo_matrix((w.ravel(), (np.repeat(np.arange(len(P)), kk), j.ravel())),
                             shape=(len(P), len(nodes))).tocsr()

    step = max(1, len(band_idx) // 60000)
    band_idx = band_idx[::step]
    bw = np.ones(len(band_idx)) if band_weights is None else np.asarray(band_weights, dtype=float)[::step]
    B = interp(src_v[band_idx])
    tdst = cKDTree(dst_v)
    max_dist = max_dist if max_dist is not None else node_spacing * 1.6
    min_dist = min_dist if min_dist is not None else node_spacing * 0.25
    D = np.zeros((len(nodes), 3))
    d0 = None
    inl = 0.0
    for it in range(iterations):
        p = src_v[band_idx] + B @ D
        d, j = tdst.query(p)
        if d0 is None:
            d0 = d.copy()
        q, nq = dst_v[j], dst_n[j]
        thr = max(max_dist * (0.6 ** it), min_dist)
        ok = (np.einsum("ij,ij->i", src_n[band_idx], nq) > 0.5) & (d < thr)
        inl = float(ok.mean())
        if ok.sum() < 30:
            break
        tgt = 0.85 * np.einsum("ij,ij->i", q - p, nq)[:, None] * nq + 0.15 * (q - p)
        Wd = sp.diags(ok.astype(float) * bw)
        A = (B.T @ Wd @ B + smooth * lap + 1e-3 * sp.eye(len(nodes))).tocsc()
        rhs = B.T @ Wd @ (tgt + B @ D)
        solve = spla.factorized(A)
        D = np.column_stack([solve(rhs[:, c]) for c in range(3)])
    disp = interp(src_v) @ D
    d1, _ = tdst.query(src_v[band_idx] + disp[band_idx])
    seam = bw > 0.5 * bw.max()  # report the most-weighted (seam) samples separately
    dm = np.linalg.norm(disp, axis=1)
    rep = {
        "nodes": int(len(nodes)),
        "band_samples": int(len(band_idx)),
        "inlier_ratio": round(inl, 3),
        "band_median_before": float(np.median(d0)) if d0 is not None else None,
        "band_p90_before": float(np.percentile(d0, 90)) if d0 is not None else None,
        "band_median_after": float(np.median(d1)),
        "band_p90_after": float(np.percentile(d1, 90)),
        "band_seam_median_before": float(np.median(d0[seam])) if d0 is not None and seam.any() else None,
        "band_seam_median_after": float(np.median(d1[seam])) if seam.any() else None,
        "warp_median": float(np.median(dm)),
        "warp_max": float(dm.max()),
    }
    return disp, rep


def fuse_two_poses_nonrigid(
    pose1_mesh_path: Path,
    pose2_mesh_path: Path,
    cameras_json_path: Path,
    pose1_labels: set[str],
    out_dir: Path,
    overlap_lo_frac: float = 0.08,
    overlap_hi_frac: float = 0.12,
    cut_frac: float = 0.25,
    blend_frac: float = 0.03,
    poisson_depth: int = 10,
    logger: Any = None,
) -> dict[str, Any]:
    """Trim + non-rigidly align pose 2 onto pose 1 + Poisson fuse. Writes `fused_mesh.ply`."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    log = logger.info if logger else print
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m1 = o3d.io.read_triangle_mesh(str(pose1_mesh_path))
    m2 = o3d.io.read_triangle_mesh(str(pose2_mesh_path))
    if len(m1.triangles) < 100 or len(m2.triangles) < 100:
        raise RuntimeError("pose mesh empty")
    for m in (m1, m2):
        m.remove_unreferenced_vertices()
        m.compute_vertex_normals()
    v1, n1 = np.asarray(m1.vertices), np.asarray(m1.vertex_normals)
    v2, n2 = np.asarray(m2.vertices), np.asarray(m2.vertex_normals)
    c = v1.mean(0)
    up = _pose_up(cameras_json_path, pose1_labels, c)
    if up is None:
        raise RuntimeError("pose-1 cameras missing -> no up direction")
    h1, h2 = (v1 - c) @ up, (v2 - c) @ up
    hb, ht2 = np.percentile(h2, 0.5), np.percentile(h2, 99.5)
    L = ht2 - hb
    # lowest height pose 1 really covers (its table-contact zone sits below)
    p1_low = float(np.percentile(h1, 0.5)) + 0.04 * L
    ov_lo, ov_hi = max(hb + overlap_lo_frac * L, p1_low), ht2 - overlap_hi_frac * L
    if L <= 0 or ov_hi <= ov_lo:
        raise RuntimeError("no shared wall band between poses")
    # Pose 1 (upright) keeps lid + walls + straps; pose 2 contributes the base + the bottom rim
    # GEOMETRY (pose 1's depth there is frayed by the table contact: cut 0.12 left ragged flaps).
    # Texture ownership is decided separately by normals (walls stay pose 1 in the blend).
    cut = max(hb + cut_frac * L, p1_low + 0.02 * L)
    cut_frac = (cut - hb) / L
    diag = float(np.linalg.norm(np.ptp(v2, 0)))
    band = np.where((h2 > ov_lo) & (h2 < ov_hi))[0]
    if len(band) < 500:
        raise RuntimeError(f"shared band too small ({len(band)} vertices)")
    # whole shared wall drives the smooth warp; the seam ring is weighted most so the edge is exact
    band_w = 1.0 + 3.0 * np.exp(-(((h2[band] - cut) / (0.08 * L)) ** 2))

    disp, rep = nonrigid_register(v2, n2, v1, n1, band, node_spacing=diag * 0.025, band_weights=band_w)
    accepted = (rep["inlier_ratio"] >= 0.5 and rep["band_median_before"] is not None
                and rep["band_median_after"] <= rep["band_median_before"] and rep["warp_max"] < diag * 0.08)
    if not accepted:
        log("[deform-fuse] warp rejected (%s) -> rigid fusion" % rep)
        disp = np.zeros_like(v2)
    v2w = v2 + disp
    blend = blend_frac * L
    # Zip: across the hand-over strip pull pose 2 exactly onto pose 1's surface (weight 0 -> 1
    # going up), so Poisson sees ONE surface there, not two 0.3 mm apart (-> crease line).
    hw = (v2w - c) @ up
    z_lo, z_hi = cut - 3.0 * blend, cut + blend
    zs = np.where((hw > z_lo) & (hw < z_hi + blend))[0]
    if len(zs):
        t1 = cKDTree(v1[h1 > z_lo - 2.0 * blend]) if np.any(h1 > z_lo - 2.0 * blend) else None
        if t1 is not None:
            v1s = v1[h1 > z_lo - 2.0 * blend]
            n1s = n1[h1 > z_lo - 2.0 * blend]
            dz, jz = t1.query(v2w[zs])
            off = np.einsum("ij,ij->i", v1s[jz] - v2w[zs], n1s[jz])[:, None] * n1s[jz]
            tz = np.clip((hw[zs] - z_lo) / (z_hi - z_lo), 0.0, 1.0)
            wz = (0.5 - 0.5 * np.cos(np.pi * tz)) * (dz < diag * 0.01)
            v2w[zs] += wz[:, None] * off
    m2w = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v2w), m2.triangles)
    m2w.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out_dir / "pose2_warped.ply"), m2w)
    hw = (v2w - c) @ up

    def sub(m: Any, keep_v: np.ndarray) -> Any:
        t = np.asarray(m.triangles)
        s = o3d.geometry.TriangleMesh(m.vertices, o3d.utility.Vector3iVector(t[keep_v[t].all(1)]))
        s.remove_unreferenced_vertices()
        s.compute_triangle_normals()
        return s

    spacing = diag * 0.0012
    pcs = []
    for part in (sub(m1, h1 > cut - blend), sub(m2w, hw < cut + blend)):
        if len(part.triangles) == 0:
            continue
        n_s = int(min(2_000_000, max(10_000, part.get_surface_area() / spacing ** 2)))
        pcs.append(part.sample_points_uniformly(n_s, use_triangle_normal=True))
    P = np.vstack([np.asarray(p.points) for p in pcs])
    N = np.vstack([np.asarray(p.normals) for p in pcs])
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc.normals = o3d.utility.Vector3dVector(N)
    fused, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=poisson_depth, scale=1.05)
    dd, _ = cKDTree(P).query(np.asarray(fused.vertices))
    fused.remove_vertices_by_mask(dd > diag * 0.01)
    tri, cnt, _ = fused.cluster_connected_triangles()
    cnt, tri = np.asarray(cnt), np.asarray(tri)
    if len(cnt):
        fused.remove_triangles_by_mask(cnt[tri] < cnt.max())
    fused.remove_unreferenced_vertices()
    # Local smooth around the seam only (like Blender's Smooth brush on the join), rest untouched
    fv = np.asarray(fused.vertices).copy()
    hf = (fv - c) @ up
    ws = 1.0 - np.clip(np.abs(hf - cut) / (4.0 * blend), 0.0, 1.0)
    ws = 0.5 - 0.5 * np.cos(np.pi * ws)
    if np.any(ws > 0):
        sm = fused.filter_smooth_taubin(number_of_iterations=12, lambda_filter=0.5, mu=-0.53)
        fv = fv + ws[:, None] * (np.asarray(sm.vertices) - fv)
        fused.vertices = o3d.utility.Vector3dVector(fv)
        fused.compute_vertex_normals()
    fused_path = out_dir / "fused_mesh.ply"
    o3d.io.write_triangle_mesh(str(fused_path), fused)

    rel = {k: (round(100.0 * v / diag, 3) if isinstance(v, float) and k.startswith(("band_", "warp_")) else v)
           for k, v in rep.items()}
    metrics = {
        "fused_mesh_path": str(fused_path),
        "pose2_warped_path": str(out_dir / "pose2_warped.ply"),
        "warp_accepted": bool(accepted),
        "warp_pct_of_diag": rel,
        "cut_height": float(cut),
        # frame-independent seam markers (chunk frame) for the texture base-band gate
        "cut_point": (c + cut * up).tolist(),
        "bottom_point": (c + hb * up).tolist(),
        "overlap_band": [float(ov_lo), float(ov_hi)],
        "fused_faces": int(len(fused.triangles)),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "deform_fuse_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log("[deform-fuse] shared band |d| %.3f%% -> %.3f%% (p90 %.3f%% -> %.3f%%), seam ring %s%% -> %s%% of diag, "
        "warp max %.2f%%, cut at %.0f%% of pose-2 reach (pose 2 = base only), accepted=%s, fused %d faces (%.0fs)" % (
            rel["band_median_before"], rel["band_median_after"], rel["band_p90_before"], rel["band_p90_after"],
            rel.get("band_seam_median_before"), rel.get("band_seam_median_after"),
            rel["warp_max"], 100 * cut_frac, accepted, metrics["fused_faces"], metrics["seconds"]))
    return metrics
