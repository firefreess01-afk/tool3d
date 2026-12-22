"""Pose 1: bag frame, outermost cloth layer, clean foot and mouth edges."""
from __future__ import annotations

import json

import numpy as np
import open3d as o3d
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from core.cloth_bag.common import (HALF_GIRTH, Bag, ClothBagError, adjacency, apply, clean, fill, loops, mouth_and_foot,
                                   o3d_mesh, read_mesh, slice_mesh)


def half_girth(P, height, fr=(0.3, 0.4, 0.5, 0.6, 0.7), band=0.004):
    """Half the girth of the bag at mid height = its width when pressed flat."""
    h = []
    for f in fr:
        q = P[np.abs(P[:, 2] - f * height) < band * height]
        if len(q) > 50:
            h.append(ConvexHull(q[:, :2]).area / 2)
    if not h:
        raise ClothBagError("Không đo được chu vi thân túi (lưới tư thế 1 quá thưa).")
    return float(np.median(h))  # a drawstring hanging at one height must not count


def table_frame(V, tie, centers, seed=0):
    """4x4 from chunk to normalised bag frame: the table is the plane under the bag with most tie points."""
    rng = np.random.default_rng(seed)
    ext = np.ptp(V, 0).max()
    near = tie[np.linalg.norm(tie - V.mean(0), axis=1) < 2.5 * ext]
    near = near[rng.permutation(len(near))[:15000]]
    if len(near) < 200:
        raise ClothBagError("Quá ít điểm quanh túi ở tư thế 1 để tìm mặt bàn.")
    Vs = V[rng.permutation(len(V))[:2000]]
    best = (0, None, None)
    for _ in range(2500):
        a, b, c = near[rng.choice(len(near), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        n /= ln
        count = (np.abs((near - a) @ n) < 0.004 * ext).sum()
        if count <= best[0]:
            continue
        sgn = np.sign(((centers - a) @ n).mean())
        if ((Vs - a) @ n * sgn < -0.01 * ext).mean() > 0.002:
            continue
        best = (count, n, a)
    if best[0] < 100:
        raise ClothBagError("Không tìm được mặt bàn dưới túi ở tư thế 1 (cần thấy mặt bàn trong ảnh).")
    inl = near[np.abs((near - best[2]) @ best[1]) < 0.004 * ext]
    c0 = inl.mean(0)
    n = np.linalg.svd(inl - c0, full_matrices=False)[2][2]
    if ((centers - c0) @ n).mean() < 0:
        n = -n
    flat = V - np.outer((V - c0) @ n, n)
    x = np.linalg.svd((flat - flat.mean(0))[::20], full_matrices=False)[2][0]
    x -= n * (x @ n)
    x /= np.linalg.norm(x)
    R = np.vstack([x, np.cross(n, x), n])
    L = (V - c0) @ R.T
    height = np.percentile(L[:, 2], 99.9)
    k = HALF_GIRTH / half_girth(L, height)
    mid = L[(L[:, 2] > 0.3 * height) & (L[:, 2] < 0.7 * height)]
    T = np.eye(4)
    T[:3, :3] = k * R
    T[:3, 3] = -k * R @ c0
    T[:2, 3] -= k * np.percentile(mid[:, :2], (0.5, 99.5), axis=0).mean(0)
    return T


def build_outer(work, log):
    """Frame + Poisson surface of the outermost cloth only (the raw mesh has false holes at the mouth)."""
    J = json.loads((work / "cams.json").read_text(encoding="utf-8"))["pose_1"]
    V, _ = read_mesh(work / "raw_pose_1.ply")
    cm = np.array([c["T"] for c in J["cams"].values()])
    # PLY files are in the chunk's working frame = the internal frame moved by T
    T = np.array(J["T"])
    T1 = table_frame(V, apply(T, np.array(J["tie"])), apply(T, cm[:, :3, 3]))
    np.save(work / "frame1.npy", T1)

    pc = o3d.io.read_point_cloud(str(work / "pc_pose_1.ply"))
    P, C = apply(T1, np.asarray(pc.points)), (np.asarray(pc.colors) * 255).astype(np.uint8)
    N = np.asarray(pc.normals) @ T1[:3, :3].T
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    W = apply(T1, V)
    height = float(np.percentile(W[:, 2], 99.9))
    mid = W[(W[:, 2] > 0.3 * height) & (W[:, 2] < 0.7 * height)]
    hw = float(np.ptp(np.percentile(mid[:, 0], (0.5, 99.5))) / 2)
    q = (np.abs(P[:, 0]) < hw + 0.95) & (np.abs(P[:, 1]) < 2) & (P[:, 2] > -0.1) & (P[:, 2] < height + 0.4)
    P, N, C = P[q], N[q], C[q]
    np.savez(work / "points1.npz", P=P.astype(np.float32), C=C)

    bag = Bag(ax=max(hw - 0.82, 0.4), height=height)
    zb = np.arange(0.08, 0.8, 0.025) * height
    yc = []
    for z in zb:
        y = P[(np.abs(P[:, 2] - z) < 0.03) & (np.abs(P[:, 0]) < bag.ax), 1]
        yc.append(np.percentile(y, (1, 99)).mean() if len(y) > 50 else np.nan)
    yc = np.array(yc)
    g = ~np.isnan(yc)
    bag.yc = np.polyfit(zb[g], yc[g], 1).tolist()

    # outer radius per (perimeter, height) cell: supports and the far cloth layer are inside it
    s, r, dr = bag.coords(P)
    ds = 0.02
    ns, nz = int(bag.per / ds) + 1, int((height + 0.5) / ds)
    key = np.clip(((P[:, 2] + 0.05) / ds).astype(int), 0, nz - 1) * ns + np.clip((s / ds).astype(int), 0, ns - 1)
    o = np.lexsort((r, key))
    k = key[o]
    st = np.r_[0, np.where(np.diff(k))[0] + 1]
    cnt = np.diff(np.r_[st, len(k)])
    R = np.full(nz * ns, -1.0)
    R[k[st]] = np.where(cnt >= 4, r[o][st + ((cnt - 1) * 0.93).astype(int)], -1)
    R = R.reshape(nz, ns)
    med = median_filter(R, (5, 5), mode="wrap")
    bad = (R > 0) & (med > 0) & (np.abs(R - med) > 0.12)
    R[bad] = med[bad]
    rm = R.ravel()[key]
    cloth = (rm > 0) & (r > rm - np.where(P[:, 2] < 0.35, 0.06, 0.025)) & (r < rm + 0.06) & (P[:, 2] > 0.015)
    wall = median_filter(np.where(R > 0, R, med), (5, 31), mode="wrap").ravel()[key]  # the bag without thin things on it
    lip = float(np.percentile(mouth_profile(bag, P[cloth][::4], 0.5 * height), 1)) - 0.25  # the flared mouth edge is no cord
    cord = _cords(P, (wall > 0) & (r > wall + 0.07) & (P[:, 2] > 0.3) & (P[:, 2] < lip), cloth)
    cloth &= ~cord
    np.save(work / "inner_points.npy", P[~cloth & ~cord & (r < rm - 0.02)].astype(np.float32))
    facing = (N[:, :2] * dr).sum(1)
    A, B = cloth & (facing > 0), np.where(cloth & (facing <= 0))[0][::2]
    if A.sum() < 20000:
        raise ClothBagError("Đám mây điểm tư thế 1 quá thưa để dựng lớp vải ngoài.")
    e, _ = cKDTree(P[A][::2]).query(P[B], distance_upper_bound=0.012, workers=-1)
    B = B[~np.isfinite(e)]  # flared mouth: only its inside was photographed there
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack([P[A], P[B], P[cord]])))
    pc.normals = o3d.utility.Vector3dVector(np.vstack([N[A], -N[B], N[cord]]))
    pc.colors = o3d.utility.Vector3dVector(np.vstack([C[A], C[B], C[cord]]) / 255.0)
    pc, _ = pc.voxel_down_sample(0.004).remove_statistical_outlier(16, 2.5)
    o3d.io.write_point_cloud(str(work / "cloth.ply"), pc)
    Q = np.asarray(pc.points)
    bag.mouth_low = float(np.percentile(mouth_profile(bag, Q, 0.5 * height), 1))
    if bag.mouth_low < 1.6:
        raise ClothBagError("Miệng túi quá thấp hoặc thân túi thủng lớn: không ghép tự động được.")
    bag.save(work)
    log(f"frame: height {height:.2f}, half width {hw:.2f}, mouth low {bag.mouth_low:.2f}, cloth points {len(Q)}, "
        f"cord points {int(cord.sum())} below {lip:.2f}")

    m, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=10, linear_fit=True)
    e, _ = cKDTree(Q).query(np.asarray(m.vertices), workers=-1)
    m.remove_vertices_by_mask(e > 0.03)
    lab, n, _ = m.cluster_connected_triangles()
    m.remove_triangles_by_mask(np.asarray(lab) != np.asarray(n).argmax())
    m.remove_unreferenced_vertices()
    m = m.simplify_quadric_decimation(1600000)
    V, F = clean(np.asarray(m.vertices).copy(), np.asarray(m.triangles).astype(np.int64))
    n0 = len(V)
    V, F, holes = fill(V, F, 0.5, 0.006)
    X = _smooth(V, F, n0, bag)
    np.savez(work / "outer.npz", V=X, F=F)
    log(f"outer cloth: {len(F)} faces, {holes} small holes filled")


def _cords(P, out, cloth, step=0.02):
    """Points standing off the cloth that form a drawstring, strap or button; stray specks stay out."""
    keep = np.zeros(len(P), bool)
    i = np.where(out)[0]
    if not len(i):
        return keep
    u, inv, c = np.unique(np.floor(P[i] / step).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    near = cKDTree(u).query_pairs(2.3, output_type="ndarray")
    _, lab = connected_components(coo_matrix((np.ones(len(near)), (near[:, 0], near[:, 1])), shape=(len(u),) * 2), directed=False)
    touch, _ = cKDTree(P[cloth][::3]).query(u * step + step / 2, distance_upper_bound=3 * step, workers=-1)
    cells, pts = np.bincount(lab), np.bincount(lab, c)
    linked = np.bincount(lab, np.isfinite(touch)) > 0
    good = linked & (cells >= 8) & (pts >= 4 * cells)
    keep[i] = good[lab][inv]
    return keep


def _smooth(V, F, n0, bag):
    """Damp depth noise; stronger at the mouth where both cloth sides are seen, limited displacement."""
    A = adjacency(F, len(V))
    new = np.arange(len(V)) >= n0
    z, lip = V[:, 2], bag.mouth_low - 0.5
    w = np.where(z > lip - 0.2, np.clip(0.35 + (z - lip + 0.2) * 1.5, 0, 1), 0.35)
    w[new] = 1
    w[np.unique(np.concatenate([np.array(q) for q in loops(F)]))] = 0
    late = (z > lip) * 0.6 + new * 0.4
    X = V.copy()
    for it in range(60):
        X += 0.5 * (A @ X - X) * (w if it < 18 else w * late)[:, None]
    d = np.linalg.norm(X - V, axis=1)
    lim = np.where(new, 9, np.where(z > lip, 0.02, 0.006))
    return V + (X - V) * np.minimum(1, lim / np.maximum(d, 1e-9))[:, None]


def mouth_profile(bag, Q, z_min, step=0.012):
    """Height of the cloth edge along the perimeter (smooth: loose threads are not followed)."""
    Q = Q[Q[:, 2] > z_min]
    s, _, _ = bag.coords(Q)
    nb = int(bag.per / step)
    ib = np.clip((s / bag.per * nb).astype(int), 0, nb - 1)
    o = np.lexsort((-Q[:, 2], ib))
    st, cn = np.searchsorted(ib[o], np.arange(nb)), np.bincount(ib, minlength=nb)
    z = np.full(nb, np.nan)
    g = cn > 12
    z[g] = Q[o[st[g] + 6], 2]
    if g.mean() < 0.6:
        raise ClothBagError("Miệng túi thiếu điểm ảnh trên hơn 40% chu vi: cần thêm ảnh chụp từ trên xuống.")
    x = np.arange(nb)
    z = np.interp(x, x[g], z[g], period=nb)
    return gaussian_filter1d(median_filter(z, 5, mode="wrap"), 1.3, mode="wrap")


def cut_foot(work, log):
    """Cut the body just above where the upper pose stops seeing the cloth. Saves body.npz (V, F, rim)."""
    bag = Bag.load(work)
    d = np.load(work / "outer.npz")
    V, F = d["V"], d["F"]
    _, low = mouth_and_foot(V, F)
    n = 400
    s, _, _ = bag.coords(V[low])
    rz = np.full(n, -np.inf)
    np.maximum.at(rz, (s / bag.per * n).astype(int) % n, V[low][:, 2])
    i, g = np.arange(n), np.isfinite(rz)
    rz = np.interp(i, i[g], rz[g], period=n)
    zc = np.maximum(gaussian_filter1d(maximum_filter1d(rz, 13, mode="wrap"), 5, mode="wrap") + 0.012, 0.02)
    if np.percentile(zc, 90) > 0.6:
        raise ClothBagError("Chân túi ở tư thế 1 bị khuất quá cao: cần thêm ảnh chụp thấp ngang mặt bàn.")
    s, _, _ = bag.coords(V)
    f = V[:, 2] - np.interp(s / bag.per * n, i, zc, period=n)
    f[V[:, 2] > max(0.6, zc.max() + 0.1)] = 1
    V, F = clean(*slice_mesh(V, F, f))
    V, F, _ = fill(V, F, 0.5, 0.006)
    _, rim = mouth_and_foot(V, F)
    np.savez(work / "body.npz", V=V, F=F, rim=rim)
    log(f"foot cut: z {V[rim][:, 2].min():.2f}..{V[rim][:, 2].max():.2f}, {len(rim)} edge points")


def trim_mouth(work, bag):
    """Body with a clean mouth edge following the cloth: (V, F, mouth loop, foot loop)."""
    d = np.load(work / "body.npz")
    V, F, foot_pts = d["V"], d["F"], d["V"][d["rim"]]
    Q = np.asarray(o3d.io.read_point_cloud(str(work / "cloth.ply")).points)
    z0 = bag.mouth_low - 0.4
    zt = mouth_profile(bag, Q, z0) - 0.028
    nb, x = len(zt), np.arange(len(zt))

    def gap(P):
        return np.interp(bag.coords(P)[0] / bag.per * nb - 0.5, x, zt, period=nb) - P[:, 2]

    f = np.where(V[:, 2] > z0, gap(V), 1.0)
    V, F = clean(*slice_mesh(V, F, f))
    hi = np.where(V[:, 2] > z0 + 0.1)[0]
    far = cKDTree(Q).query(V[hi], workers=-1)[0] > 0.1
    bad = np.zeros(len(V), bool)
    bad[hi[far & (gap(V[hi]) < 0.07)]] = True
    V, F = clean(V, F[~bad[F].any(1)])
    V, F, _ = fill(V, F, 0.8, 0.006)
    top, low = mouth_and_foot(V, F)
    if cKDTree(V[low]).query(foot_pts)[0].max() > 0.01:
        raise ClothBagError("Mép chân túi bị mất khi cắt miệng túi (lưới thân túi bị thủng lớn).")
    V[top] = gaussian_filter1d(V[top], 1.6, axis=0, mode="wrap")
    return V, F, top, low


def vertex_normals(V, F, A, passes=12):
    m = o3d_mesh(V, F)
    m.compute_vertex_normals()
    N = np.asarray(m.vertex_normals).copy()
    for _ in range(passes):
        N = A @ N
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
