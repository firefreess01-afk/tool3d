"""Find the body's foot line on the cloth of pose 2, following the printed / woven pattern."""
from __future__ import annotations

import json

import numpy as np
import open3d as o3d
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from core.cloth_bag.common import (Bag, ClothBagError, apply, clean, compact, edges, fit_similarity, o3d_mesh, pixel_rays,
                                   ray_scene, read_mesh)

PX = 0.01        # unrolled wall image, units per pixel
Z2 = -0.4        # lowest z of the pose-2 wall image
ROWS = 180       # wall rows compared (from the table up)
NK = 960         # strip columns around the bag
HS = 0.005       # strip row height (geodesic distance below the source line)
Z_SRC = 0.42     # height of the source line of the strips
WRAP = ("nearest", "wrap")
FAINT = 0.01     # pattern contrast (variance) below which a match counts less: folds in plain cloth are not a pattern
FAR = 0.003      # cost per px of moving away from the rigid fit of the two poses
BEND, JUMP = 0.1, 1.0  # cost of 4 px more or less than the neighbour, and the most a jump can cost
FOLDS = 12       # px; slower changes of colour are light, not pattern


def pose_similarity(work, log):
    """Similarity pose-1 frame -> pose-2 chunk from points photographed in both poses."""
    J = json.loads((work / "cross.json").read_text(encoding="utf-8"))
    K = json.loads((work / "cams.json").read_text(encoding="utf-8"))
    rows = np.array(J["rows"], float).reshape(-1, 4)
    tr, ci = rows[:, 0].astype(int), rows[:, 1].astype(int)
    second = ci >= J["first"]
    n = int(tr.max()) + 1 if len(tr) else 0
    both = (np.bincount(tr[~second], minlength=n) > 0) & (np.bincount(tr[second], minlength=n) > 0)
    T1 = np.load(work / "frame1.npy")
    d = np.load(work / "outer.npz")
    V2, F2 = read_mesh(work / "raw_pose_2.ply")
    size2 = np.linalg.norm(np.ptp(V2, 0)) / np.linalg.norm(np.ptp(d["V"], 0))  # rough units of chunk 2
    med = []
    for side, label, V, F, M0, tol in ((False, "pose_1", d["V"], d["F"], T1, 0.03), (True, "pose_2", V2, F2, np.eye(4), 0.036 * size2)):
        sc = ray_scene(V, F)
        base = M0 @ np.array(K[label]["T"])
        sel = np.where((second == side) & both[tr])[0]
        P = np.full((len(sel), 3), np.nan)
        for c in np.unique(ci[sel]):
            cam = K[label]["cams"].get(J["cams"][c])
            if cam is None:
                continue
            i = np.where(ci[sel] == c)[0]
            M = base @ np.array(cam["T"])
            D = pixel_rays(cam, rows[sel[i], 2:4]) @ M[:3, :3].T
            o = np.repeat(M[:3, 3][None], len(i), 0)
            t = sc.cast_rays(o3d.core.Tensor(np.c_[o, D].astype(np.float32)))["t_hit"].numpy()
            P[i] = o + D * np.where(np.isfinite(t), t, np.nan)[:, None]
        ok = ~np.isnan(P[:, 0])
        tt, P = tr[sel][ok], P[ok]
        o = np.argsort(tt)
        tt, P = tt[o], P[o]
        u, st = np.unique(tt, return_index=True)
        m, sp = np.full((n, 3), np.nan), np.full(n, np.inf)
        for k, g in zip(u, np.split(P, st[1:])):
            m[k] = np.median(g, 0)
            sp[k] = np.median(np.linalg.norm(g - m[k], axis=1))
        med.append((m, sp < tol))
    k = np.where(med[0][1] & med[1][1])[0]
    S, inliers, res = _ransac_similarity(med[0][0][k], med[1][0][k], size2)
    np.save(work / "S12.npy", S)
    log(f"poses matched: {inliers} of {len(k)} common points, residual {res:.2f}")
    return {"common_points": int(len(k)), "inliers": int(inliers), "residual_units": round(float(res), 3)}


def _ransac_similarity(A, B, size2, iters=60000):
    fail = ClothBagError("Không khớp được 2 tư thế: hai bộ ảnh có quá ít vùng vải chụp chung. "
                         "Cần ảnh chụp rõ thành túi ở cả 2 phom, nhất là phần gần đáy.")
    if len(A) < 60:
        raise fail
    rng = np.random.default_rng(0)
    best = (0, None)
    for _ in range(iters):
        i = rng.choice(len(A), 3, replace=False)
        a, b = A[i], B[i]
        da = np.linalg.norm(a - a[[1, 2, 0]], axis=1)
        if da.min() < 0.4:
            continue
        r = np.linalg.norm(b - b[[1, 2, 0]], axis=1) / da
        if r.max() > 1.25 * r.min() or not 0.4 < r.mean() / size2 < 2.0:
            continue
        k, R, t = fit_similarity(a, b)
        c = (np.linalg.norm(k * A @ R.T + t - B, axis=1) < 0.2 * k).sum()
        if c > best[0]:
            best = (c, (k, R, t))
    if best[0] < max(50, 0.08 * len(A)):
        raise fail
    k, R, t = best[1]
    for th in (0.3, 0.3, 0.25, 0.25):
        e = np.linalg.norm(k * A @ R.T + t - B, axis=1) / k
        q = e < th
        k, R, t = fit_similarity(A[q], B[q])
    S = np.eye(4)
    S[:3, :3], S[:3, 3] = k * R, t
    return S, q.sum(), np.median(e[q])


# ------------------------------------------------------------------ wall pattern flow
def _unroll(bag, P, C, z0, z1):
    s, r, _ = bag.coords(P)
    ns, nz = int(bag.per / PX), int((z1 - z0) / PX)
    j = np.floor((P[:, 2] - z0) / PX).astype(int)
    q = (j >= 0) & (j < nz)
    P, C, r = P[q], C[q], r[q]
    k = j[q] * ns + np.clip((s[q] / PX).astype(int), 0, ns - 1)
    mx = np.zeros(ns * nz)
    np.maximum.at(mx, k, r)
    q = r > mx[k] - 0.03
    col, pos, c = np.zeros((ns * nz, 3)), np.zeros((ns * nz, 3)), np.zeros(ns * nz)
    np.add.at(col, k[q], C[q])
    np.add.at(pos, k[q], P[q])
    np.add.at(c, k[q], 1)
    m = c > 0
    col[m] /= c[m][:, None]
    pos[m] /= c[m][:, None]
    d, ix = distance_transform_edt(~m.reshape(nz, ns), return_indices=True)
    return col.reshape(nz, ns, 3)[ix[0], ix[1]], pos.reshape(nz, ns, 3)[ix[0], ix[1]], d < 4


def _color_features(a, sigma, green):
    L = a.sum(-1) / 3
    f = np.stack([np.log(L + 10), green * (a[..., 1] - a[..., 0]) / (L + 10), (L - a[..., 2]) / (L + 10)], -1)
    return np.stack([gaussian_filter(f[..., q], sigma, mode=WRAP) for q in range(3)], -1)


def _agree(cost, slope, cap, rounds=8):
    """Displacement label per cell of a (rows, columns, a, b) cost volume that neighbouring cells agree on.

    Belief propagation, columns closed around the bag: clear marks carry the plain cloth around them along,
    and a jump of any size costs at most `cap`, so folds and corners can still slip.
    """
    cost = cost.astype(np.float32)
    nr, nc = cost.shape[:2]

    def spread(m):                                  # min over labels of m + slope * L1 distance, capped
        low = m.min((-1, -2), keepdims=True)
        m = np.minimum(m - low, cap)
        for ax in (-1, -2):
            m = np.moveaxis(m, ax, 0)
            for i in range(1, len(m)):
                np.minimum(m[i], m[i - 1] + slope, out=m[i])
            for i in range(len(m) - 2, -1, -1):
                np.minimum(m[i], m[i + 1] + slope, out=m[i])
            m = np.moveaxis(m, 0, ax)
        return m

    left, right, up, down = (np.zeros_like(cost) for _ in range(4))  # messages that came from that side
    for _ in range(rounds):
        for j in range(nc):
            left[:, (j + 1) % nc] = spread(cost[:, j] + left[:, j] + up[:, j] + down[:, j])
        for j in range(nc - 1, -1, -1):
            right[:, j - 1] = spread(cost[:, j] + right[:, j] + up[:, j] + down[:, j])
        for i in range(nr - 1):
            up[i + 1] = spread(cost[i] + up[i] + left[i] + right[i])
        for i in range(nr - 1, 0, -1):
            down[i - 1] = spread(cost[i] + down[i] + left[i] + right[i])
    k = (cost + left + right + up + down).reshape(nr, nc, -1).argmin(-1)
    return np.stack(np.unravel_index(k, cost.shape[2:]), -1)


def _match_grid(f1, m1, f2, m2, gz, gs, init, hw, rad, step, joint=False):
    """Masked NCC of (2hw+1)^2 windows searched +-rad around init; joint: neighbouring cells decide together."""
    ns, off = f1.shape[1], int(round(-Z2 / PX))
    U, score = np.zeros((len(gz), len(gs), 2)), np.zeros((len(gz), len(gs)))
    o, sh = np.arange(-hw, hw + 1, step), np.arange(-rad, rad + 1, step)
    oz, os_ = np.meshgrid(o, o, indexing="ij")
    cost = (FAR if joint else 0.004) * np.hypot(*np.meshgrid(sh, sh, indexing="ij"))
    volume = np.zeros((len(gz), len(gs), len(sh), len(sh)), np.float32)
    q = np.arange(-hw - rad, hw + rad + 1, step)
    for i, z in enumerate(gz):
        zz = np.clip(z + oz, 0, len(f1) - 1)
        for j, s in enumerate(gs):
            cols = (s + os_) % ns
            w = m1[zz, cols] & (z + oz >= 0)
            if w.mean() < 0.25:
                continue
            A = f1[zz, cols]
            r0, c0 = int(round(z + off + init[i, j, 0])), int(round(s + init[i, j, 1]))
            rr = np.clip(r0 + q, 0, len(f2) - 1)
            B = sliding_window_view(f2[rr][:, (c0 + q) % ns], (len(o), len(o)), axis=(0, 1))
            M = sliding_window_view(m2[rr][:, (c0 + q) % ns] & (r0 + q >= 0)[:, None], (len(o), len(o)))
            ww = M * w
            n = ww.sum((-1, -2)) + 1e-6
            num = da = db = 0
            for ch in range(3):
                X, Y = A[..., ch], B[:, :, ch]
                mx, my = (ww * X).sum((-1, -2)) / n, (ww * Y).sum((-1, -2)) / n
                num = num + (ww * X * Y).sum((-1, -2)) / n - mx * my
                da = da + (ww * X * X).sum((-1, -2)) / n - mx ** 2
                db = db + (ww * Y * Y).sum((-1, -2)) / n - my ** 2
            cc = num / np.sqrt((np.maximum(da, 0) + FAINT) * (np.maximum(db, 0) + FAINT)) * (n / w.sum() > 0.5) - cost
            if joint:
                volume[i, j] = cc
                continue
            p = np.unravel_index(cc.argmax(), cc.shape)
            U[i, j] = [r0 + sh[p[0]] - z - off, c0 + sh[p[1]] - s]
            score[i, j] = cc[p]
    if joint:                                       # init is the same for every cell here
        p = _agree(-volume, BEND, JUMP)
        score = np.take_along_axis(volume.reshape(*score.shape, -1), (p[..., 0] * len(sh) + p[..., 1])[..., None], -1)[..., 0].astype(float)
        U = init + sh[p]
    return U, score


def _regularise(U, C, s, th, prior):
    """Smooth field through the clear matches; where nothing is clear the previous field stays."""
    U = np.where((C > th)[..., None], U, prior)
    w = np.clip(C - th, 0, 1) + 0.02
    for _ in range(4):
        den = gaussian_filter(w, s, mode=WRAP)
        G = np.stack([gaussian_filter(U[..., q] * w, s, mode=WRAP) / den for q in (0, 1)], -1)
        w = w * np.exp(-(np.linalg.norm(U - G, axis=-1) / 6) ** 2)
    return G


def wall_flow(work, log):
    """Displacement of the cloth pattern between both poses on the unrolled lower wall."""
    bag = Bag.load(work)
    S = np.linalg.inv(np.load(work / "S12.npy"))
    c = o3d.io.read_point_cloud(str(work / "cloth.ply"))
    a1, p1, m1 = _unroll(bag, np.asarray(c.points), np.asarray(c.colors) * 255, 0, bag.height + 0.2)
    c = o3d.io.read_point_cloud(str(work / "pc_pose_2.ply"))
    P = apply(S, np.asarray(c.points))
    q = (np.abs(P[:, 0]) < bag.ax + 1.75) & (np.abs(P[:, 1] - bag.mid(P[:, 2])) < 1.3) & (P[:, 2] > -0.6) & (P[:, 2] < bag.height + 0.4)
    P, C = P[q], np.asarray(c.colors)[q] * 255
    np.savez(work / "points2.npz", P=P.astype(np.float32), C=C.astype(np.uint8))
    a2, p2, m2 = _unroll(bag, P, C, Z2, bag.height + 0.2)

    def high_pass(a):
        f = _color_features(a, 1.2, 4.5)
        return np.stack([f[..., q] - gaussian_filter(f[..., q], FOLDS, mode=WRAP) for q in range(3)], -1)

    f1, f2 = high_pass(a1), high_pass(a2)
    gz, gs = np.arange(0, ROWS, 6), np.arange(0, a1.shape[1], 8)
    G = np.zeros((len(gz), len(gs), 2))
    for joint, (hw, rad, step, s, th) in zip((True, False, False), ((28, 44, 4, (1.5, 2), 0.45), (16, 12, 2, (1, 1.2), 0.5), (11, 5, 1, (0.8, 1.0), 0.5))):
        U, cc = _match_grid(f1, m1, f2, m2, gz, gs, G, hw, rad, step, joint)
        G = _regularise(U, cc, s, th, U if joint else G)
    np.savez(work / "flow.npz", G=G, C=cc, p1=p1, p2=p2)
    med = float(np.median(cc[4:16]))
    log(f"wall pattern flow: median correlation {med:.2f}")
    return {"wall_correlation": round(med, 3)}


# ------------------------------------------------------------------ strips below the source line
def _geodesic(V, F, line):
    """Distance along the cloth from the source line and the line index it comes from."""
    e = edges(F)
    n = len(V)
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = A + A.T
    A = (A @ A + A).tocoo()
    k = A.row < A.col
    i, j = A.row[k], A.col[k]
    w = np.linalg.norm(V[i] - V[j], axis=1)
    G = coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    src = cKDTree(V).query(line)[1]
    first = np.full(n, -1.0)
    for v in np.unique(src):
        h = np.where(src == v)[0]
        first[v] = h.mean() if np.ptp(h) < 50 else h[0]
    D, _, S = dijkstra(G, directed=True, indices=np.unique(src), return_predecessors=True, min_only=True)
    return D, np.where(S >= 0, first[S], -1)


def _strip_image(V, C, D, K, below, rows=200):
    ix = np.where(below & (D < rows * HS) & (K >= 0))[0]
    uv = np.c_[D[ix] / HS, K[ix]]
    lo, hi = uv[:, 1] < 60, uv[:, 1] > NK - 60
    uv, ix = np.vstack([uv, uv[lo] + [0, NK], uv[hi] - [0, NK]]), np.r_[ix, ix[lo], ix[hi]]
    g = np.stack(np.meshgrid(np.arange(rows), np.arange(NK), indexing="ij"), -1).reshape(-1, 2)
    d, i = cKDTree(uv).query(g, k=3, workers=-1)
    return C[ix[i]].mean(1).reshape(rows, NK, 3), V[ix[i]].mean(1).reshape(rows, NK, 3), (d[:, 0] < 2.5).reshape(rows, NK)


def cloth_strips(work, log):
    """Straighten the cloth below a reliable line of both poses into (distance, perimeter) images."""
    bag = Bag.load(work)
    b = np.load(work / "body.npz")
    V1, F1 = compact(b["V"], b["F"][(b["V"][:, 2] < 0.6)[b["F"]].all(1)])
    V2, F2 = read_mesh(work / "raw_pose_2.ply")
    V2 = apply(np.linalg.inv(np.load(work / "S12.npy")), V2)
    V2, F2 = clean(*compact(V2, F2[(V2[:, 2] < 1.0)[F2].all(1)]))
    m = o3d_mesh(V2, F2).subdivide_midpoint(1)
    V2, F2 = np.asarray(m.vertices), np.asarray(m.triangles).astype(np.int64)

    def colors(name, V, zmax):
        d = np.load(work / name)
        q = d["P"][:, 2] < zmax
        return d["C"][q][cKDTree(d["P"][q]).query(V, k=3, workers=-1)[1]].mean(1)

    C1, C2 = colors("points1.npz", V1, 0.7), colors("points2.npz", V2, 1.3)
    fl = np.load(work / "flow.npz")
    G, cc = fl["G"], fl["C"]
    ns = fl["p1"].shape[1]
    si, zi = np.arange(NK) * ns / NK, Z_SRC / PX

    def sample(A):
        return map_coordinates(np.c_[A, A[:, :1]], [np.full(NK, zi / 6), si / 8], order=1, mode="nearest")

    A1 = gaussian_filter1d(fl["p1"][int(zi), si.astype(int)], 2, axis=0, mode="wrap")
    r, c = zi - Z2 / PX + sample(G[..., 0]), (si + sample(G[..., 1])) % ns
    A2 = np.stack([map_coordinates(fl["p2"][..., q], [r, c], order=1, mode="grid-wrap") for q in range(3)], 1)
    A2 = gaussian_filter1d(A2, 3, axis=0, mode="wrap")
    out = {}
    for tag, V, F, C, line in (("1", V1, F1, C1, A1), ("2", V2, F2, C2, A2)):
        D, K = _geodesic(V, F, line)
        sa = bag.coords(line)[0]
        o = np.argsort(sa)
        below = V[:, 2] < np.interp(bag.coords(V)[0], sa[o], line[o, 2], period=bag.per)
        I, P, M = _strip_image(V, C, D, K, below)
        out |= {"V" + tag: V, "F" + tag: F, "C" + tag: C, "D" + tag: D, "K" + tag: K, "B" + tag: below,
                "I" + tag: I, "P" + tag: P, "M" + tag: M}
    np.savez(work / "strips.npz", **out)
    log(f"cloth strips ready (source line correlation {np.median(sample(cc)):.2f})")


def seam_on_pose2(work, log):
    """Closed path on the pose-2 mesh lying on the same threads as the body's foot edge."""
    d = np.load(work / "strips.npz")
    V2, F2, D2, K2 = d["V2"], d["F2"], d["D2"], d["K2"]
    b = np.load(work / "body.npz")
    R = b["V"][b["rim"]]
    i = cKDTree(d["V1"]).query(R)[1]
    Dr, Kr = d["D1"][i], d["K1"][i].astype(float)
    f1, f2 = _color_features(d["I1"], 2, 4), _color_features(d["I2"], 2, 4)
    M1, M2 = d["M1"], d["M2"]

    depth = np.full(NK, np.nan)                     # strip row of the foot edge
    for k in range(NK):
        q = np.abs((Kr - k + NK / 2) % NK - NK / 2) < 4
        if q.any():
            depth[k] = np.median(Dr[q])
    x, g = np.arange(NK), ~np.isnan(depth)
    depth = gaussian_filter1d(np.interp(x, x[g], depth[g], period=NK), 5, mode="wrap")

    cols, win = np.arange(0, NK, 8), np.arange(-16, 17)

    def search(center, rad_d, rad_k):
        """Correlation of every (row shift, column shift) within +-rad of center, per column."""
        vol = np.zeros((len(cols), 2 * rad_d + 1, 2 * rad_k + 1))
        for n, k in enumerate(cols):
            e = max(int(depth[k] / HS) - 4, 14)
            rd = np.arange(max(e - 44, 2), min(e, len(f1)))
            A, wa = f1[rd][:, (k + win) % NK], M1[rd][:, (k + win) % NK]
            c0, c1 = center[n]
            for i in range(2 * rad_d + 1):
                r = rd + c0 - rad_d + i
                rc = np.clip(r, 0, len(f2) - 1)
                for j in range(2 * rad_k + 1):
                    cc = (k + c1 - rad_k + j + win) % NK
                    w = wa & M2[rc][:, cc] & (r >= 0)[:, None]
                    if w.sum() < 300:
                        continue
                    a, q = A[w] - A[w].mean(0), f2[rc][:, cc][w]
                    q = q - q.mean(0)
                    vol[n, i, j] = ((a * q).sum() / np.sqrt(((a ** 2).sum() + FAINT * w.sum()) * ((q ** 2).sum() + FAINT * w.sum()))
                                    - 0.0015 * np.hypot(i - rad_d, j - rad_k))
        return vol

    rd, rk = 15, 14
    c = np.tile([1, 0], (len(cols), 1))
    vol = search(c, rd, rk)
    U = c + _agree(-vol[None], 0.02, 0.3)[0] - [rd, rk]
    # how well the threads agree where the seam really goes; clear columns may still move by a few pixels
    G = np.stack([gaussian_filter1d(U[:, q].astype(float), 1.5, mode="wrap") for q in (0, 1)], 1)
    c = G.round().astype(int)
    vol = search(c, 3, 3).reshape(len(cols), -1)
    top = vol.max(1)
    w = np.clip(top - 0.45, 0, 1) + 0.05
    U = c + np.stack(np.unravel_index(vol.argmax(1), (7, 7)), 1) - 3
    U = np.where((top > 0.45)[:, None], U, G)
    den = gaussian_filter1d(w, 2.5, mode="wrap")
    G = np.stack([gaussian_filter1d(U[:, q] * w, 2.5, mode="wrap") / den for q in (0, 1)], 1)
    conf = gaussian_filter1d(top, 1.5, mode="wrap")
    score, good = float(np.median(top)), float((conf > 0.45).mean())
    np.savez(work / "seam_match.npz", k=cols, dd=G[:, 0], dk=G[:, 1], conf=conf)

    ix = np.where(d["B2"] & (K2 >= 0))[0]
    T = cKDTree(np.c_[np.tile(D2[ix] / HS, 3), np.r_[K2[ix], K2[ix] + NK, K2[ix] - NK]])
    want = np.c_[Dr / HS + np.interp(Kr, cols, G[:, 0], period=NK), (Kr + np.interp(Kr, cols, G[:, 1], period=NK)) % NK]
    tgt = np.tile(ix, 3)[T.query(want)[1]]

    seg = np.linalg.norm(np.roll(R, -1, 0) - R, axis=1)
    L, tot = np.r_[0, np.cumsum(seg)[:-1]], float(seg.sum())
    ear, pins, span = np.zeros(len(R), bool), [], 0.6
    for side in (1, -1):                            # pressed corner ears: no pattern to follow, pin their tips
        lo1, lo2 = np.where(R[:, 2] < 0.12)[0], np.where(V2[:, 2] < -0.05)[0]
        if not len(lo1) or not len(lo2):
            continue
        a, v = lo1[np.argmax(side * R[lo1, 0])], lo2[np.argmax(side * V2[lo2, 0])]
        if np.ptp(R[side * R[:, 0] > side * R[a, 0] - 0.1, 1]) > 0.4:
            continue                                # blunt end: a flat box base, not an ear
        if side * R[a, 0] < 0.9 * np.max(side * R[:, 0]) or np.linalg.norm(V2[v, :2] - R[a, :2]) > 0.9:
            continue
        ear |= np.abs((L - L[a] + tot / 2) % tot - tot / 2) < span
        pins.append((int(a), int(v)))
    way = [(int(a), int(tgt[a])) for a in np.searchsorted(L, np.arange(0, tot - 0.06, 0.12)) if a < len(R) and not ear[a]]
    way = sorted(dict(way + pins).items())
    way = [p for n, p in enumerate(way) if p[1] != way[n - 1][1]]

    e = edges(F2)
    w = np.linalg.norm(V2[e[:, 0]] - V2[e[:, 1]], axis=1)
    Gm = _min_graph(e, w, len(V2))
    path, lab = [], []
    for n, (ra, va) in enumerate(way):
        rb, vb = way[(n + 1) % len(way)]
        dist, P = dijkstra(Gm, indices=va, return_predecessors=True, limit=2.5)
        if not np.isfinite(dist[vb]):
            raise ClothBagError("Đường chân túi trên ảnh mặt dưới bị đứt: vùng vải quanh đáy ở tư thế 2 bị thủng.")
        p = [vb]
        while p[-1] != va:
            p.append(int(P[p[-1]]))
        p = p[::-1]
        l0, l1 = L[ra], L[rb] + (tot if rb <= ra else 0)
        cl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(V2[p], axis=0), axis=1))]
        path += p[:-1]
        lab += list((l0 + (l1 - l0) * cl[:-1] / max(cl[-1], 1e-9)) % tot)
    len2 = float(np.linalg.norm(V2[path] - V2[np.roll(path, 1)], axis=1).sum())
    np.savez(work / "seam.npz", path=np.array(path), lab=np.array(lab), L=L, tot=tot)
    log(f"seam: correlation {score:.2f}, reliable on {good:.0%} of the edge, length {tot:.2f} vs {len2:.2f}, ears {len(pins)}")
    return {"seam_correlation": round(score, 3), "seam_reliable": round(good, 3), "seam_length_ratio": round(len2 / tot, 3), "ears": len(pins)}


def _min_graph(e, w, n):
    """Undirected edge graph without summing the two copies of shared edges."""
    s = np.sort(e, 1)
    _, i = np.unique(s[:, 0] << 32 | s[:, 1], return_index=True)
    a, b, w = s[i, 0], s[i, 1], w[i]
    return coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
