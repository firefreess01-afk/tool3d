"""Base cut out of pose 2 and laid under the body, plus the inner cloth layer and the texturing inputs."""
from __future__ import annotations

import json

import numpy as np
import open3d as o3d
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from core.cloth_bag.body import half_girth, trim_mouth, vertex_normals
from core.cloth_bag.common import (Bag, ClothBagError, adjacency, apply, compact, drop_nonmanifold, edge_key, edges, fill, largest,
                                   loops, o3d_mesh, ray_scene, read_mesh, write_mesh)

CLOTH_MM = 0.62


def _cut_along(V, F, path):
    """Faces on the lower side of a closed vertex path: every face goes to the side of the path it is nearer to.

    Growing from both sides instead of splitting keeps working when a loose thread or a Poisson bridge
    connects wall and base somewhere next to the path.
    """
    e = edges(F)
    fi = np.tile(np.arange(len(F)), 3)
    k = edge_key(np.sort(e, 1))
    o = np.argsort(k, kind="stable")
    ks = k[o]
    m = ks[1:] == ks[:-1]
    a, c, kk = fi[o][:-1][m], fi[o][1:][m], ks[1:][m]
    way = np.c_[path, np.roll(path, -1)]
    free = ~np.isin(kk, edge_key(np.sort(way, 1)))
    ek = edge_key(e)
    left, right = fi[np.isin(ek, edge_key(way))], fi[np.isin(ek, edge_key(way[:, ::-1]))]
    left, right = np.setdiff1d(left, right), np.setdiff1d(right, left)
    if not len(left) or not len(right):
        raise ClothBagError("Không tách được miếng đáy khỏi tư thế 2 (đường cắt không khép kín).")
    G = coo_matrix((np.ones(free.sum()), (a[free], c[free])), shape=(len(F),) * 2).tocsr()
    G = G + G.T
    dist = [dijkstra(G, indices=s, unweighted=True, min_only=True) for s in (left, right)]
    side = [(dist[0] < dist[1]), (dist[1] < dist[0])]
    if min(s.sum() for s in side) < 0.01 * len(F):
        raise ClothBagError("Không tách được miếng đáy khỏi tư thế 2 (đường cắt không khép kín).")
    z = [V[F[s]].mean((0, 1))[2] for s in side]
    return F[side[int(np.argmin(z))]]


def lay_base(work, log, max_iters=80):
    """As-rigid-as-possible relaxation: base border on the body's foot edge, cloth lengths kept, resting on the table."""
    d = np.load(work / "strips.npz")
    s = np.load(work / "seam.npz")
    b = np.load(work / "body.npz")
    R, path, tot = b["V"][b["rim"]], s["path"], float(s["tot"])
    lab = np.full(len(d["V2"]), np.nan)
    lab[path] = s["lab"]
    Q, F, lab = compact(d["V2"], _cut_along(d["V2"], d["F2"], path), lab)
    Q, F, lab = compact(Q, drop_nonmanifold(F), lab)
    e = edges(F)
    _, comp = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(Q),) * 2), directed=False)
    F = F[comp[F[:, 0]] == np.bincount(comp[F[:, 0]]).argmax()]
    Q, F, lab = compact(Q, F, lab)
    Q, F, _ = fill(Q, F, 0.2, 0.01)
    lab = np.r_[lab, np.full(len(Q) - len(lab), np.nan)]
    loop = np.array(loops(F)[-1])
    pos = lab[loop]
    ok = ~np.isnan(pos)
    if ok.mean() < 0.5:
        raise ClothBagError("Viền miếng đáy không theo đường chân túi: vùng quanh đáy ở tư thế 2 bị thủng.")
    un = np.unwrap(pos[ok] * 2 * np.pi / tot) * tot / 2 / np.pi
    g = np.sign(un[-1] - un[0])
    ii = np.arange(len(loop))
    u = np.interp(ii, ii[ok], un * g)
    u = (np.maximum.accumulate(u) + np.minimum.accumulate(u[::-1])[::-1]) / 2
    u = gaussian_filter1d(u, 3, mode="nearest")
    cover = (u[-1] - u[0]) / tot
    if not 0.9 < cover < 1.1:
        raise ClothBagError(f"Viền miếng đáy chỉ khớp {cover:.0%} chu vi chân túi.")
    pos = (u * g) % tot
    Rc, Lc = np.vstack([R, R[:1]]), np.r_[s["L"], tot]
    tgt = np.stack([np.interp(pos, Lc, Rc[:, j]) for j in range(3)], 1)

    n = len(Q)
    I, J, X = [], [], []
    for a, b_, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        p, q = Q[F[:, a]] - Q[F[:, c]], Q[F[:, b_]] - Q[F[:, c]]
        cot = np.clip((p * q).sum(1) / (np.linalg.norm(np.cross(p, q), axis=1) + 1e-12), 0.05, 5) / 2
        I += [F[:, a], F[:, b_]]
        J += [F[:, b_], F[:, a]]
        X += [cot, cot]
    A = coo_matrix((np.concatenate(X), (np.concatenate(I), np.concatenate(J))), shape=(n, n)).tocsr()
    Lp = (diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
    fixed = np.zeros(n, bool)
    fixed[loop] = True
    fr = np.where(~fixed)[0]
    P = np.zeros_like(Q)
    P[loop] = tgt
    P[fr] = splu(Lp[fr][:, fr].tocsc()).solve(-(Lp[fr][:, loop] @ tgt))
    deep = cKDTree(Q[loop]).query(Q)[0] > 0.30
    mu = np.where(fixed, 0, np.where(deep, 0.02, 0.002))
    AA = (Lp + diags(mu)).tocsr()
    S, side = splu(AA[fr][:, fr].tocsc()), AA[fr][:, loop] @ tgt
    co = A.tocoo()
    i, j, w = co.row, co.col, co.data
    eq = Q[i] - Q[j]
    for it in range(max_iters):
        ep = P[i] - P[j]
        M = np.stack([np.bincount(i, w * eq[:, x] * ep[:, y], n) for x in range(3) for y in range(3)], 1).reshape(n, 3, 3)
        U, _, Vt = np.linalg.svd(M)
        U[:, :, 2] *= np.sign(np.linalg.det(U @ Vt))[:, None]
        Ro = np.transpose(U @ Vt, (0, 2, 1))
        rhs = 0.5 * w[:, None] * np.einsum("nab,nb->na", Ro[i] + Ro[j], eq)
        B = np.stack([np.bincount(i, rhs[:, x], n) for x in range(3)], 1)
        T = P.copy()
        T[:, 2] = np.where(deep, 0, np.maximum(T[:, 2], 0))
        B += mu[:, None] * T
        new = S.solve(B[fr] - side)
        step = np.abs(new - P[fr]).max()
        P[fr] = new
        if step < 0.002:
            break
    P[~fixed, 2] = np.maximum(P[~fixed, 2], 0)
    r = np.percentile(np.linalg.norm(P[i] - P[j], axis=1) / np.linalg.norm(eq, axis=1), (1, 50, 99))
    A = adjacency(F, n)                              # iron out the wrinkles squeezed next to the seam
    w = np.clip((0.22 - cKDTree(Q[loop]).query(Q)[0]) / 0.12, 0.08, 1) * ~fixed
    for _ in range(25):
        P += 0.5 * w[:, None] * (A @ P - P)
    P[~fixed, 2] = np.maximum(P[~fixed, 2], 0)
    np.savez(work / "base.npz", P=P, Q=Q, F=F, loop=loop, s=pos)
    log(f"base: {len(F)} faces, cloth stretch p1/p50/p99 {r.round(2).tolist()} after {it + 1} steps")
    return {"base_stretch_p1_p50_p99": r.round(3).tolist()}


def build_shell(work, size_mm, size_ref, log):
    """Final body, inner cloth and the three meshes + plan handed to Metashape for texturing."""
    bag = Bag.load(work)
    V, F, top, low = trim_mouth(work, bag)
    girth = half_girth(V, bag.height)
    ref = girth if size_ref == "flat_width" else float(np.ptp(V, 0).max())
    bag.mm = float(size_mm) / ref
    bag.save(work)

    A = adjacency(F, len(V))
    N = vertex_normals(V, F, A)
    if ((N[:, :2] * bag.coords(V)[2]).sum(1) > 0).mean() < 0.5:
        raise ClothBagError("Mặt lưới thân túi bị lật ngược.")
    Vi = V - N * (CLOTH_MM / bag.mm)
    inside = np.ones(len(V), bool)
    inside[np.r_[top, low]] = False
    for _ in range(3):
        Vi += 0.5 * (A @ Vi - Vi) * inside[:, None]
    m = o3d_mesh(Vi, F[:, ::-1]).simplify_quadric_decimation(400000, boundary_weight=50.0)
    vi, fi = largest(np.asarray(m.vertices), drop_nonmanifold(np.asarray(m.triangles).astype(np.int64)))

    # supports inside the bag hide the cloth behind them: added as occluders while texturing, dropped later
    T1 = np.load(work / "frame1.npy")
    rv, rf = read_mesh(work / "raw_pose_1.ply")
    rv = apply(T1, rv)
    far = ray_scene(V, F).compute_distance(o3d.core.Tensor(rv.astype(np.float32))).numpy() > 0.012
    k = far & (rv[:, 2] > 0.5) & (bag.coords(rv)[1] < bag.coords(V[cKDTree(V).query(rv, workers=-1)[1]])[1])
    of = rf[k[rf].all(1)]
    ov, of = compact(rv, of) if len(of) else (np.zeros((0, 3)), np.zeros((0, 3), np.int64))

    back = np.linalg.inv(T1)
    b = np.load(work / "base.npz")
    write_mesh(work / "m_body.ply", apply(back, V), F)
    write_mesh(work / "m_inner.ply", np.vstack([apply(back, vi), apply(back, ov)]), np.vstack([fi, of + len(vi)]))
    write_mesh(work / "m_base.ply", apply(np.load(work / "S12.npy"), b["Q"]), b["F"])
    np.savez(work / "shell.npz", V=V, F=F, top=top, low=low, vi=vi, fi=fi)
    T = T1 @ np.array(json.loads((work / "cams.json").read_text(encoding="utf-8"))["pose_1"]["T"])
    plan = {"frame": T.tolist(), "parts": [
        {"name": "body", "chunk": "pose_1", "pages": 2, "fill": True},
        {"name": "inner", "chunk": "pose_1", "pages": 1, "fill": False, "min_camera_z": bag.height + 0.1},
        {"name": "base", "chunk": "pose_2", "pages": 1, "fill": True}]}
    (work / "texture_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    size = (np.ptp(V, 0) * bag.mm).round(1).tolist()
    log(f"body {len(F)} faces, inner {len(fi)}, scale {bag.mm:.2f} mm/unit, flat width {girth * bag.mm:.0f} mm, size {size} mm")
    return {"mm_per_unit": round(bag.mm, 4), "flat_width_mm": round(girth * bag.mm, 1), "body_size_mm": size}
