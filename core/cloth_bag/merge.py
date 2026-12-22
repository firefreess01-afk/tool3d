"""Stitch body + inner cloth + base, balance their tones across the seam and write the master OBJ."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from core.cloth_bag.common import (Bag, ClothBagError, adjacency, apply, edge_key, edges, loops, mouth_and_foot, mtl_maps, read_obj,
                                   smoothstep)
from core.cloth_bag.match import HS, NK, WRAP

Image.MAX_IMAGE_PIXELS = None
NS = 600  # samples around the seam


def bary(n):
    return [(i / n, q / n, 1 - (i + q) / n) for i in range(n + 1) for q in range(n + 1 - i)]


def wrap1(x, s):
    return gaussian_filter1d(x, s, axis=0, mode="wrap")


def pixels(uv, size):
    return (np.clip(((1 - uv[:, 1]) * size).astype(int), 0, size - 1), np.clip((uv[:, 0] * size).astype(int), 0, size - 1))


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


class Part:
    """One textured OBJ with its split vertices welded."""

    def __init__(self, work, name, T=None):
        V, self.T, F, self.FT, self.M = read_obj(work / f"tex_{name}.obj")
        if T is not None:
            V = apply(T, V)
        u, i = np.unique(V.round(6), axis=0, return_inverse=True)
        i = i.ravel()
        self.V = np.zeros_like(u)
        self.V[i] = V
        self.F = i[F]
        self.maps = mtl_maps(work / f"tex_{name}.mtl")

    def keep(self, m):
        self.F, self.FT, self.M = self.F[m], self.FT[m], self.M[m]
        u, x = np.unique(self.F, return_inverse=True)
        self.V, self.F = self.V[u], x.reshape(-1, 3)

    def sample(self, idx):
        """Mean texture colour of faces idx."""
        o = np.zeros((len(idx), 3))
        for k, p in self.maps.items():
            q = np.where(self.M[idx] == k)[0]
            if len(q):
                im = load(p)
                uv = self.T[self.FT[idx[q]]]
                for b in ((.33, .33, .34), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6)):
                    o[q] += im[pixels(np.einsum("j,ijk->ik", b, uv), im.shape[0])] / 4.0
        return o


def zip_loops(A, ua, B, ub, per, off_b):
    """Triangle strip between two loops parameterised on the same closed length. Returns faces, owner vertex of A, A."""
    def start(X, u):
        if np.median(np.diff(u)) < 0:
            X, u = X[::-1], u[::-1]
        i = int(np.argmin(u))
        X, u = np.roll(X, -i), np.roll(u, -i)
        n, ix = len(u), np.arange(len(u))
        u = np.where((ix > n // 2) & (u < per * 0.25), per, np.where((ix < n // 2) & (u > per * 0.75), 0, u))
        u = np.maximum.accumulate(u)
        return X, np.r_[u, per + u[0]]

    A, ua = start(A, ua)
    B, ub = start(B, ub)
    na, nb, i, q, T, own = len(A), len(B), 0, 0, [], []
    while i < na or q < nb:
        a0, b0 = A[i % na], B[q % nb] + off_b
        if q >= nb or (i < na and ua[i + 1] <= ub[q + 1]):
            i += 1
            T.append((a0, b0, A[i % na]))
        else:
            q += 1
            T.append((a0, b0, B[q % nb] + off_b))
        own.append(a0)
    return np.array(T), np.array(own), A


def zip_oriented(F, *args):
    T, own, A = zip_loops(*args)
    e = edges(F)
    return (T if np.isin(A[0] << 32 | A[1], edge_key(e)) else T[:, [0, 2, 1]]), own


def owner_uv(part, own):
    """Texture point (a constant texel) for every strip triangle, taken from a face touching its owner vertex."""
    f, c = np.where(np.isin(part.F, own))
    v = part.F[f, c]
    u, first = np.unique(v, return_index=True)
    sf = f[first[np.searchsorted(u, own)]]
    return part.T[part.FT[sf]].mean(1), part.M[sf]


def apply_gain(im, uv, g, res):
    """Multiply a texture by per-corner gains spread over the UV plane."""
    y, x = pixels(uv, res)
    a, c = np.zeros((res, res, 3)), np.zeros((res, res))
    np.add.at(a, (y, x), g)
    np.add.at(c, (y, x), 1)
    ix = distance_transform_edt(c == 0, return_indices=True)[1]
    M = (a / np.maximum(c, 1)[..., None])[ix[0], ix[1]]
    o = im.astype(np.float32)
    for q in range(3):
        o[..., q] *= np.asarray(Image.fromarray(gaussian_filter(M[..., q], 0.8).astype(np.float32)).resize(im.shape[1::-1], Image.BILINEAR))
    return np.clip(o, 0, 255).astype(np.uint8)


def merge_parts(work, out_obj, log):
    bag = Bag.load(work)
    mm, off = bag.mm, 0
    T1, S12 = np.load(work / "frame1.npy"), np.load(work / "S12.npy")
    shell, bs, seam = np.load(work / "shell.npz"), np.load(work / "base.npz"), np.load(work / "seam.npz")
    foot = np.load(work / "body.npz")
    R = foot["V"][foot["rim"]]                                   # foot edge of the body = the seam
    with ThreadPoolExecutor(3) as ex:
        body, inner, base = ex.map(lambda a: Part(work, *a), (("body", T1), ("inner", T1), ("base",)))
    inner.keep((cKDTree(shell["vi"]).query(inner.V, workers=-1)[0] < 3e-4)[inner.F].all(1))  # drop the occluders
    d, j = cKDTree(apply(S12, bs["Q"])).query(base.V, workers=-1)
    if d.max() > 1e-2:
        raise ClothBagError("Lưới đáy sau khi phủ texture không khớp lưới gốc.")
    base.V = bs["P"][j].copy()
    e, r = cKDTree(bs["Q"][bs["loop"]]).query(bs["Q"][j])         # base never bulges above the seam
    cap = np.maximum(bs["P"][bs["loop"]][r, 2] - 0.9 * e, 0) + 0.002
    base.V[e > 1e-6, 2] = np.minimum(base.V[:, 2], cap)[e > 1e-6]

    # ---- join mouth and foot
    top, low = mouth_and_foot(body.V, body.F)
    itop = mouth_and_foot(inner.V, inner.F)[0]
    rim_base = np.array(loops(base.F)[-1])
    rt = body.V[top]
    L = np.r_[0, np.cumsum(np.linalg.norm(np.roll(rt, -1, 0) - rt, axis=1))]
    T_mouth, own1 = zip_oriented(body.F, top, L[:-1], itop, L[cKDTree(rt).query(inner.V[itop])[1]], L[-1], len(body.V))
    s = np.full(len(bs["Q"]), np.nan)
    s[bs["loop"]] = bs["s"]
    sp = s[j[rim_base]]
    ok = ~np.isnan(sp)
    off = len(body.V) + len(inner.V)
    T_foot, own2 = zip_oriented(body.F, low, seam["L"][cKDTree(R).query(body.V[low])[1]], rim_base[ok], sp[ok], float(seam["tot"]), off)
    V = np.vstack([body.V, inner.V, base.V])
    V = _soften_seam(V, np.vstack([body.F, T_foot, base.F + off]), np.r_[low, rim_base + off], R)
    longest = max(np.linalg.norm(V[T[:, a]] - V[T[:, b]], axis=1).max() for T in (T_mouth, T_foot) for a, b in ((0, 1), (1, 2), (2, 0))) * mm
    u1, m1 = owner_uv(body, own1)
    u2, m2 = owner_uv(body, own2)

    # ---- colours
    strips = np.load(work / "strips.npz")
    g_body, g_base, tone = _tone_gains(body, base, strips, R)
    images = {("body", k): load(p).copy() for k, p in body.maps.items()}
    n = _recolor_foot(work, bag, body, base, strips, bs, j, seam, low, R, g_body, g_base, images)
    log(f"seam tone steps {tone}, {n} foot faces recoloured from pose 2")
    jobs = {}
    for k, p in body.maps.items():
        m = body.M == k
        jobs["body", k] = (p, apply_gain(images["body", k], body.T[body.FT[m]].reshape(-1, 2), g_body[body.F[m]].reshape(-1, 3), 2048))
    for k, p in base.maps.items():
        m = base.M == k
        jobs["base", k] = (p, apply_gain(load(p), base.T[base.FT[m]].reshape(-1, 2), g_base[base.F[m]].reshape(-1, 3), 1024))
    seen = []
    for k, p in inner.maps.items():
        im, kept = _paint_inner(work, bag, inner, k, p, body.V)
        seen.append(kept)
        jobs["inner", k] = (p, im)
    log(f"inner cloth: {np.mean(seen):.0%} from direct photos, rest from the outside of the same cloth")

    # ---- write
    out_dir, stem = out_obj.parent, out_obj.stem
    names = {key: f"{stem}_{key[0]}{n}.png" for n, key in enumerate(jobs)}
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda key: Image.fromarray(jobs[key][1]).save(out_dir / names[key], compress_level=3), jobs))
    mat = {key: f"{key[0]}_{n}" for n, key in enumerate(jobs)}
    mtl = out_obj.with_suffix(".mtl")
    mtl.write_text("".join(f"newmtl {mat[key]}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nillum 1\nmap_Kd {names[key]}\n\n" for key in jobs), encoding="utf-8")
    X = V.copy()
    X[:, :2] -= (body.V.min(0) + body.V.max(0))[:2] / 2
    X *= mm
    nt = np.cumsum([0, len(body.T), len(inner.T), len(base.T), len(u1)])
    groups = []
    for k in body.maps:
        m = body.M == k
        groups += [(mat["body", k], body.F[m], body.FT[m])]
        for T, uv0, ms in ((T_mouth, nt[3], m1), (T_foot, nt[4], m2)):
            t = np.where(ms == k)[0]
            groups.append((mat["body", k], T[t], np.repeat((uv0 + t)[:, None], 3, 1)))
    for name, part, voff, toff in (("inner", inner, len(body.V), nt[1]), ("base", base, off, nt[2])):
        for k in part.maps:
            m = part.M == k
            groups.append((mat[name, k], part.F[m] + voff, part.FT[m] + toff))
    UV = np.vstack([body.T, inner.T, base.T, u1, u2])
    _write_obj(out_obj, mtl.name, X, UV, groups)
    F = np.vstack([body.F, T_mouth, T_foot, inner.F + len(body.V), base.F + off])
    _, c = np.unique(edge_key(np.sort(edges(F), 1)), return_counts=True)
    shift = np.eye(4)
    shift[:2, 3] = -(body.V.min(0) + body.V.max(0))[:2] / 2
    np.save(work / "frame_to_mm.npy", np.diag([mm, mm, mm, 1]) @ shift @ T1)
    info = {"faces": len(F), "vertices": len(X), "nonmanifold_edges": int((c > 2).sum()), "open_edges": int((c == 1).sum()),
            "longest_seam_edge_mm": round(float(longest), 2), "bbox_min": X.min(0).round(3).tolist(), "bbox_max": X.max(0).round(3).tolist(),
            "size_mm": np.ptp(X, 0).round(1).tolist(), "inner_photo_share": round(float(np.mean(seen)), 3), "mtl": str(mtl),
            "textures": [str(out_dir / names[k]) for k in jobs], "maps": {mat[k]: names[k] for k in jobs}}
    log(f"master OBJ: {len(F)} faces, size {info['size_mm']} mm, nonmanifold {info['nonmanifold_edges']}")
    return info


def _soften_seam(V, F, seam_ids, R):
    """Round the crease along the seam, less at the corner tips."""
    d = np.full(len(V), 9.0)
    cand = np.unique(F)
    cand = cand[V[cand, 2] < 0.5]
    d[cand] = cKDTree(V[seam_ids]).query(V[cand], workers=-1)[0]
    loc = np.where(d < 0.16)[0]
    mp = np.full(len(V), -1)
    mp[loc] = np.arange(len(loc))
    lf = mp[F]
    A = adjacency(lf[(lf >= 0).all(1)], len(loc))
    tip = np.minimum(np.abs(V[loc, 0] - R[:, 0].min() - 0.15), np.abs(V[loc, 0] - R[:, 0].max() + 0.08))
    w = np.clip((0.13 - d[loc]) / 0.08, 0, 1) * np.clip((tip - 0.15) / 0.35, 0.12, 1)
    X = V[loc].copy()
    for _ in range(45):
        X += 0.5 * w[:, None] * (A @ X - X)
    X[:, 2] = np.maximum(X[:, 2], 0)
    V = V.copy()
    V[loc] = X
    return V


def _tone_gains(body, base, st, R):
    """Per-vertex gains: lift the contact shadow at the foot, then meet in the middle at the seam."""
    def blur(I, M):
        return np.stack([gaussian_filter(I[..., c] * M, (5, 24), mode=WRAP) for c in range(3)], -1) / np.maximum(
            gaussian_filter(M, (5, 24), mode=WRAP), 1e-3)[..., None]

    rho = np.log(np.maximum(blur(st["I1"], st["M1"] * 1.0), 1) / np.maximum(blur(st["I2"], st["M2"] * 1.0), 1))
    ref = wrap1(np.median(rho[2:16], 0), 50)                     # exposure ratio of the two sets on clean wall
    rel = ref - rho
    lum = rel.mean(-1, keepdims=True)
    fade = smoothstep(np.arange(len(rel))[:, None, None] * HS / 0.16)
    shadow = np.exp(np.clip(lum + 0.4 * (rel - lum), -0.1, 0.75) * fade)
    g_body = np.ones((len(body.V), 3))
    lo = np.where(body.V[:, 2] < 0.45)[0]
    T1 = cKDTree(st["V1"])
    ii = T1.query(body.V[lo], workers=-1)[1]
    ok = st["B1"][ii] & (st["K1"][ii] >= 0)
    g_body[lo[ok]] = shadow[np.clip(st["D1"][ii] / HS, 0, 95).astype(int), st["K1"][ii].astype(int) % NK][ok]
    A = adjacency(body.F[(body.V[body.F][:, :, 2] < 0.6).all(1)], len(body.V))
    for _ in range(60):
        g_body[lo] = (0.5 * g_body + 0.5 * (A @ g_body))[lo]
    g_body = np.maximum(g_body, 0.5)
    G, RT = np.exp(ref), cKDTree(R)
    at_rim = G[st["K1"][T1.query(R)[1]].astype(int) % NK]
    e, r = RT.query(base.V, k=12, workers=-1)
    w = 1 / (e + 0.02)
    f = np.clip(e[:, 0] / 0.5, 0, 1)[:, None]
    g_base = (at_rim[r] * w[..., None]).sum(1) / w.sum(1)[:, None] * (1 - f) + np.median(G, 0) * f

    sr = (np.arange(len(R)) / len(R) * NS).astype(int)

    def band(part, gain):
        c = part.V[part.F].mean(1)
        k = np.where(c[:, 2] < 0.6)[0]
        dist, i = RT.query(c[k], workers=-1)
        q = (dist > 0.01) & (dist < 0.07)
        k, i = k[q], i[q]
        col = part.sample(k) * gain[part.F[k]].mean(1)
        ok = col.sum(1) > 20
        a, n = np.zeros((NS, 3)), np.zeros(NS)
        np.add.at(a, sr[i[ok]], col[ok])
        np.add.at(n, sr[i[ok]], 1)
        return wrap1(a, 9) / np.maximum(wrap1(n, 9), 1e-3)[:, None]

    def spread(step, P, k, reach):
        dist, i = RT.query(P, k=k, workers=-1)
        w = 1 / (dist + 0.03)
        return (step[sr[i]] * w[..., None]).sum(1) / w.sum(1)[:, None] * (1 - smoothstep(dist[:, 0] / reach))[:, None]

    log = []
    for _ in range(2):
        step = np.clip(np.log(np.maximum(band(base, g_base), 1) / np.maximum(band(body, g_body), 1)), -0.9, 0.9)
        log.append(np.percentile(np.exp(step.mean(1)), (5, 50, 95)).round(2).tolist())
        g_body[lo] *= np.exp(0.65 * spread(step, body.V[lo], 8, 0.38))
        g_base *= np.exp(-0.35 * spread(step, base.V, 12, 0.5))
    return g_body, g_base, log


def _recolor_foot(work, bag, body, base, st, bs, j, seam, low, R, g_body, g_base, images):
    """Walls folded under by the upper pose are photographed too obliquely there: paint that strip with the
    colours of the same threads in pose 2, only where the pattern match is reliable."""
    RT = cKDTree(R)
    sm = np.load(work / "seam_match.npz")
    zn = np.where(body.V[:, 2] < 0.6)[0]
    P = body.V[zn]
    dR, iR = RT.query(P, workers=-1)
    ii = cKDTree(st["V1"]).query(P, workers=-1)[1]
    K, D = st["K1"][ii].astype(float), st["D1"][ii]
    conf = np.interp(K, sm["k"], sm["conf"], period=NK)
    x0, x1 = R[:, 0].min(), R[:, 0].max()
    alpha = (smoothstep((wrap1(R[:, 2], 40)[iR] - 0.05) / 0.045) * (1 - smoothstep((dR - 0.09) / 0.12)) * smoothstep((conf - 0.4) / 0.15)
             * smoothstep((P[:, 0] - x0 - 0.25) / 0.3) * smoothstep((x1 - 0.25 - P[:, 0]) / 0.2))
    av = np.zeros(len(body.V))
    av[zn] = alpha
    fs = np.where(av[body.F].max(1) > 0.002)[0]
    if not len(fs):
        return 0
    row = np.clip(D / HS + np.interp(K, sm["k"], sm["dd"], period=NK), 0, len(st["P2"]) - 1)
    col = (K + np.interp(K, sm["k"], sm["dk"], period=NK)) % NK
    P2 = np.stack([gaussian_filter(st["P2"][..., c], (1.5, 2.5), mode=WRAP) for c in range(3)], -1)
    X2 = np.stack([map_coordinates(np.concatenate([P2[..., c], P2[:, :1, c]], 1), [row, col], order=1, mode="nearest") for c in range(3)], 1)
    on_rim = np.isin(zn, low)
    o = np.argsort(bs["s"])
    X2[on_rim] = np.stack([np.interp(seam["L"][iR[on_rim]], bs["s"][o], bs["Q"][bs["loop"]][o][:, c], period=float(seam["tot"])) for c in range(3)], 1)
    bad = (K < 0) & ~on_rim
    if bad.any():
        X2[bad] = X2[~bad][cKDTree(P[~bad]).query(P[bad])[1]]
    mp = np.full(len(body.V), -1)
    mp[zn] = np.arange(len(zn))
    lf = mp[body.F]
    A = adjacency(lf[(lf >= 0).all(1)], len(zn))
    for _ in range(150):
        X2 += 0.6 * (~on_rim)[:, None] * (A @ X2 - X2)

    pts = np.load(work / "points2.npz")
    T2, C2 = cKDTree(pts["P"]), pts["C"].astype(float)
    sr = (np.arange(len(R)) / len(R) * NS).astype(int)
    dq, iq = RT.query(base.V, workers=-1)
    q = dq < 0.05
    ring, n = np.zeros((NS, 3)), np.zeros(NS)
    np.add.at(ring, sr[iq[q]], g_base[q])
    np.add.at(n, sr[iq[q]], 1)
    ring = wrap1(ring, 5) / np.maximum(wrap1(n, 5), 1e-3)[:, None]
    near = np.where(dq[base.F].max(1) < 0.12)[0][::7]
    seen = C2[T2.query(bs["Q"][j][base.F[near]].mean(1), k=4, workers=-1)[1]].mean(1)
    ratio = np.median(base.sample(near), 0) / np.maximum(np.median(seen, 0), 1)
    gain = ring[sr[iR]] * ratio / g_body[zn]

    for k in body.maps:
        im = images["body", k]
        f = fs[body.M[fs] == k]
        f = f[(mp[body.F[f]] >= 0).all(1)]
        if not len(f):
            continue
        H, uv, ids, src = im.shape[0], body.T[body.FT[f]], mp[body.F[f]], im.astype(np.float32)
        e = np.maximum(np.ptp(uv[..., 0], 1), np.ptp(uv[..., 1], 1)) * H
        done = np.zeros((H, H), bool)
        for b in np.array(bary(int(np.clip(np.percentile(e, 99) * 1.3, 8, 26)))):
            y, x = pixels(np.einsum("j,ijk->ik", b, uv), H)
            new = ~done[y, x]
            y, x, idn = y[new], x[new], ids[new]
            if not len(y):
                continue
            a = (alpha[idn] @ b)[:, None]
            dn, i = T2.query(np.einsum("j,ijk->ik", b, X2[idn]), k=4, workers=-1)
            w = 1 / (dn + 0.001)
            c = (C2[i] * w[..., None]).sum(1) / w.sum(1)[:, None] * np.einsum("j,ijk->ik", b, gain[idn])
            im[y, x] = np.clip(a * c + (1 - a) * src[y, x], 0, 255)
            done[y, x] = True
        occ = np.zeros((H, H), bool)                             # bleed into the gutter, never into other charts
        occ[pixels(body.T[body.FT[np.setdiff1d(np.where(body.M == k)[0], f)]].mean(1), H)] = True
        y, x = np.where(binary_dilation(done, iterations=3) & ~done & ~binary_dilation(occ, iterations=4))
        ix = distance_transform_edt(~done, return_indices=True)[1]
        im[y, x] = im[ix[0][y, x], ix[1][y, x]]
    return len(fs)


def _paint_inner(work, bag, inner, k, path, body_V):
    """Inner cloth: photos where the inside was seen, elsewhere the outside of the same cloth matched in tone."""
    c = o3d.io.read_point_cloud(str(work / "cloth.ply"))
    TT, CC = cKDTree(np.asarray(c.points)[::2]), np.asarray(c.colors)[::2] * 255
    sup = np.load(work / "inner_points.npy")[::5].astype(float)  # things inside the bag
    if len(sup):
        sup = sup[cKDTree(body_V).query(sup, workers=-1)[0] > 0.028]
    if len(sup) > 12:
        sup = sup[cKDTree(sup).query(sup, k=12, workers=-1)[0][:, -1] < 0.04]
    OC = cKDTree(sup) if len(sup) else None

    im = load(path).copy()
    H = im.shape[0]
    f = np.where(inner.M == k)[0]
    uv, P3 = inner.T[inner.FT[f]], inner.V[inner.F[f]]
    blank = (im.sum(-1) < 12) | (im.min(-1) > 252)
    coarse = bary(6)
    seen = np.mean([~blank[pixels(np.einsum("j,ijk->ik", b, uv), H)] for b in coarse], 0)
    good, fc = seen > 0.9, P3.mean(1)
    lip = bag.mouth_low
    ref = good & (fc[:, 2] > lip - 0.8)
    tone = np.ones(3)
    if ref.sum() > 100:
        tone = np.median(im[pixels(uv.mean(1), H)][ref], 0) / np.maximum(np.median(CC[TT.query(fc[ref], k=4, workers=-1)[1]].mean(1), 0), 1)
    bad = ((~good)[cKDTree(fc).query(fc, k=40, workers=-1)[1]].mean(1) > 0.35) | (fc[:, 2] < lip - 1.2)
    if OC is not None:
        bad |= OC.query(fc, workers=-1)[0] < 0.10
    av = smoothstep((cKDTree(fc[bad]).query(inner.V, workers=-1)[0] - 0.03) / 0.2) if bad.any() else np.ones(len(inner.V))
    fa = av[inner.F[f]]
    ms = np.where(fa.min(1) < 0.999)[0]
    src, own = im.astype(np.float32), np.zeros((H, H), bool)
    for b in bary(18):
        y, x = pixels(np.einsum("j,ijk->ik", b, uv[ms]), H)
        a = np.where(blank[y, x], 0, fa[ms] @ np.array(b))[:, None]
        col = CC[TT.query(np.einsum("j,ijk->ik", b, P3[ms]), k=8, workers=-1)[1]].mean(1) * tone
        im[y, x] = np.clip(a * src[y, x] + (1 - a) * col, 0, 255)
        own[y, x] = True
    ix = distance_transform_edt(~(own | ~blank), return_indices=True)[1]
    return im[ix[0], ix[1]], float((av > 0.5).mean())


def _write_obj(path, mtl_name, X, UV, groups):
    def dump(fh, fmt, A):
        for i in range(0, len(A), 200000):
            b = A[i:i + 200000]
            fh.write((fmt * len(b)) % tuple(b.ravel().tolist()))

    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(f"# cloth bag: body from pose 1, base from pose 2; mm, Z up\nmtllib {mtl_name}\n")
        dump(fh, "v %.4f %.4f %.4f\n", X)
        dump(fh, "vt %.6f %.6f\n", UV)
        for mat, F, T in groups:
            if len(F):
                fh.write(f"usemtl {mat}\n")
                dump(fh, "f %d/%d %d/%d %d/%d\n", np.stack([F + 1, T + 1], -1).reshape(len(F), 6))
    os.replace(tmp, path)
