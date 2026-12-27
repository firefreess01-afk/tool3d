"""Camera poses straight from the dots stuck on a turntable (6700-kl859).

When the object itself is dark or plain, feature matching may place one flip well and break the
other. The dots do not move between flips, so one good flip gives their 3D layout, and every photo of
every flip can then be placed on its own by fitting that layout to the dots it shows - like a
calibration board. No photo depends on another, so nothing can drift or split.

Steps: dot centres per photo -> 3D dots from the good flip (`dot_layout`) -> pose of each photo by
trying the known view heights at every turntable angle (`resect`) -> one bundle adjustment of all
cameras, dots and lenses (`bundle`).
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from core.align_masks import _WORK_W, detect_dots
from core.raycast_camera import pixels_to_normalized

LENS = ("f", "cx", "cy", "k1", "k2", "k3", "p1", "p2")


def dot_centres(photo: Path, mask: Path, dark: bool) -> tuple[np.ndarray, tuple[int, int]]:
    """Dot centres (full-resolution px, pixel centres at .5) and image size."""
    im = Image.open(photo)
    W, H = im.size
    full = np.asarray(im.convert("RGB"))
    size = (_WORK_W, max(1, round(_WORK_W * H / W)))
    obj = np.asarray(Image.open(mask).convert("L").resize(size)) > 127
    small = np.asarray(im.convert("RGB").resize(size))
    dots, _ = detect_dots(small, obj, dark=dark)
    lab, _ = ndimage.label(dots)
    k = W / size[0]
    g = (full.max(2) if dark else full.min(2)).astype(np.float32)
    out = []
    for s in ndimage.find_objects(lab):
        y0, y1 = int(s[0].start * k), min(H, int(s[0].stop * k))
        x0, x1 = int(s[1].start * k), min(W, int(s[1].stop * k))
        w = g[y0:y1, x0:x1]
        edge = np.concatenate([w[0], w[-1], w[:, 0], w[:, -1]])
        v = (np.median(edge) - w) if dark else (w - np.median(edge))
        solid = ndimage.binary_fill_holes(v > 0.4 * np.percentile(v, 98))
        l2, n2 = ndimage.label(solid)
        if n2 == 0:
            continue
        big = l2 == 1 + int(np.argmax(ndimage.sum(solid, l2, range(1, n2 + 1))))
        cy, cx = ndimage.center_of_mass(big)
        out.append((x0 + cx + 0.5, y0 + cy + 0.5))
    return np.asarray(out, dtype=np.float64).reshape(-1, 2), (W, H)


def project(X: np.ndarray, rv: np.ndarray, t: np.ndarray, lens: np.ndarray, wh: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """World points -> px with x_cam = R X + t (Metashape axes: x right, y down, z forward)."""
    P = X @ Rotation.from_rotvec(rv).as_matrix().T + t
    z = np.where(P[:, 2] > 1e-6, P[:, 2], 1e-6)
    x, y = P[:, 0] / z, P[:, 1] / z
    f, cx, cy, k1, k2, k3, p1, p2 = lens
    r2 = np.minimum(x * x + y * y, 1.0)
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * rad + p1 * (r2 + 2 * x * x) + 2 * p2 * x * y
    yd = y * rad + p2 * (r2 + 2 * y * y) + 2 * p1 * x * y
    return np.column_stack([wh[0] / 2 + cx + f * xd, wh[1] / 2 + cy + f * yd]), P[:, 2] > 1e-6


def dot_layout(tie_pts: np.ndarray, cams: dict[str, tuple], dots: dict[str, np.ndarray], min_share: float = 0.4,
               tol: float = 0.009) -> np.ndarray:
    """3D dots: tie points that fall on a dot centre in most photos of the good flip, clustered."""
    hit, seen = np.zeros(len(tie_pts)), np.zeros(len(tie_pts))
    for lbl, (rv, t, lens, wh) in cams.items():
        d = dots.get(lbl)
        if d is None or len(d) < 4:
            continue
        uv, front = project(tie_pts, rv, t, lens, wh)
        ok = front & (uv > 0).all(1) & (uv < np.asarray(wh)).all(1)
        seen += ok
        hit += ok & (cKDTree(d).query(np.where(np.isfinite(uv), uv, -1e6))[0] < tol * wh[0])
    pts = tie_pts[(seen >= 10) & (hit >= min_share * np.maximum(seen, 1))]
    if len(pts) < 4:
        return np.zeros((0, 3))
    span = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    left, out = pts, []
    while len(left) >= 3:
        n = [len(i) for i in cKDTree(left).query_ball_point(left, 0.015 * span)]
        near = np.linalg.norm(left - left[int(np.argmax(n))], axis=1) < 0.03 * span
        if near.sum() >= 3:
            out.append(np.median(left[near], axis=0))
        left = left[~near]
        if max(n) < 3:
            break
    return np.asarray(out)


def _refine(X, uv, rv, t, lens, wh, radii):
    """Alternate nearest-dot matching and pose fitting with shrinking radius."""
    pairs = None
    for rad in radii:
        p, front = project(X, rv, t, lens, wh)
        d, i = cKDTree(uv).query(np.where(front[:, None], p, -1e6), distance_upper_bound=rad)
        ok = np.isfinite(d)
        d2, j = cKDTree(p).query(uv)  # mutual nearest
        ok &= np.array([o and j[k] == n for n, (o, k) in enumerate(zip(ok, np.minimum(i, len(uv) - 1)))])
        if ok.sum() < 5:
            return None
        A, B = X[ok], uv[i[ok]]
        s = least_squares(lambda q: (project(A, q[:3], q[3:], lens, wh)[0] - B).ravel(), np.r_[rv, t],
                          loss="soft_l1", f_scale=max(2.0, rad / 10), max_nfev=12, x_scale="jac")
        rv, t = s.x[:3], s.x[3:]
        pairs = (np.flatnonzero(ok), i[ok])
    e = np.linalg.norm(project(X[pairs[0]], rv, t, lens, wh)[0] - uv[pairs[1]], axis=1)
    good = e < radii[-1]
    return rv, t, (pairs[0][good], pairs[1][good]), float(np.median(e)) if len(e) else np.inf


def orbit_seeds(view: tuple, normal: np.ndarray, centre: np.ndarray, heights_deg: list[float]) -> list[tuple]:
    """The same view swung around the table centre to other heights above the table."""
    R, t = Rotation.from_rotvec(view[0]).as_matrix(), np.asarray(view[1])
    d = -R.T @ t - centre
    now = np.degrees(np.arcsin(np.clip(d @ normal / np.linalg.norm(d), -1, 1)))
    axis = np.cross(d, normal)
    axis /= max(np.linalg.norm(axis), 1e-12)
    out = []
    for h in heights_deg:
        Q = Rotation.from_rotvec(np.radians(h - now) * axis).as_matrix()
        out.append((Rotation.from_matrix(R @ Q.T).as_rotvec(), t + R @ (centre - Q.T @ centre)))
    return out


def resect(X: np.ndarray, uv: np.ndarray, seeds: list[tuple], normal: np.ndarray, centre: np.ndarray, lens: np.ndarray,
           wh: tuple[int, int], step_deg: float = 3.0, min_inliers: int = 8) -> dict[str, Any] | None:
    """Pose of one photo: every seed view turned about the table axis, scored by dots that line up."""
    if len(uv) < min_inliers:
        return None
    tree, tries = cKDTree(uv), []
    cap = 0.03 * wh[0]
    for rv, t in seeds:
        R = Rotation.from_rotvec(rv).as_matrix()
        for a in np.arange(0.0, 360.0, step_deg):
            Q = Rotation.from_rotvec(np.radians(a) * normal).as_matrix()
            R2, t2 = R @ Q, t + R @ (centre - Q @ centre)
            rv2 = Rotation.from_matrix(R2).as_rotvec()
            p, front = project(X, rv2, t2, lens, wh)
            if not front.all():
                continue
            d, i = tree.query(p)
            tries.append((float(np.minimum(d, cap).mean()), float(np.median(d)), rv2, t2))
            sh = np.zeros(2)
            for _ in range(3):  # hand-held photos: take out the plain image shift first
                sh = sh + np.median((uv[i] - p - sh)[d <= max(np.median(d), 1.0)], axis=0)
                d, i = tree.query(p + sh)
            z = float((R2 @ centre + t2)[2])
            t3 = t2 + np.array([sh[0], sh[1], 0.0]) * z / lens[0]
            tries.append((float(np.minimum(d, cap).mean()), float(np.median(d)), rv2, t3))
    tries.sort(key=lambda q: q[0])
    best = None
    last = 0.0025 * wh[0]
    for _c, med, rv, t in tries[:24]:
        # near-grazing views squash the dots into a line: a radius wider than the miss grabs wrong ones
        r0 = float(np.clip(4.0 * med, 2 * last, 0.03 * wh[0]))
        r = _refine(X, uv, rv, t, lens, wh, [r0, max(r0 / 2, last), last, last / 2])
        if r is None:
            continue
        key = (len(r[2][0]), -r[3])
        if best is None or key > best[0]:
            best = (key, r)
        if key[0] >= 0.85 * min(len(uv), len(X)) and r[3] < 0.0005 * wh[0]:
            break
    if best is None or best[0][0] < min_inliers:
        return None
    rv, t, pairs, err = best[1]
    return {"rv": rv, "t": t, "pairs": pairs, "err_px": err, "inliers": int(len(pairs[0]))}


def bundle(X: np.ndarray, uv: dict[str, np.ndarray], sol: dict[str, dict], group: dict[str, int], lens: dict[int, np.ndarray],
           wh: dict[str, tuple[int, int]], rounds: int = 4, logger: logging.Logger | None = None) -> dict[str, Any]:
    """Joint refinement of cameras, dots and one lens per group (k3 and tangential terms kept)."""
    names, groups = sorted(sol), sorted(lens)
    base = {g: np.array(lens[g], dtype=float) for g in groups}
    free = [0, 1, 2, 3, 4]
    unit = np.array([1000.0, 100.0, 100.0, 0.1, 0.1])
    span = float(np.ptp(X, axis=0).max())
    cams = {n: np.r_[sol[n]["rv"], sol[n]["t"]] for n in names}
    err = np.inf
    for rd in range(rounds):
        obs = []
        for n in names:
            p, front = project(X, cams[n][:3], cams[n][3:], base[group[n]], wh[n])
            d, i = cKDTree(uv[n]).query(p)
            lim = [0.005, 0.003, 0.0015, 0.0008][min(rd, 3)] * wh[n][0]
            obs += [(n, k, i[k]) for k in np.flatnonzero(front & (d < lim))]
        ci = {n: k for k, n in enumerate(names)}
        C = np.array([ci[o[0]] for o in obs])
        D = np.array([o[1] for o in obs])
        Z = np.array([uv[o[0]][o[2]] for o in obs])
        G = np.array([groups.index(group[n]) for n in names])
        WH = np.array([wh[n] for n in names], dtype=float)
        nc, ng, nx = len(names), len(groups), len(X)
        L0 = np.array([base[g] for g in groups])

        def unpack(q):
            c = q[: 6 * nc].reshape(nc, 6)
            L = L0.copy()
            L[:, free] += q[6 * nc : 6 * nc + 5 * ng].reshape(ng, 5) * unit
            return c, L, q[6 * nc + 5 * ng :].reshape(nx, 3)

        def res(q):
            c, L, Y = unpack(q)
            P = np.einsum("nij,nj->ni", Rotation.from_rotvec(c[:, :3]).as_matrix()[C], Y[D]) + c[C, 3:]
            x, y = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
            f, cx, cy, k1, k2, k3, p1, p2 = L[G[C]].T
            r2 = x * x + y * y
            rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
            u = WH[C, 0] / 2 + cx + f * (x * rad + p1 * (r2 + 2 * x * x) + 2 * p2 * x * y)
            v = WH[C, 1] / 2 + cy + f * (y * rad + p2 * (r2 + 2 * y * y) + 2 * p1 * x * y)
            weak = (L[:, free] - L0[:, free]) / unit * 0.5  # keeps an unseen lens term where it was
            return np.r_[np.column_stack([u, v]).ravel() - Z.ravel(), weak.ravel()]

        S = lil_matrix((2 * len(obs) + 5 * ng, 6 * nc + 5 * ng + 3 * nx), dtype=int)
        for k in range(len(obs)):
            for r in (2 * k, 2 * k + 1):
                S[r, 6 * C[k] : 6 * C[k] + 6] = 1
                S[r, 6 * nc + 5 * G[C[k]] : 6 * nc + 5 * G[C[k]] + 5] = 1
                S[r, 6 * nc + 5 * ng + 3 * D[k] : 6 * nc + 5 * ng + 3 * D[k] + 3] = 1
        for k in range(5 * ng):
            S[2 * len(obs) + k, 6 * nc + k] = 1
        q0 = np.r_[np.concatenate([cams[n] for n in names]), np.zeros(5 * ng), X.ravel()]
        s = least_squares(res, q0, jac_sparsity=S, loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=25, method="trf")
        c, L, X = unpack(s.x)
        base = {g: L[k] for k, g in enumerate(groups)}
        cams = {n: c[ci[n]] for n in names}
        e = np.linalg.norm(res(s.x)[: 2 * len(obs)].reshape(-1, 2), axis=1)
        err = float(np.median(e))
        per = {n: (float(np.median(e[C == k])) if (C == k).any() else np.inf, int((C == k).sum())) for n, k in ci.items()}
        if logger:
            logger.info("Dot bundle %d: %d photos, %d dots, %d sightings, median error %.2f px (dot span %.3f)",
                        rd + 1, nc, nx, len(obs), err, span)
    return {"X": X, "cams": cams, "lens": base, "err_px": err, "per_photo": per}


def load_centres(photos: dict[str, Path], masks: dict[str, Path], dark: bool) -> tuple[dict[str, np.ndarray], dict[str, tuple]]:
    with ThreadPoolExecutor(6) as ex:
        r = dict(zip(photos, ex.map(lambda n: dot_centres(photos[n], masks[n], dark), photos)))
    return {n: v[0] for n, v in r.items()}, {n: v[1] for n, v in r.items()}


def _world_centre(q: np.ndarray) -> np.ndarray:
    return -Rotation.from_rotvec(q[:3]).as_matrix().T @ q[3:]


def _table(X: np.ndarray, cams: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Table centre and the normal pointing to the cameras' side."""
    c = X.mean(0)
    n = np.linalg.svd(X - c)[2][2]
    return c, n * (np.sign(n @ (np.mean([_world_centre(q) for q in cams.values()], axis=0) - c)) or 1.0)


def grow_layout(X: np.ndarray, uv: dict[str, np.ndarray], cams: dict[str, np.ndarray], group: dict[str, int],
                lens: dict[int, np.ndarray], wh: dict[str, tuple[int, int]], min_share: float = 0.4) -> np.ndarray:
    """Add dots nobody has in 3D yet. All dots lie on the table, so a detection that matches no known dot
    is dropped onto that plane; where many photos agree there is a dot. Metashape may hand over 12 of 20
    dots one day and all of them the next."""
    centre, normal = _table(X, cams)
    a = np.linalg.svd(X - centre)[2][0]
    e1 = a - (a @ normal) * normal
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    span = float(np.ptp((X - centre) @ np.stack([e1, e2]).T, axis=0).max())
    hits = []
    for k, (n, q) in enumerate(cams.items()):
        L = lens[group[n]]
        p, front = project(X, q[:3], q[3:], L, wh[n])
        d = cKDTree(np.where(front[:, None], p, -1e6)).query(uv[n])[0] if len(uv[n]) else np.empty(0)
        free = uv[n][d > 0.004 * wh[n][0]] if len(d) else np.empty((0, 2))
        if not len(free):
            continue
        x, y = pixels_to_normalized(free[:, 0], free[:, 1], {**dict(zip(LENS, L)), "width": wh[n][0], "height": wh[n][1]})
        ray = np.stack([x, y, np.ones_like(x)], 1) @ Rotation.from_rotvec(q[:3]).as_matrix()
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        c = _world_centre(q)
        slope = -(ray @ normal)
        ok = slope > 0.17  # flatter views smear along the table
        P = c + ray[ok] * (((c - centre) @ normal) / slope[ok])[:, None] - centre
        hits += [(P @ e1, P @ e2, np.full(ok.sum(), k))]
    if not hits:
        return X
    H = np.concatenate([np.stack(h, 1) for h in hits])
    H = H[np.hypot(H[:, 0], H[:, 1]) < 2.0 * span]
    if len(H) < 5:
        return X
    rad = 0.006 * span
    near = cKDTree(H[:, :2]).query_ball_point(H[:, :2], rad)
    left, new = np.ones(len(H), bool), []
    for i in np.argsort([-len(v) for v in near]):
        v = [j for j in near[i] if left[j]]
        if not left[i] or len(np.unique(H[v, 2])) < 5:
            continue
        left[near[i]] = False
        m = np.median(H[v, :2], axis=0)
        P = centre + m[0] * e1 + m[1] * e2
        seen = hit = 0
        for n, q in cams.items():
            p, front = project(P[None], q[:3], q[3:], lens[group[n]], wh[n])
            if front[0] and (p[0] > 0.01 * wh[n][0]).all() and (p[0] < np.array(wh[n]) - 0.01 * wh[n][0]).all() and len(uv[n]):
                seen += 1
                hit += np.hypot(*(uv[n] - p[0]).T).min() < 0.004 * wh[n][0]
        if hit >= 5 and hit >= min_share * seen:
            new.append(P)
    return np.vstack([X, *new]) if new else X


def _job(a):
    name, X, uv, seeds, normal, centre, lens, wh, step = a
    return name, resect(X, uv, seeds, normal, centre, lens, wh, step_deg=step, min_inliers=5)


def solve_cameras(
    uv: dict[str, np.ndarray], wh: dict[str, tuple[int, int]], group: dict[str, int], start: dict[str, tuple],
    tie_pts: np.ndarray, workers: int = 6, max_rounds: int = 10, logger: logging.Logger | None = None,
) -> dict[str, Any] | None:
    """All photos in the frame of the table. `start`: trusted cameras of one flip {name: (rv, t, lens, wh)}.

    A photo is accepted when most dots it shows fit within a few px; the others stay out (None = the
    dots are unusable altogether). Returns the last `bundle` result.
    """
    X = dot_layout(tie_pts, start, uv)
    if len(X) < 6:
        if logger:
            logger.warning("Dot layout: only %d dots found in 3D", len(X))
        return None
    lens: dict[int, np.ndarray] = {}
    for n, v in start.items():
        lens.setdefault(group[n], v[2])
    some = next(iter(lens.values()))
    for g in set(group.values()):
        lens.setdefault(g, some)
    b = bundle(X, uv, {n: {"rv": v[0], "t": v[1]} for n, v in start.items()}, {n: group[n] for n in start},
               {g: lens[g] for g in {group[n] for n in start}}, wh, logger=logger)
    lens.update(b["lens"])
    good = {n: q for n, q in b["cams"].items() if b["per_photo"][n][1] >= 8 and b["per_photo"][n][0] < 0.0004 * wh[n][0]}
    if len(good) < 6:
        return None
    # lenses only a few start photos constrain are unreliable: borrow the best-seen one
    seen = {g: sum(group[n] == g for n in good) for g in lens}
    main = max(seen, key=seen.get)
    lens = {g: (v if seen[g] >= 20 else lens[main].copy()) for g, v in lens.items()}
    cams, X = dict(good), b["X"]

    def grow(X):
        Y = grow_layout(X, uv, cams, group, lens, wh)
        if logger and len(Y) > len(X):
            logger.info("Dot layout: %d dots found on the table plane, now %d", len(Y) - len(X), len(Y))
        return Y

    X = grow(X)

    def height(q):
        d = _world_centre(q) - centre
        return float(np.degrees(np.arcsin(np.clip(d @ normal / np.linalg.norm(d), -1, 1))))

    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(workers) as ex:
        for rd in range(max_rounds):
            centre, normal = _table(X, cams)
            todo = [n for n in sorted(uv) if n not in cams]
            if not todo:
                break
            hs = {n: height(q) for n, q in cams.items()}
            # different views = far apart in (height, distance): one ring gives one seed
            span = float(np.ptp(X, axis=0).max())
            names = sorted(cams)
            F = np.array([[hs[n] / 5.0, np.linalg.norm(_world_centre(cams[n]) - centre) / (0.1 * span)] for n in names])
            reps = [int(np.argmin(F[:, 0]))]
            while len(reps) < min(8, len(names)):
                reps.append(int(np.argmax(np.min(np.linalg.norm(F[:, None] - F[None, reps], axis=2), axis=1))))
            seeds = [(cams[names[k]][:3], cams[names[k]][3:]) for k in dict.fromkeys(reps)]
            # neighbours in shooting order share the camera position, the table turned a little
            order = np.array(sorted(uv))
            at = {n: k for k, n in enumerate(order)}
            solved = np.array([at[n] for n in names])
            near = {n: [order[k] for k in solved[np.argsort(np.abs(solved - at[n]), kind="stable")[:3]]] for n in todo}
            if rd in (0, 2, 4):  # rings nobody has solved yet: same view at other heights and distances
                low = min(hs, key=hs.get)
                for rv, t in orbit_seeds((cams[low][:3], cams[low][3:]), normal, centre, [2, 3.5, 5, 8, 14, 40, 60]):
                    R = Rotation.from_rotvec(rv).as_matrix()
                    c = -R.T @ t - centre
                    seeds += [(rv, -R @ (centre + z * c)) for z in (0.8, 0.9, 1.0, 1.12)]

            def usable(n, v):
                return bool(v) and v["err_px"] < 0.0006 * wh[n][0] and v["inliers"] >= max(5, 0.65 * len(uv[n]))

            jobs = [(n, X, uv[n], [(cams[m][:3], cams[m][3:]) for m in near[n]], normal, centre, lens[group[n]], wh[n], 1.0) for n in todo]
            new = {n: v for n, v in ex.map(_job, jobs, chunksize=2) if usable(n, v)}
            rest = [n for n in todo if n not in new]
            jobs = [(n, X, uv[n], seeds, normal, centre, lens[group[n]], wh[n], 2.0) for n in rest]
            new |= {n: v for n, v in ex.map(_job, jobs, chunksize=2) if usable(n, v)}
            if logger:
                logger.info("Dot resection round %d: +%d photos, %d left", rd + 1, len(new), len(todo) - len(new))
            if not new:
                if rd >= 4:
                    break
                continue
            sol = {n: {"rv": q[:3], "t": q[3:]} for n, q in cams.items()} | new
            b = bundle(X, uv, sol, {n: group[n] for n in sol}, {g: lens[g] for g in {group[n] for n in sol}}, wh, rounds=2)
            X = b["X"]
            lens.update(b["lens"])
            cams = {n: q for n, q in b["cams"].items() if b["per_photo"][n][1] >= 5}
            X = grow(X)
    b = bundle(X, uv, {n: {"rv": q[:3], "t": q[3:]} for n, q in cams.items()}, {n: group[n] for n in cams},
               {g: lens[g] for g in {group[n] for n in cams}}, wh, rounds=2, logger=logger)
    b["cams"] = {n: q for n, q in b["cams"].items() if b["per_photo"][n][1] >= 5 and b["per_photo"][n][0] < 0.0006 * wh[n][0]}
    return b


def camera_to_world(q: np.ndarray) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = Rotation.from_rotvec(q[:3]).as_matrix().T
    M[:3, 3] = _world_centre(q)
    return M
