"""Where the object really was in every photo, from its outline (6700-kl859).

With cameras known relative to the table (`core/dot_resection.py`), an object that stands badly can
still creep on the table between rings (the knife, resting on its hook: 3 to 9 mm). One flip that
stayed still gives a model of the outline; every photo of the other flips is then fitted to it on
its own, with neighbours in shooting order tied loosely together, since the object rests most of the
time. The result is one camera set around one still object.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from core.raycast_camera import MeshRaycaster, extract_contour_points, mask_signed_distance, sample_grid_bilinear
from core.silhouette_qa import project_points_metashape


@dataclass
class Outline:
    """One photo: camera (rigid camera -> world), lens and signed distance to the mask edge (px, + inside)."""

    label: str
    M: np.ndarray
    sensor: dict[str, Any]
    sd: np.ndarray
    x0: int
    y0: int
    k: float
    slack: float = 0.0  # px this photo may be off: it carves the hull only beyond that

    def distance(self, pts: np.ndarray, M: np.ndarray | None = None) -> np.ndarray:
        M = self.M if M is None else M
        u, v, front = project_points_metashape(pts, M[:3, :3], M[:3, 3], self.sensor)
        out = np.full(len(pts), -1e3)
        x, y = u * self.k - self.x0, v * self.k - self.y0
        h, w = self.sd.shape
        gap = np.hypot(np.maximum(np.maximum(-x, x - w), 0), np.maximum(np.maximum(-y, y - h), 0))
        out[front] = (sample_grid_bilinear(self.sd, x, y) - gap) / self.k
        return out


def load_outline(label: str, M: np.ndarray, sensor: dict[str, Any], mask: Path, k: float = 0.5, margin: int = 60) -> Outline:
    size = (round(sensor["width"] * k), round(sensor["height"] * k))
    m = np.asarray(Image.open(mask).convert("L").resize(size, Image.Resampling.BILINEAR)) > 127
    ys, xs = np.nonzero(m)
    x0, y0 = max(0, xs.min() - margin), max(0, ys.min() - margin)
    crop = m[y0 : ys.max() + margin, x0 : xs.max() + margin]
    return Outline(label, np.asarray(M, float), sensor, mask_signed_distance(crop).astype(np.float32), int(x0), int(y0), k)


def _surface_nets(f: np.ndarray, origin: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Naive surface nets of f = 0 (f > 0 inside); faces look outwards."""
    s = f > 0
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    n = np.array(f.shape) - 1

    def at(a, c):
        return a[c[0] : c[0] + n[0], c[1] : c[1] + n[1], c[2] : c[2] + n[2]]

    cnt = sum(at(s, c).astype(np.int8) for c in corners)
    cell = np.argwhere((cnt > 0) & (cnt < 8))
    idx = np.full(tuple(n), -1, dtype=np.int64)
    idx[tuple(cell.T)] = np.arange(len(cell))
    pos, num = np.zeros((len(cell), 3)), np.zeros(len(cell))
    for a in range(8):
        for ax in range(3):
            c0 = corners[a]
            if c0[ax]:
                continue
            c1 = tuple(1 if q == ax else c0[q] for q in range(3))
            fa, fb = f[tuple((cell + c0).T)], f[tuple((cell + c1).T)]
            cross = (fa > 0) != (fb > 0)
            t = np.where(cross, fa / np.where(cross, fa - fb, 1.0), 0.0)
            p = np.array(c0, float) + np.eye(3)[ax] * t[:, None]
            pos += np.where(cross[:, None], p, 0.0)
            num += cross
    verts = origin + step * (cell + pos / np.maximum(num, 1)[:, None])
    faces = []
    for ax in range(3):
        u, v = (ax + 1) % 3, (ax + 2) % 3
        a = np.argwhere(np.diff(s.astype(np.int8), axis=ax) != 0)
        a = a[(a[:, u] > 0) & (a[:, v] > 0) & (a[:, u] < n[u]) & (a[:, v] < n[v])]
        eu, ev = np.eye(3, dtype=int)[u], np.eye(3, dtype=int)[v]
        q = np.stack([idx[tuple((a - d).T)] for d in (eu + ev, ev, 0 * eu, eu)], 1)
        inside = s[tuple(a.T)]
        q = np.where(inside[:, None], q, q[:, ::-1])
        q = q[(q >= 0).all(1)]
        faces += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    return verts, np.concatenate(faces)


def hull_mesh(views: list[Outline], box: np.ndarray, axes: np.ndarray, step: float, tolerate: int = 1,
              workers: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Visual hull as a mesh. `box`: (2, 3) limits along the rows of `axes`; `tolerate`: masks allowed to
    bite into the object at any point (one bad mask must not cut it). Without `slack` every small misfit
    carves a little and fitting photos to the smaller hull again makes it shrink round after round."""
    lo, hi = box[0] - 3 * step, box[1] + 3 * step
    shape = np.ceil((hi - lo) / step).astype(int) + 1

    def field(pts: np.ndarray) -> np.ndarray:
        def one(v: Outline) -> np.ndarray:
            z = (pts - v.M[:3, 3]) @ v.M[:3, 2]
            return ((v.distance(pts) + v.slack) * z / float(v.sensor["f"])).astype(np.float32)

        low = np.full((tolerate + 1, len(pts)), np.inf, np.float32)
        with ThreadPoolExecutor(workers) as ex:
            for i in range(0, len(views), workers):
                low = np.sort(np.vstack([low, *ex.map(one, views[i : i + workers])]), axis=0)[: tolerate + 1]
        return low[tolerate]

    # Coarse to fine: the field changes by at most the distance moved, so far nodes keep their sign
    f = None
    for r in (4, 2, 1):
        cs = -(-shape // r) + 1 if r > 1 else shape
        if f is None:
            f = np.empty(tuple(cs), np.float32)
            cells = np.argwhere(np.ones(f.shape, bool))
        else:
            up = np.ix_(*[np.minimum(np.arange(c) // 2, n - 1) for c, n in zip(cs, f.shape)])
            near = ndimage.binary_dilation(np.abs(f) < 4.0 * r * step, iterations=1)
            f, cells = f[up], np.argwhere(near[up])
        for i in range(0, len(cells), 1_500_000):
            c = cells[i : i + 1_500_000]
            f[tuple(c.T)] = field((lo + c * (r * step)) @ axes)
    lab, k = ndimage.label(f > 0)
    if k > 1:
        big = 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
        f[(lab > 0) & (lab != big)] = -step
    v, t = _surface_nets(f, lo, step)
    return v @ axes, t


def main_axes(pts: np.ndarray) -> np.ndarray:
    A = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))[1][:, ::-1].T
    A[2] = np.cross(A[0], A[1])
    return A


def match_flip(model: np.ndarray, other: np.ndarray, spin_deg: float = 10.0, n: int = 4000) -> list[tuple[float, np.ndarray]]:
    """Rigid fits other -> model, best first: principal axes, both ends, every spin about the long axis."""
    rng = np.random.default_rng(0)
    A = model[rng.choice(len(model), min(n, len(model)), replace=False)]
    B = other[rng.choice(len(other), min(n, len(other)), replace=False)]
    ax, bx, ta = main_axes(model), main_axes(other), cKDTree(A)
    mid = lambda p, a: ((p @ a.T).max(0) + (p @ a.T).min(0)) / 2 @ a  # noqa: E731
    ca, cb = mid(model, ax), mid(other, bx)
    fits = []
    for end in (1.0, -1.0):
        base = ax.T @ np.diag([end, 1.0, end]) @ bx
        for s in np.arange(0.0, 360.0, spin_deg):
            R = Rotation.from_rotvec(np.radians(s) * ax[0]).as_matrix() @ base
            t = ca - R @ cb
            for _ in range(25):
                p = B @ R.T + t
                d, i = ta.query(p, workers=4)
                w = d <= np.quantile(d, 0.9)
                P, Q = p[w], A[i[w]]
                U, _, Vt = np.linalg.svd((Q - Q.mean(0)).T @ (P - P.mean(0)))
                dR = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
                R, t = dR @ R, dR @ (t - P.mean(0)) + Q.mean(0)
            p = B @ R.T + t
            e = float(np.mean(ta.query(p)[0]) + np.mean(cKDTree(p).query(A)[0]))
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, t
            fits.append((e, T))
    fits.sort(key=lambda q: q[0])
    out: list[tuple[float, np.ndarray]] = []
    for e, T in fits:
        if all(np.degrees(Rotation.from_matrix(T[:3, :3] @ q[:3, :3].T).magnitude()) > 5 for _, q in out):
            out.append((e, T))
    return out


def fit_photos(
    rc: MeshRaycaster, views: list[Outline], start: list[np.ndarray], centre: np.ndarray, radius: float,
    rest_mm: float = 0.15, stay_mm: float = 6.0, points: int = 400, iters: int = 12, huber_px: float = 3.0, workers: int = 6,
    logger: logging.Logger | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Per photo the rigid move world -> model frame. `views` in shooting order; `rest_mm`: size of the
    creep between two photos regarded as normal (a real shift is let through by the robust weight).
    `stay_mm`: weak pull to the typical place, distance to the camera is the least certain direction.
    Returns (moves, median outline error per photo in px)."""
    T = [np.array(t, dtype=float) for t in start]
    err = np.full(len(views), np.inf)

    def contour(i: int):
        v = views[i]
        M = T[i] @ v.M
        p, _ = extract_contour_points(rc, M[:3, :3], M[:3, 3], v.sensor, scale=0.25, max_points=points)
        if len(p) < 20:
            return i, None
        r = v.distance(p, M)
        # numeric Jacobian of the distance for a small move of the model points
        J = np.zeros((len(p), 6))
        h = 0.05
        for a in range(6):
            q = p.copy()
            if a < 3:
                w = np.zeros(3)
                w[a] = h / radius
                q = (p - centre) @ Rotation.from_rotvec(w).as_matrix().T + centre
            else:
                q[:, a - 3] += h
            J[:, a] = (v.distance(q, M) - r) / h
        return i, (r, J)

    n = len(views)
    moving = np.ones(n, dtype=bool)
    cache: list[Any] = [None] * n
    for it in range(iters):
        H, g = np.zeros((6 * n, 6 * n)), np.zeros(6 * n)
        with ThreadPoolExecutor(workers) as ex:
            for i, c in ex.map(contour, np.nonzero(moving)[0]):
                cache[i] = c
        for i, c in enumerate(cache):
            if c is None:
                continue
            r, J = c
            err[i] = float(np.median(np.abs(r)))
            scale = max(huber_px, 1.5 * err[i])
            w = (scale / np.maximum(np.abs(r), scale)) * 60.0 / len(r) / 4.0
            if not moving[i]:
                w = w * 1e3  # settled: holds its place, still ties its neighbours
                r = r * 0.0
            s = slice(6 * i, 6 * i + 6)
            H[s, s] += J.T @ (J * w[:, None])
            g[s] += J.T @ (r * w)
        at = np.array([t[:3, :3] @ centre + t[:3, 3] for t in T])
        mid = np.median(at, axis=0)
        for i in range(n):  # model points move by x -> the photo's own move by -x
            s = slice(6 * i + 3, 6 * i + 6)
            H[s, s] += np.eye(3) / stay_mm**2
            g[s] -= (at[i] - mid) / stay_mm**2
        for i in range(n - 1):
            D = T[i + 1] @ np.linalg.inv(T[i])
            rv = Rotation.from_matrix(D[:3, :3]).as_rotvec()
            d = np.r_[rv * radius, D[:3, :3] @ centre + D[:3, 3] - centre]
            w = 1.0 / rest_mm**2 / (1.0 + (np.linalg.norm(d) / (4 * rest_mm)) ** 2)
            a, b = slice(6 * i, 6 * i + 6), slice(6 * i + 6, 6 * i + 12)
            E = np.eye(6) * w
            # the unknown is the move of the MODEL points, i.e. the inverse of the photo's move
            H[a, a] += E
            H[b, b] += E
            H[a, b] -= E
            H[b, a] -= E
            g[a] += w * d
            g[b] -= w * d
        x = -np.linalg.solve(H + 1e-3 * np.eye(6 * n), g).reshape(n, 6)
        x *= np.minimum(1.0, 8.0 / np.maximum(np.linalg.norm(x, axis=1), 1e-9))[:, None]
        for i in range(n):
            F = np.eye(4)
            F[:3, :3] = Rotation.from_rotvec(x[i, :3] / radius).as_matrix()
            F[:3, 3] = centre - F[:3, :3] @ centre + x[i, 3:]
            T[i] = np.linalg.inv(F) @ T[i]
        step = np.abs(x).max(axis=1)
        moving &= step > 0.05
        limit = max(5.0, 4.0 * float(np.median(err)))
        lost = np.nonzero(err > limit)[0]
        if it in (3, 7) and 0 < len(lost) < n:  # ran away: start again from the nearest good photo
            good = np.nonzero(err <= limit)[0]
            for i in lost:
                T[i] = T[good[np.argmin(np.abs(good - i))]].copy()
                moving[i] = True
        if logger:
            logger.info("Outline fit %d: median error %.2f px, %d photos still moving, %d lost", it + 1, float(np.median(err)), int(moving.sum()), len(lost))
        if not moving.any():
            break
    return T, err


def overlap(rc: MeshRaycaster, v: Outline, T: np.ndarray, scale: float = 0.2) -> float:
    """Overlap of the model's silhouette with the mask (intersection over union)."""
    M = T @ v.M
    hit = rc.render_camera(M[:3, :3], M[:3, 3], v.sensor, scale)["geometry_ids"] >= 0
    yy, xx = np.indices(hit.shape)
    x = np.floor((xx + 0.5) / scale * v.k - v.x0).astype(int)
    y = np.floor((yy + 0.5) / scale * v.k - v.y0).astype(int)
    ok = (x >= 0) & (y >= 0) & (x < v.sd.shape[1]) & (y < v.sd.shape[0])
    m = np.zeros_like(hit)
    m[ok] = v.sd[y[ok], x[ok]] > 0
    return float((hit & m).sum() / max(1, (hit | m).sum()))


def repair_photos(rc: MeshRaycaster, views: list[Outline], T: list[np.ndarray], centre: np.ndarray, radius: float,
                  stay_mm: float = 6.0, workers: int = 6, logger: logging.Logger | None = None
                  ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """A long object seen end-on can slide along the view: the edges still fit (small median error) while
    its tip is far off. Such photos show by their overlap; they are fitted again from the photos before
    and after. Returns (moves, overlap, usable)."""
    T = [t.copy() for t in T]

    def all_overlaps(idx, moves):
        with ThreadPoolExecutor(workers) as ex:
            return np.array(list(ex.map(lambda it: overlap(rc, views[it[0]], it[1]), zip(idx, moves))))

    n = len(views)
    ov = all_overlaps(range(n), T)
    miss = 1.0 - ov
    limit = max(0.06, 2.0 * float(np.median(miss)))
    bad = np.nonzero(miss > limit)[0]
    if 0 < len(bad) < n:
        good = np.nonzero(miss <= limit)[0]
        before = [good[good < i][-1] if (good < i).any() else good[0] for i in bad]
        after = [good[good > i][0] if (good > i).any() else good[-1] for i in bad]
        for near in (before, after):
            start = [T[j] for j in near]
            got, _ = fit_photos(rc, [views[i] for i in bad], start, centre, radius, stay_mm=stay_mm, iters=10, workers=workers)
            for cand in (start, got):
                o = all_overlaps(bad, cand)
                for q, i in enumerate(bad):
                    if o[q] > ov[i]:
                        ov[i], T[i] = o[q], cand[q].copy()
    use = 1.0 - ov <= limit
    if logger:
        logger.info("Outline overlap: median %.3f, %d photos off, %d repaired, left out: %s", float(np.median(ov)), len(bad),
                    len(bad) - int((~use).sum()), ", ".join(views[i].label for i in np.nonzero(~use)[0]) or "none")
    return T, ov, use
