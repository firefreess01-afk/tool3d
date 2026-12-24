"""Smooth only the inside of hollow objects (cups, pots) on a photo mesh.

Inside a shiny cup only a few straight-down photos see the floor and the glare moves with the camera,
so depth maps leave lumps several mm wide. The outside is checked by dozens of photos and keeps its
relief (engraving, wrapped handle).

A vertex is inside a cavity when walking away from the surface along its normal stays within the
voted visual hull (silhouettes cannot see into a cup, so the hull is filled there).

With `trusted` points (samples that many photos agree on, core/depth_consensus.py) the inside is not just
smoothed: the wall THICKNESS measured at trusted points is interpolated and the inside is put at that
distance from the well-measured outside. Lumps and false mounds on bare metal disappear instead of being
averaged in. Where nothing was trusted nearby the thickness is an interpolation, not a measurement.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


def cavity_weight(v: np.ndarray, n: np.ndarray, hull_npz: Path, reach: tuple[float, ...] = (0.06, 0.1, 0.15, 0.2)) -> np.ndarray:
    """1 inside a cavity, 0 elsewhere. `reach`: distances to walk, as a share of the longest edge."""
    h = np.load(str(hull_npz))
    occ = h["occ"].reshape(tuple(h["shape"]))
    step, origin = float(h["step"]), h["origin"]
    size = float(np.ptp(v, axis=0).max())
    w = np.ones(len(v), dtype=bool)
    for r in reach:
        ijk = np.rint((v + n * r * size - origin) / step).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < np.asarray(occ.shape)), axis=1)
        hit = np.zeros(len(v), dtype=bool)
        hit[ok] = occ[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        w &= hit
    return w.astype(np.float64)


def _cells(p: np.ndarray, n: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """One point per cell and facing."""
    key = np.hstack([np.rint(p / cell), np.rint(n)]).astype(np.int64)
    i = np.unique(key, axis=0, return_index=True)[1]
    return p[i], n[i]


class _Outside:
    """The outside of the vessel without parts fixed onto it (handle plates, foot ring)."""

    def __init__(self, p: np.ndarray, n: np.ndarray, inner: np.ndarray, size: float):
        p, n = _cells(p, n, 0.005 * size)
        d = cKDTree(inner).query(p, workers=-1)[0]
        near = d < 0.06 * size
        p, n, d = p[near], n[near], d[near]
        q = np.unique(np.rint(p / (0.02 * size)).astype(np.int64), axis=0, return_index=True)[1]
        local = np.median(d[q][cKDTree(p[q]).query(p, k=min(len(q), max(150, len(q) // 10)), workers=-1)[1]], axis=1)
        ok = d < 1.3 * local
        if (~ok).any():  # bevelled edges of a plate pass the test: drop them with it
            ok &= cKDTree(p[~ok]).query(p, workers=-1)[0] > 0.02 * size
        self.p, self.n, self.size = p[ok], n[ok], size
        self.tree = cKDTree(self.p)

    def depth(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(distance inward from the outside, outward direction) for points on the inside."""
        dist, i = self.tree.query(x, k=min(40, len(self.p)), workers=-1)
        nv = self.n[i[:, :8]].sum(1)
        nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-12)
        ni = self.n[i]
        # a chord of a circle is square to the sum of the normals at its ends: exact on round walls,
        # so the outside carries on correctly under a removed plate
        m = ni + nv[:, None]
        s = -((x[:, None] - self.p[i]) * m).sum(-1) / np.maximum((nv[:, None] * m).sum(-1), 1e-6)
        h = np.maximum(dist[:, 9], 0.01 * self.size)[:, None]
        g = np.exp(-0.5 * (dist / h) ** 2) * ((ni * nv[:, None]).sum(-1) > 0.8) + 1e-12
        return (g * s).sum(1) / g.sum(1), nv


def _thickness_target(v: np.ndarray, n: np.ndarray, w: np.ndarray, trusted: np.ndarray, size: float) -> tuple[np.ndarray, int] | None:
    """Positions of the cavity vertices (w > 0) at the interpolated wall thickness; None with too few trusted points."""
    inner = np.flatnonzero(w > 0)
    if len(inner) < 1000 or (w <= 0).sum() < 1000:
        return None
    outside = _Outside(v[w <= 0], n[w <= 0], v[w > 0.5], size)
    if len(outside.p) < 300:
        return None
    tp, tn = _cells(trusted[:, :3].astype(np.float64), trusted[:, 3:].astype(np.float64), 0.0025 * size)
    d, near = cKDTree(v).query(tp, workers=-1)
    tp = tp[(w[near] > 0.5) & ((tn * n[near]).sum(1) > 0.5) & (d < 0.02 * size)]
    if len(tp) < 300:
        return None
    # facing as extra coordinates: the wall takes its thickness from the wall, the floor from the floor
    t, nt = outside.depth(tp)
    ok = (t > 0.2 * np.median(t)) & (t < 2 * np.median(t))
    t, tt = t[ok], cKDTree(np.hstack([tp[ok], nt[ok] * size]))
    # wide median: agreed points come in small patches and a single patch can sit on a reflection
    t = np.median(t[tt.query(tt.data, k=min(len(t), max(200, len(t) // 8)), workers=-1)[1]], axis=1)
    k = min(100, len(t))
    now, nv = outside.depth(v[inner])
    dist, idx = tt.query(np.hstack([v[inner], nv * size]), k=k, workers=-1)
    g = np.exp(-0.5 * (dist / np.maximum(dist[:, k // 2], 0.01 * size)[:, None]) ** 2)
    x = v.copy()
    x[inner] += nv * (now - (g * t[idx]).sum(1) / g.sum(1))[:, None]
    return x, len(t)


def _smooth_along_lip(v: np.ndarray, n: np.ndarray, band: np.ndarray, size: float) -> np.ndarray:
    """Even out dents along the lip of the vessel; its cross-section (bead, flare) and its roundness stay.

    Along a lip the normals do not change, across it they turn: the direction of least normal variation is
    the lip direction. Heights are averaged ~3 % of the size along it and ~0.4 % across.
    """
    idx = np.flatnonzero(band)
    if len(idx) < 500:
        return v
    p, m = v[idx], n[idx]
    tree, x = cKDTree(p), v.copy()
    q, qn = _cells(p, m, 0.004 * size)
    qt = cKDTree(q)

    def part(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        i = qt.query(p[c], k=min(150, len(q)))[1]
        lam, vec = np.linalg.eigh(np.einsum("abi,abj->aij", qn[i], qn[i]) / i.shape[1])
        clear = np.clip((lam[:, 1] - 3 * lam[:, 0]) / 0.05, 0, 1)
        j = tree.query(p[c], k=min(1500, len(p)))[1]
        d = p[j] - p[c][:, None]
        al = np.einsum("abi,ai->ab", d, vec[:, :, 0])
        ac = np.maximum((d ** 2).sum(-1) - al ** 2, 0)
        g = np.exp(-0.5 * (al / (0.03 * size)) ** 2 - 0.5 * ac / (0.004 * size) ** 2) * (np.einsum("abi,ai->ab", m[j], m[c]) > 0.7)
        k = m[j] + m[c][:, None]
        s = (d * k).sum(-1) / np.maximum(np.einsum("abi,ai->ab", k, m[c]), 1e-6)
        return c, m[c] * (clear * (g * s).sum(1) / np.maximum(g.sum(1), 1e-9))[:, None]

    with ThreadPoolExecutor(8) as ex:
        for c, dx in ex.map(part, np.array_split(np.arange(len(p)), len(p) // 1500 + 1)):
            x[idx[c]] += dx
    return x


def smooth_cavity(mesh: Any, hull_npz: Path, sigma: float, logger: logging.Logger | None = None,
                  trusted: np.ndarray | None = None) -> dict[str, Any]:
    """Flatten lumps narrower than about `sigma` (share of the longest edge) inside cavities, in place."""
    import open3d as o3d

    v0 = np.asarray(mesh.vertices).copy()
    if trusted is not None:  # false mounds face the wall and would not count as inside: flatten them first
        smooth_cavity(mesh, hull_npz, sigma)
    mesh.compute_vertex_normals()
    v = np.asarray(mesh.vertices).copy()
    f = np.asarray(mesh.triangles)
    # orientation from the mesh itself: outward normals give a positive signed volume
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    sign = 1.0 if np.einsum("ij,ij->i", a - v.mean(0), np.cross(b - v.mean(0), c - v.mean(0))).sum() > 0 else -1.0
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), len(v))).tocsr()
    A = A + A.T
    P = sparse.diags(1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A

    # lumps tilt the normals: decide with smoothed normals, then drop speckles and feather the border
    n = np.asarray(mesh.vertex_normals) * sign
    for _ in range(30):
        n = P @ n
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    w = cavity_weight(v, n, hull_npz)
    for _ in range(20):
        w = P @ w
    w = np.clip((w - 0.5) * 2.5, 0.0, 1.0)

    size = float(np.ptp(v, axis=0).max())
    edge = float(np.median(np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)))
    iters = int(np.clip((sigma * size / edge) ** 2, 1, 3000))
    x, n_trust, lip = v.copy(), 0, None
    if trusted is not None:
        got = _thickness_target(v, n, w, trusted, size)
        if got is not None:
            # near the lip photos measure well: hand over gradually, about 3 % of the size below it
            soft = w.copy()
            for _ in range(int(np.clip((0.03 * size / edge) ** 2, 1, 1000))):
                soft = P @ soft
            lip = (soft > 0.03) & (soft < 0.97)
            soft = np.clip((soft - 0.5) * 2.2, 0.0, 1.0)
            x, n_trust = v0 + soft[:, None] * (got[0] - v0), got[1]
            iters = int(np.clip((0.4 * sigma * size / edge) ** 2, 1, 3000))  # only the seams are left to smooth
    for _ in range(iters):
        x += (0.5 * w)[:, None] * (P @ x - x)
    if lip is not None:
        for _ in range(2):
            mesh.vertices = o3d.utility.Vector3dVector(x)
            mesh.compute_vertex_normals()
            m = np.asarray(mesh.vertex_normals) * sign
            for _ in range(4):
                m = P @ m
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
            x = _smooth_along_lip(x, m, lip, size)
    mesh.vertices = o3d.utility.Vector3dVector(x)
    mesh.compute_vertex_normals()
    inside = w > 0.5
    moved = np.linalg.norm(x - v0, axis=1)[inside]
    info = {"cavity_vertices": int(inside.sum()), "share": round(float(inside.mean()), 3), "iterations": iters,
            "trusted_points": n_trust,
            "median_move_ratio": round(float(np.median(moved)) / size, 5) if len(moved) else 0.0}
    if logger:
        logger.info("Cavity smoothing: %.0f%% of the surface is inside a hollow, %d trusted thickness points, %d passes, "
                    "median move %.2f%% of the size", 100 * info["share"], n_trust, iters, 100 * info["median_move_ratio"])
    return info
