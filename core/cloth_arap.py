"""Bend a scanned cloth object (pillow with a wide flange) onto the shape it took in another pose.

Embedded as-rigid-as-possible deformation: control nodes on the scan are pulled onto the photo mesh
of the pose (only where its cameras really see the scan), every node keeps a local rotation, so the
flange swings to the other side with its true width instead of being stretched like a TPS does.
Then the outline (photo masks) and the openwork seam line (dark holes) of several photos settle the
last millimetres, which the photo mesh cannot: its flange edge is ragged and plain cloth slides.
Used by `core.multiface_orchestrator` behind `multiface.soft_arap_warp` (experimental, 2026-12-27).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# (3D points on the current mesh, 3x3 weight matrices, 3D targets)
Pull = tuple[np.ndarray, np.ndarray, np.ndarray]


def _best_rotations(H: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(H)
    V = np.swapaxes(Vt, 1, 2)
    d = np.linalg.det(V @ np.swapaxes(U, 1, 2))
    V[:, :, 2] *= np.sign(np.where(d == 0, 1.0, d))[:, None]
    return V @ np.swapaxes(U, 1, 2)


class ClothWarp:
    """All lengths share the unit of `verts`."""

    def __init__(self, verts: np.ndarray, normals: np.ndarray, visible: np.ndarray,
                 node_spacing: float, rigidity: float = 1.0) -> None:
        import scipy.sparse as sp
        from scipy.spatial import cKDTree

        self.verts, self.h = np.asarray(verts, dtype=np.float64), float(node_spacing)

        def _pick(idx: np.ndarray) -> np.ndarray:  # one vertex per voxel, seen / unseen skin apart
            if len(idx) == 0:
                return idx
            key = np.floor((self.verts[idx] - self.verts.min(0)) / self.h).astype(np.int64)
            return idx[np.unique(key, axis=0, return_index=True)[1]]

        nid = np.unique(np.concatenate([_pick(np.where(visible)[0]), _pick(np.where(~visible)[0])]))
        self.P, self.Pn, self.seen = self.verts[nid], np.asarray(normals)[nid], visible[nid]
        n = self.n = len(self.P)
        self.rest_tree = cKDTree(self.P)
        # 3D neighbours: ties both faces of the thin flange together, belly to rim along the surface
        _, nb = self.rest_tree.query(self.P, 11)
        e = np.unique(np.sort(np.c_[np.repeat(np.arange(n), 10), nb[:, 1:].ravel()], axis=1), axis=0)
        self.i, self.j = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
        self.d0 = self.P[self.i] - self.P[self.j]
        self.w = rigidity * self.h / np.maximum(np.linalg.norm(self.d0, axis=1), 0.25 * self.h)
        L = sp.csr_matrix((-self.w, (self.i, self.j)), shape=(n, n))
        L = L - sp.diags(np.asarray(L.sum(axis=1)).ravel())
        self.L3 = sp.kron(2.0 * L, sp.eye(3), format="csr")
        self.X, self.R = self.P.copy(), np.tile(np.eye(3), (n, 1, 1))
        self.matched = 0.0

    def solve(self, target_pts: np.ndarray, target_normals: np.ndarray, gate_hi: float, gate_lo: float,
              iterations: int, pull: Pull | None = None) -> None:
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla
        from scipy.spatial import cKDTree

        n, sid, tree = self.n, np.where(self.seen)[0], cKDTree(target_pts)
        if pull is not None:  # bind every pulled point to its nearest node, keep the offset
            pp, pA, pq = pull
            _, pk = cKDTree(self.X).query(pp)
            off = pp - self.X[pk]
        for it in range(iterations):
            gate = gate_hi * (gate_lo / gate_hi) ** (it / max(iterations - 1, 1))
            _, k = tree.query(self.X[sid], 1)
            q, qn = target_pts[k], target_normals[k]
            r = np.linalg.norm(self.X[sid] - q, axis=1)
            nn = np.einsum("nij,nj->ni", self.R[sid], self.Pn[sid])
            # Normals must agree: wall points must not grab the flat flange below them
            ok = (r < gate) & (np.sum(nn * qn, axis=1) > 0.35)
            rob = np.where(ok, 1.0 / (1.0 + (r / (0.5 * gate)) ** 2), 0.0)
            A = (np.einsum("ni,nj->nij", qn, qn) + 0.05 * np.eye(3)[None]) * rob[:, None, None]
            blocks, b = np.zeros((n, 3, 3)), np.zeros((n, 3))
            blocks[sid], b[sid] = A, np.einsum("nij,nj->ni", A, q)
            if pull is not None:
                np.add.at(blocks, pk, pA)
                np.add.at(b, pk, np.einsum("nij,nj->ni", pA, pq - off))
            np.add.at(b, self.i, self.w[:, None] * np.einsum("nij,nj->ni", self.R[self.i] + self.R[self.j], self.d0))
            D = sp.bsr_matrix((blocks, np.arange(n), np.arange(n + 1)), shape=(3 * n, 3 * n)).tocsr()
            self.X = spla.spsolve((D + self.L3 + 1e-9 * sp.eye(3 * n)).tocsc(), b.ravel()).reshape(n, 3)
            H = np.zeros((n, 3, 3))
            np.add.at(H, self.i, self.w[:, None, None] * np.einsum("ni,nj->nij", self.d0, self.X[self.i] - self.X[self.j]))
            self.R = _best_rotations(H)
            self.matched = float(np.mean(ok))

    def skin(self, k: int = 6) -> np.ndarray:
        out = np.zeros_like(self.verts)
        for s in range(0, len(out), 200000):
            v = self.verts[s:s + 200000]
            dd, kk = self.rest_tree.query(v, k, workers=-1)
            ww = np.exp(-((dd / self.h) ** 2)) + 1e-9
            ww /= ww.sum(1, keepdims=True)
            loc = np.einsum("nkij,nkj->nki", self.R[kk], v[:, None] - self.P[kk]) + self.X[kk]
            out[s:s + 200000] = np.einsum("nk,nki->ni", ww, loc)
        return out

    def stretch_p95(self) -> float:
        l1 = np.linalg.norm(self.X[self.i] - self.X[self.j], axis=1)
        return float(np.percentile(np.abs(l1 / np.maximum(np.linalg.norm(self.d0, axis=1), 1e-12) - 1.0), 95))


class ImagePull:
    """Outline + openwork seam residuals of the current mesh in the photos of one pose."""

    def __init__(self, cameras: dict[str, Any], T_ms_to_stl: np.ndarray, faces: np.ndarray, mask_dir: Path,
                 photo_dir: Path | None = None, max_views: int = 24, scale: float = 0.25) -> None:
        from PIL import Image
        from scipy import ndimage as nd

        self.faces, self.scale, self.views = faces, scale, []
        cams = [c for c in cameras["cameras"] if c.get("aligned") and c.get("transform_c2w") is not None]
        files = {p.stem.removesuffix("_mask"): p for p in Path(mask_dir).iterdir()}
        cams = [c for c in cams if c["label"] in files]
        for c in cams[:: max(1, int(np.ceil(len(cams) / max_views)))]:
            sen = cameras["sensors"][str(c["sensor_key"])]
            sz = (round(sen["width"] * scale), round(sen["height"] * scale))
            m = np.asarray(Image.open(files[c["label"]]).convert("L").resize(sz, Image.BILINEAR)) > 127
            edge = m & ~nd.binary_erosion(m, border_value=1)
            seam = None
            if photo_dir is not None:
                g = np.asarray(Image.open(Path(photo_dir) / Path(c["photo_path"]).name).convert("L").resize(sz, Image.BOX), float)
                inner = nd.binary_erosion(m, iterations=max(4, round(0.02 * np.sqrt(m.sum()))))
                bh = nd.grey_closing(g, size=(9, 9)) - g
                hole = (bh > max(35.0, 0.35 * float(np.median(g[m])) if m.any() else 35.0)) & inner
                line = nd.binary_closing(hole, iterations=4)
                lab, k = nd.label(line, np.ones((3, 3)))
                if k:  # keep long chains only: specks and stains are short
                    span = [max(s[0].stop - s[0].start, s[1].stop - s[1].start) for s in nd.find_objects(lab)]
                    line = np.isin(lab, 1 + np.where(np.asarray(span) > 0.12 * np.sqrt(m.sum()))[0])
                    seam = line if line.sum() > 50 else None
            self.views.append([sen, None, None, edge, seam, c["label"]])
        self.set_pose(cameras, T_ms_to_stl)

    def set_pose(self, cameras: dict[str, Any], T_ms_to_stl: np.ndarray) -> None:
        from core.silhouette_qa import decompose_rigid_camera_in_stl

        c2w = {c["label"]: c.get("transform_c2w") for c in cameras["cameras"]}
        for v in self.views:
            v[1], v[2] = decompose_rigid_camera_in_stl(np.asarray(c2w[v[5]], float).reshape(4, 4), T_ms_to_stl)

    def __call__(self, verts: np.ndarray, gate: float, seam_pts: np.ndarray | None = None,
                 weight: float = 1.0, seam_weight: float = 1.0) -> tuple[Pull | None, dict[str, float]]:
        from scipy.spatial import cKDTree

        from core.raycast_camera import MeshRaycaster, extract_contour_points, pixels_to_normalized
        from core.silhouette_qa import project_points_metashape

        rc = MeshRaycaster()
        rc.add_mesh(verts, self.faces)
        P, A, Q, res_o, res_s = [], [], [], [], []

        def add(p: np.ndarray, uv: np.ndarray, target: np.ndarray, sen: dict, R: np.ndarray, o: np.ndarray, w: float) -> np.ndarray:
            ys, xs = np.nonzero(target)
            t = np.c_[xs + 0.5, ys + 0.5] / self.scale
            _, k = cKDTree(t).query(uv)
            x, y = pixels_to_normalized(t[k, 0], t[k, 1], sen)
            d = np.c_[x, y, np.ones(len(x))] @ R.T
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            q = o + d * np.sum((p - o) * d, axis=1, keepdims=True)
            r = np.linalg.norm(q - p, axis=1)
            ok = r < gate
            P.append(p[ok]); Q.append(q[ok])
            A.append((np.eye(3)[None] - np.einsum("ni,nj->nij", d[ok], d[ok])) * (w / (1.0 + (r[ok] / (0.5 * gate)) ** 2))[:, None, None])
            return r

        for sen, R, o, edge, seam, _ in self.views:
            p, uv = extract_contour_points(rc, R, o, sen, scale=self.scale * 0.6, bisect_iters=4, max_points=1200)
            if len(p) and edge.any():
                res_o.append(add(p, uv, edge, sen, R, o, weight))
            if seam is not None and seam_pts is not None and len(seam_pts):
                s = seam_pts[rc.visible_from(seam_pts, o, 3.0)]
                u, v, front = project_points_metashape(s, R, o, sen)
                if len(u):
                    res_s.append(add(s[front], np.c_[u, v], seam, sen, R, o, seam_weight))
        rep = {"outline_p50": float(np.median(np.concatenate(res_o))) if res_o else 0.0,
               "outline_p90": float(np.percentile(np.concatenate(res_o), 90)) if res_o else 0.0,
               "seam_p50": float(np.median(np.concatenate(res_s))) if res_s else 0.0,
               "seam_views": len(res_s)}
        return ((np.concatenate(P), np.concatenate(A), np.concatenate(Q)) if P else None), rep
