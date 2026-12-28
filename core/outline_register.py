"""Register the STL to one flip by the object's outline in every photo (6526KL685, a 2 mm crochet hook).

Thin shiny things give a few hundred stray tie points, too few for `register_stl_to_tie_points`. When the
cameras come from the table instead, the masks alone say where the object lies: the hull of all masks
gives a start, then ONE similarity is fitted to the outlines of all photos together. The masks may be a
few px too wide or too tight all along the edge, so that offset is solved as well instead of the scale.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from core.object_motion import Outline, hull_mesh, load_outline, main_axes, match_flip, overlap
from core.raycast_camera import MeshRaycaster


def _cut_by_frame(v: Outline) -> bool:
    ys, xs = np.nonzero(v.sd > 0)
    w, h = v.sensor["width"] * v.k, v.sensor["height"] * v.k
    return bool(xs.min() + v.x0 < 3 or ys.min() + v.y0 < 3 or xs.max() + v.x0 > w - 4 or ys.max() + v.y0 > h - 4)


def _to_model(v: Outline, T: np.ndarray) -> np.ndarray:
    """Camera pose of a photo in the STL frame (rotation stays a rotation, the scale goes into the centre)."""
    s = np.cbrt(np.linalg.det(T[:3, :3]))
    M = np.eye(4)
    M[:3, :3] = T[:3, :3] @ v.M[:3, :3] / s
    M[:3, 3] = T[:3, :3] @ v.M[:3, 3] + T[:3, 3]
    return M


class RimFinder:
    """Outline points of a mesh from any viewpoint, straight from its edges (rendering whole photos for a
    2 mm thing is 100 times slower)."""

    def __init__(self, V: np.ndarray, F: np.ndarray) -> None:
        self.rc = MeshRaycaster()
        self.rc.add_mesh(V, F)
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        self.n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        self.at = V[F[:, 0]]
        e = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        face = np.repeat(np.arange(len(F)), 3)
        o = np.lexsort((e[:, 1], e[:, 0]))
        e, face = e[o], face[o]
        k = np.nonzero((e[1:] == e[:-1]).all(1))[0]
        self.pair = np.stack([face[k], face[k + 1]], 1)
        self.mid = (V[e[k, 0]] + V[e[k, 1]]) / 2
        self.eps = 4e-4 * float(np.linalg.norm(np.ptp(V, axis=0)))

    def __call__(self, c: np.ndarray, most: int) -> np.ndarray:
        front = ((c - self.at) * self.n).sum(1) > 0
        k = np.nonzero(front[self.pair[:, 0]] != front[self.pair[:, 1]])[0]
        out = self.n[self.pair[k]].sum(1)
        d = self.mid[k] - c
        d /= np.linalg.norm(d, axis=1)[:, None]
        out -= (out * d).sum(1)[:, None] * d
        out /= np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]
        q = self.mid[k] + self.eps * out - c  # just outside the edge: free sight = outline, else an inner edge
        free = ~np.isfinite(self.rc.cast(np.broadcast_to(c, q.shape), q / np.linalg.norm(q, axis=1)[:, None])["t_hit"])
        p = self.mid[k][free]
        return p[:: max(1, len(p) // most)]


def fit_outlines(rim: RimFinder, views: list[Outline], T: np.ndarray, centre: np.ndarray, radius: float,
                 iters: int = 15, points: int = 400, workers: int = 6, blind: tuple[np.ndarray, float, float] | None = None,
                 offset: float = 0.0) -> tuple[np.ndarray, float, float]:
    """One world -> STL similarity for all photos. Returns (T, outline error in px, mask offset in px). The error
    is the mean over all outline points, each counted up to 10 px. `blind` = (direction, from, to): outline points
    outside that stretch are not used (a scan that misses the very tip would shift and stretch the whole object)."""
    T = T.copy()
    err = np.inf
    h = 0.05  # mm

    def one(v: Outline):
        M = _to_model(v, T)
        p = rim(M[:3, 3], points)
        if len(p) < 20:
            return None
        r = v.distance(p, M)
        J = np.ones((len(p), 8))
        for a in range(7):
            q = p - centre
            if a < 3:
                w = np.zeros(3)
                w[a] = h / radius
                q = q @ Rotation.from_rotvec(w).as_matrix().T
            elif a < 6:
                q = q + h * np.eye(3)[a - 3]
            else:
                q = q * (1 + h / radius)
            J[:, a] = (v.distance(q + centre, M) - r) / h
        use = np.abs(r) < 200
        if blind is not None:
            use &= (p @ blind[0] >= blind[1]) & (p @ blind[0] <= blind[2])
        return r, J, use

    def cost(parts, off: float) -> float:
        return float(np.mean([np.minimum(np.abs(r - off), 10.0).mean() for r, _, _ in parts]))

    for _ in range(iters):
        with ThreadPoolExecutor(workers) as ex:
            got = [g for g in ex.map(one, views) if g is not None]
        if not got:
            return T, np.inf, 0.0
        H, g = np.zeros((8, 8)), np.zeros(8)
        cut = max(2.0, 1.5 * float(np.median(np.abs(np.concatenate([r[u] for r, _, u in got]) - offset))))
        for r, J, u in got:
            r, J = r[u], J[u]
            if len(r) < 10:
                continue
            d = r - offset
            w = cut / np.maximum(np.abs(d), cut) / len(r)
            K = J.copy()
            K[:, 7] = -1.0
            H += K.T @ (K * w[:, None])
            g += K.T @ (d * w)
        x = -np.linalg.solve(H + 1e-9 * np.trace(H) * np.eye(8), g)
        offset += float(x[7])
        offset = float(np.clip(offset, -6.0, 6.0))  # more than that is a wrong start, not a loose mask
        x[:7] *= min(1.0, 6.0 / max(float(np.linalg.norm(x[:7])), 1e-9))
        F = np.eye(4)
        F[:3, :3] = Rotation.from_rotvec(x[:3] / radius).as_matrix() * (1 + x[6] / radius)
        F[:3, 3] = centre - F[:3, :3] @ centre + x[3:6]
        T = np.linalg.inv(F) @ T
        if np.abs(x[:7]).max() < 0.004:
            break
    with ThreadPoolExecutor(workers) as ex:
        err = cost([g for g in ex.map(one, views) if g is not None], offset)
    return T, err, offset


def register_stl_by_outline(stl_path: Path, cameras_json: Path, masks_dir: Path, near: np.ndarray,
                            logger: logging.Logger | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """`near`: some points on or beside the object (its few tie points), only to know where to look."""
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(stl_path))
    mesh.remove_duplicated_vertices()
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    data = json.loads(Path(cameras_json).read_text(encoding="utf-8"))
    masks = {m.stem.lower().removesuffix("_mask").removesuffix("-mask"): m for m in Path(masks_dir).iterdir() if m.is_file()}
    cams = [c for c in data["cameras"] if c.get("aligned") and c.get("transform_c2w") and c["label"].lower() in masks]
    if len(cams) < 6:
        raise ValueError(f"only {len(cams)} aligned photos with a mask")
    with ThreadPoolExecutor(6) as ex:
        views = list(ex.map(lambda c: load_outline(c["label"], np.asarray(c["transform_c2w"], float).reshape(4, 4),
                                                   data["sensors"][str(c["sensor_key"])], masks[c["label"].lower()]), cams))
    cut = [v for v in views if _cut_by_frame(v)]  # only part of the object is in the photo: its mask would cut the hull
    views = [v for v in views if not _cut_by_frame(v)]
    if len(views) < 6:
        raise ValueError("fewer than 6 photos show the whole object")
    mid = np.median(near, axis=0)
    r = np.linalg.norm(near - mid, axis=1)
    reach = 1.6 * float(np.quantile(r, 0.95))
    tol = max(2, len(views) // 12)
    v, _ = hull_mesh(views, np.stack([mid - reach, mid + reach]), np.eye(3), reach / 160, tol)
    A = main_axes(v)
    q = v @ A.T
    pad = 0.05 * np.ptp(q[:, 0])
    hull, _ = hull_mesh(views, np.array([q.min(0) - pad, q.max(0) + pad]), A, float(np.ptp(q[:, 0])) / 900, tol)

    stl_len = float(np.ptp(V @ main_axes(V)[0]))
    U = stl_len / float(np.ptp(hull @ main_axes(hull)[0]))
    rim = RimFinder(V, F)
    centre, radius = V.mean(0), stl_len / 4
    probe = views[:: max(1, len(views) // 12)]
    tried = []
    for e, T in match_flip(V, hull * U)[:16]:
        S = T.copy()
        S[:3, :3] *= U
        S, err, off = fit_outlines(rim, probe, S, centre, radius)
        tried.append((err, off, S))
    tried.sort(key=lambda t: t[0])
    best = []
    for err, off, S in tried[:4]:  # the last call is made by every photo, finer
        S, err, off = fit_outlines(rim, views, S, centre, radius, iters=8, points=900, offset=off)
        best.append((err, off, S, "none"))
    best.sort(key=lambda t: t[0])
    a = main_axes(V)[0]
    lo, hi, off_end = float((V @ a).min()), float((V @ a).max()), 0.06 * stl_len
    for end, keep in (("+", (a, lo, hi - off_end)), ("-", (a, lo + off_end, hi)), ("both", (a, lo + off_end, hi - off_end))):
        S, err, off = fit_outlines(rim, views, best[0][2], centre, radius, points=900, offset=best[0][1],
                                   blind=keep, iters=25)
        best.append((err, off, S, end))
    best.sort(key=lambda t: t[0])
    err, off, T, blind = best[0]

    def turn(X: np.ndarray) -> float:
        a, b = X[:3, :3] / np.cbrt(np.linalg.det(X[:3, :3])), T[:3, :3] / np.cbrt(np.linalg.det(T[:3, :3]))
        return float(np.degrees(Rotation.from_matrix(a @ b.T).magnitude()))

    rivals = [(round(e, 2), round(turn(X))) for e, _, X, *_ in sorted(best[1:] + tried[4:], key=lambda t: t[0]) if turn(X) > 5]
    ov = [overlap(rim.rc, w, np.eye(4)) for w in [Outline(w.label, _to_model(w, T), w.sensor, w.sd, w.x0, w.y0, w.k) for w in views]]
    px_mm = [float(w.sensor["f"]) / np.linalg.norm(_to_model(w, T)[:3, 3] - centre) for w in views]
    info = {"photos": len(views), "px_per_mm": round(float(np.median(px_mm)), 2), "cut_by_frame": [v.label for v in cut], "outline_px": round(err, 2), "mask_offset_px": round(off, 2), "end_left_out": blind,
            "camera_iou": {w.label: round(o, 4) for o, w in zip(ov, views)}, "rivals_px_deg": rivals[:4]}
    if logger:
        logger.info("Outline registration: %s", {k: v for k, v in info.items() if k != "camera_iou"})
    return T, info


def register_rigid_pose(pspec: dict[str, Any], stl_path: Path, tie_points_ply: Path, cameras_json: Path, work_dir: Path,
                        config: dict[str, Any], logger: logging.Logger | None = None) -> dict[str, Any]:
    """Registration of one rigid pose: tie points, or outlines as `multiface.rigid_outline_register` says
    (off | fallback = when tie points fail | always). A joint pose that fails is reported with no overlap,
    so the caller goes on pose by pose."""
    from core.registration import register_stl_to_tie_points

    mode = str((config.get("multiface") or {}).get("rigid_outline_register") or "off").lower()
    outline_ok = mode in ("fallback", "always") and bool(pspec.get("masks_dir")) and not pspec.get("joint")

    def by_outline() -> dict[str, Any]:
        return register_pose_by_outline(stl_path, tie_points_ply, cameras_json, Path(pspec["masks_dir"]), work_dir,
                                        float((config.get("registration") or {}).get("min_camera_iou", 0.76)), logger)

    if outline_ok and mode == "always":
        return by_outline()
    try:
        m = register_stl_to_tie_points(stl_path=stl_path, tie_points_ply=tie_points_ply, cameras_json_path=cameras_json,
                                       work_dir=work_dir, config=config, strategy="default", logger=logger)
        weak = float((m.get("silhouette_audit") or {}).get("median_iou") or 0.0) < 0.5
        if not (weak and outline_ok):
            return m
        why = "outlines do not match"
    except (IndexError, ValueError, RuntimeError) as exc:
        why = f"{type(exc).__name__}: {exc}"
        if not outline_ok and not pspec.get("joint"):
            raise
    if logger:
        logger.warning("Tie-point registration of %s failed (%s) -> %s", pspec.get("pose_id"), why,
                       "outline registration" if outline_ok else "pose by pose")
    if outline_ok:
        return by_outline()
    np.save(work_dir / "T_ms_to_stl.npy", np.eye(4))
    return {"mode": "failed", "reason": why, "silhouette_audit": {"median_iou": 0.0, "bad_cameras": []}}


def register_pose_by_outline(stl_path: Path, tie_points_ply: Path, cameras_json: Path, masks_dir: Path, work_dir: Path,
                             min_camera_iou: float = 0.76, logger: logging.Logger | None = None) -> dict[str, Any]:
    """Same files and metric names as `register_stl_to_tie_points`."""
    import open3d as o3d

    T, info = register_stl_by_outline(stl_path, cameras_json, masks_dir,
                                      np.asarray(o3d.io.read_point_cloud(str(tie_points_ply)).points), logger=logger)
    iou = info["camera_iou"]
    vals = np.array(list(iou.values()))
    # A thin object loses overlap with every px, so a photo is judged against its neighbours as well
    limit = min(min_camera_iou, float(np.median(vals)) - 0.12)
    audit = {"audited_cameras": len(iou), "mean_iou": round(float(vals.mean()), 4), "median_iou": round(float(np.median(vals)), 4),
             "min_iou": round(float(vals.min()), 4), "bad_cameras": [k for k, v in iou.items() if v < limit]}
    np.save(work_dir / "T_ms_to_stl.npy", T)
    np.save(work_dir / "T_total.npy", np.linalg.inv(T))
    (work_dir / "camera_iou.json").write_text(json.dumps({**audit, "per_camera_iou": iou}, indent=2), encoding="utf-8")
    s = float(np.cbrt(np.linalg.det(T[:3, :3])))
    px_mm = info["px_per_mm"]
    return {"mode": "outline", **{k: v for k, v in info.items() if k != "camera_iou"}, "median_error_mm": round(info["outline_px"] / px_mm, 4),
            "inlier_rmse_mm": round(info["outline_px"] / px_mm, 4), "scale_ms_to_stl": s, "fitness": audit["median_iou"],
            "T_ms_to_stl_path": str(work_dir / "T_ms_to_stl.npy"), "T_total_path": str(work_dir / "T_total.npy"),
            "camera_iou_path": str(work_dir / "camera_iou.json"), "silhouette_audit": audit}
