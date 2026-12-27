"""Closed mesh of a two-sided cloth object WITHOUT a scan, from its two flipped photo poses.

(`multiface.photo_only_merge: two-shell`, experimental, 2026-12-27.) Made for pillows with a wide flange:
Poisson fusion eats such a flange and a rigid fit tears it, because it falls to the other side when flipped.
1. Each pose becomes a clean height sheet in its own up-frame; the outline comes from mask voting, not
   from the ragged edge of the photo mesh.
2. The back sheet is bent (`core.cloth_arap`) so that its outline, its openwork seam and its flange lie on
   the front sheet; 0 and 180 deg are both tried.
3. Both sheets are stitched along the front outline -> closed mesh that feeds the scan (`soft-deformable`) path.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np


def _load_cams(p: Path) -> dict[str, Any]:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _similarity_up(mesh_v: np.ndarray, centers: np.ndarray, scale: float) -> np.ndarray:
    """Metashape -> mm frame with +Z towards the cameras, long edge of the object along X."""
    c = np.median(mesh_v, axis=0)
    _, _, Vt = np.linalg.svd((mesh_v - c)[:: max(1, len(mesh_v) // 50000)], full_matrices=False)
    z = Vt[2] * np.sign(Vt[2] @ (centers.mean(0) - c))
    R = np.stack([Vt[0], np.cross(z, Vt[0]), z])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = scale * R, -scale * R @ c
    return T


class Sheet:
    """Height sheet of one pose: grid x, y, height, inside mask, openwork line (all mm)."""

    def __init__(self, mesh_path: Path, cameras_json: Path, masks_dir: Path, photos_dir: Path, scale: float,
                 step: float = 1.0, logger: Any = None) -> None:
        import trimesh
        from PIL import Image
        from scipy import ndimage as nd
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        from core.raycast_camera import MeshRaycaster, sample_grid_bilinear
        from core.silhouette_qa import decompose_rigid_camera_in_stl, project_points_metashape

        cams = _load_cams(cameras_json)
        use = [c for c in cams["cameras"] if c.get("transform_c2w") is not None]
        centers = np.array([np.reshape(c["transform_c2w"], (4, 4))[:3, 3] for c in use], float)
        m = trimesh.load(str(mesh_path), force="mesh", process=True)
        e = np.asarray(m.edges_unique)
        _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(m.vertices),) * 2))
        fl = lab[np.asarray(m.faces)[:, 0]]
        m.update_faces(fl == np.bincount(fl).argmax())  # drop floating crumbs
        m.remove_unreferenced_vertices()
        self.T = _similarity_up(np.asarray(m.vertices), centers, scale)
        v = np.asarray(m.vertices) @ self.T[:3, :3].T + self.T[:3, 3]
        self.step = step
        lo, hi = v.min(0)[:2] - 25, v.max(0)[:2] + 25
        self.x, self.y = np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step)
        gx, gy = np.meshgrid(self.x, self.y)
        rc = MeshRaycaster()
        rc.add_mesh(v, np.asarray(m.faces))
        top = float(v[:, 2].max()) + 10
        o = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, top)]
        t = rc.cast(o, np.tile([0.0, 0, -1], (len(o), 1)))["t_hit"].reshape(gx.shape)
        have = np.isfinite(t)
        have = nd.binary_erosion(have, iterations=max(1, round(3 / step)))  # the rim of the photo mesh curls
        z = np.where(have, top - t, 0.0)
        z = nd.median_filter(np.where(have, z, 0.0), size=3) * have
        have &= np.abs(z - nd.median_filter(self._extend(z, have), size=2 * round(8 / step) + 1)) < 5.0 + 1e3 * nd.binary_erosion(have, iterations=round(8 / step))
        z = self._extend(z, have)

        # Outline: a cell belongs to the cloth when the near-vertical photos agree
        views = []
        for c in use:
            R, oc = decompose_rigid_camera_in_stl(np.reshape(np.asarray(c["transform_c2w"], float), (4, 4)), self.T)
            views.append((oc[2] / max(np.linalg.norm(oc), 1e-9), c, R, oc))
        views.sort(key=lambda a: -a[0])
        files = {p.stem.removesuffix("_mask"): p for p in Path(masks_dir).iterdir()}
        P = np.c_[gx.ravel(), gy.ravel(), z.ravel()]
        votes, seen, dark, dark_n = (np.zeros(gx.size) for _ in range(4))
        used = 0
        for up, c, R, oc in views:
            if up < 0.6 and used >= 6:
                break
            if c["label"] not in files or used >= 20:
                continue
            sen, sc = cams["sensors"][str(c["sensor_key"])], 0.25
            u, w_, front = project_points_metashape(P, R, oc, sen, sc)
            if front.sum() < len(P):
                continue
            sz = (round(sen["width"] * sc), round(sen["height"] * sc))
            inside = (u > 1) & (u < sz[0] - 1) & (w_ > 1) & (w_ < sz[1] - 1)
            msk = np.asarray(Image.open(files[c["label"]]).convert("L").resize(sz, Image.BILINEAR), float) / 255
            if msk.mean() > 0.6 or inside.mean() < 0.9:  # close-up: does not see the outline
                continue
            g = np.asarray(Image.open(Path(photos_dir) / Path(c["photo_path"]).name).convert("L").resize(sz, Image.BOX), float)
            hole = nd.grey_closing(g, size=(9, 9)) - g
            level = max(25.0, 0.25 * float(np.median(g[msk > 0.5])))
            votes[inside] += sample_grid_bilinear(msk, u[inside], w_[inside])
            seen[inside] += 1
            if up > 0.8:
                dark[inside] += np.clip(sample_grid_bilinear(hole, u[inside], w_[inside]) / level, 0, 1.5)
                dark_n[inside] += 1
            used += 1
        inside = nd.gaussian_filter((votes / np.maximum(seen, 1)).reshape(gx.shape), 1.0 / step) > 0.5
        lab, k = nd.label(inside)
        inside = nd.binary_fill_holes(lab == 1 + int(np.argmax(nd.sum(inside, lab, range(1, k + 1)))))
        self.inside = nd.binary_opening(inside, iterations=max(1, round(2 / step)))
        self.z = nd.gaussian_filter(z, 0.8 / step)
        self.gx, self.gy, self.have, self.views_used = gx, gy, have, used
        self.seam = self._seam_line((dark / np.maximum(dark_n, 1)).reshape(gx.shape)) if dark_n.max() >= 3 else None
        self.cover = float(have[self.inside].mean())
        if logger:
            logger.info("Sheet %s: %.1f x %.1f mm | %d outline views | mesh covers %.1f %% | openwork line %s", Path(cameras_json).parent.name,
                        *(np.ptp(gx[self.inside]), np.ptp(gy[self.inside])), used, 100 * have[self.inside].mean(),
                        "no" if self.seam is None else f"{len(self.seam)} pts")

    @staticmethod
    def _extend(z: np.ndarray, have: np.ndarray) -> np.ndarray:
        """Continue the surface beyond the known cells: nearest value, relaxed smooth."""
        from scipy import ndimage as nd

        idx = nd.distance_transform_edt(~have, return_distances=False, return_indices=True)
        out = z[tuple(idx)]
        for s in (6, 4, 2, 2, 1, 1):
            out = np.where(have, z, nd.gaussian_filter(out, s))
        return out

    def _seam_line(self, dark: np.ndarray) -> np.ndarray | None:
        """Points of long thin dark lines well inside the outline (hemstitch row)."""
        from scipy import ndimage as nd

        inner = nd.binary_erosion(self.inside, iterations=round(12 / self.step))
        line = nd.binary_closing((dark > 0.45) & inner, iterations=round(3 / self.step))
        lab, k = nd.label(line, np.ones((3, 3)))
        if k == 0:
            return None
        diag = np.hypot(*(np.ptp(self.gx[self.inside]), np.ptp(self.gy[self.inside])))
        keep = [i + 1 for i, s in enumerate(nd.find_objects(lab))
                if np.hypot(s[0].stop - s[0].start, s[1].stop - s[1].start) * self.step > 0.10 * diag]
        line = np.isin(lab, keep)
        if line.sum() * self.step < 0.5 * diag:
            return None
        pts = np.c_[self.gx[line], self.gy[line], self.z[line]]
        # One ring around the filling: drop embroidery / stains found inside it
        return pts[np.abs(self._ring_offset(pts, pts)) < 8.0]

    @staticmethod
    def _ring_offset(p: np.ndarray, ring: np.ndarray, bins: int = 72) -> np.ndarray:
        """Radial distance of points outside (+) / inside (-) a closed ring given as loose points."""
        c = 0.5 * (ring[:, :2].min(0) + ring[:, :2].max(0))

        def polar(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            d = q[:, :2] - c
            return np.arctan2(d[:, 1], d[:, 0]), np.hypot(d[:, 0], d[:, 1])

        a, rad = polar(ring)
        b = ((a + np.pi) / (2 * np.pi) * bins).astype(int) % bins
        k = np.array([i for i in range(bins) if (b == i).any()])
        rr = np.array([np.percentile(rad[b == i], 80) for i in k])
        ang = -np.pi + (k + 0.5) * 2 * np.pi / bins
        pa, pr = polar(p)
        return pr - np.interp(pa, ang, rr, period=2 * np.pi)

    def flange(self, p: np.ndarray) -> np.ndarray | None:
        """True for points of the single-cloth flange outside the openwork ring; None = no ring found."""
        return None if self.seam is None or len(self.seam) < 50 else self._ring_offset(p, self.seam) > 2.0

    def outline(self) -> np.ndarray:
        from scipy import ndimage as nd

        e = self.inside & ~nd.binary_erosion(self.inside)
        return np.c_[self.gx[e], self.gy[e], self.z[e]]

    def mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(verts, faces, normals) with normals towards the cameras."""
        i = -np.ones(self.z.shape, int)
        i[self.inside] = np.arange(int(self.inside.sum()))
        v = np.c_[self.gx[self.inside], self.gy[self.inside], self.z[self.inside]]
        a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
        q = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
        f = np.r_[np.c_[a[q], b[q], c[q]], np.c_[a[q], c[q], d[q]]]
        gy, gx = np.gradient(self.z, self.step)
        n = np.c_[-gx[self.inside], -gy[self.inside], np.ones(len(v))]
        return v, f, n / np.linalg.norm(n, axis=1, keepdims=True)


def bend_back_sheet(front: Sheet, back: Sheet, node_mm: float = 8.0, logger: Any = None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Back sheet in the front frame, bent until outline, openwork and flange meet the front sheet."""
    from scipy.spatial import cKDTree

    from core.cloth_arap import ClothWarp

    fv, _, fn = front.mesh()
    fo, fs = front.outline(), front.seam
    bv0, bf, bn0 = back.mesh()
    bo0, bs0 = back.outline(), back.seam
    # Only the flange of both photos is one and the same cloth. No ring: a narrow rim along the outline.
    b_fl, f_fl = back.flange(bv0), front.flange(fv)
    if b_fl is None:
        b_fl = cKDTree(bo0[:, :2]).query(bv0[:, :2])[0] < 6.0
    if f_fl is None:
        f_fl = cKDTree(fo[:, :2]).query(fv[:, :2])[0] < 10.0
    use_seam = fs is not None and bs0 is not None
    results = []
    for turn in (0, 180):
        a = np.radians(turn)
        F = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ np.diag([1.0, -1, -1])
        bv, bn, bo = bv0 @ F.T, bn0 @ F.T, bo0 @ F.T
        t = np.r_[0.5 * (fo.min(0) + fo.max(0) - bo.min(0) - bo.max(0))[:2], np.median(fo[:, 2]) - np.median(bo[:, 2])]
        bv, bo = bv + t, bo + t
        # In-plane rigid settle on outline + seam
        ref2 = cKDTree(np.r_[fo, fs][:, :2] if use_seam else fo[:, :2])
        refp = np.r_[fo, fs] if use_seam else fo
        src = np.r_[bo, bs0 @ F.T + t] if use_seam else bo
        A = np.eye(3)
        s2 = src.copy()
        for _ in range(40):
            k = ref2.query(s2[:, :2])[1]
            p, q = s2[:, :2], refp[k, :2]
            H = (p - p.mean(0)).T @ (q - q.mean(0))
            ang = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
            r = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            B = np.eye(3)
            B[:2, :2], B[:2, 2] = r, q.mean(0) - r @ p.mean(0)
            s2[:, :2] = p @ r.T + B[:2, 2]
            A = B @ A
        bv[:, :2] = bv[:, :2] @ A[:2, :2].T + A[:2, 2]
        bn[:, :2] = bn[:, :2] @ A[:2, :2].T
        w = ClothWarp(bv, bn, b_fl, node_mm)
        tree = cKDTree(bv)
        oi = np.unique(tree.query(s2[: len(bo)])[1])
        si = np.unique(tree.query(s2[len(bo):])[1]) if use_seam else np.zeros(0, int)
        to, ts = cKDTree(fo), cKDTree(fs) if use_seam else None
        x = bv
        for gate, it in ((40.0, 12), (30.0, 10), (20.0, 8), (12.0, 8), (8.0, 8), (6.0, 8)):
            P, W, Q = [], [], []
            for idx, tr, ref in ((oi, to, fo), (si, ts, fs)):
                if len(idx) == 0:
                    continue
                d, k = tr.query(x[idx])
                ok = d < 2 * gate
                P.append(x[idx][ok]); Q.append(ref[k[ok]])
                W.append(np.eye(3)[None] * (0.6 / (1 + (d[ok] / gate) ** 2))[:, None, None])
            # Flange contact: its back normals match the reversed front normals; the belly stays free
            w.solve(fv[f_fl], -fn[f_fl], 0.5 * gate, 0.4 * gate, it, (np.concatenate(P), np.concatenate(W), np.concatenate(Q)))
            x = w.skin()
        r0 = float(np.sqrt(np.mean(np.minimum(ref2.query(s2[:, :2])[0], 15.0) ** 2)))
        ro = float(np.median(to.query(x[oi])[0]))
        rs = float(np.median(ts.query(x[si])[0])) if use_seam else 0.0
        score = ro + rs + 100 * w.stretch_p95()
        if logger:
            logger.info("Back sheet %3d deg: before bending %.2f mm | outline %.2f mm | openwork %.2f mm | stretch p95 %.3f", turn, r0, ro, rs, w.stretch_p95())
        results.append((score, turn, x, {"outline_mm": ro, "openwork_mm": rs, "stretch_p95": w.stretch_p95()}))
    results.sort(key=lambda r: r[0])
    s, turn, x, rep = results[0]
    return x, bf, {**rep, "turn_deg": turn, "turn_margin": round(results[1][0] / max(s, 1e-6), 3)}


def stitch(front: Sheet, back_v: np.ndarray, back_f: np.ndarray, cloth_mm: float = 0.8) -> Any:
    """Closed mesh: front sheet + bent back sheet re-gridded under the same outline."""
    import trimesh
    from scipy import ndimage as nd

    from core.raycast_camera import MeshRaycaster

    rc = MeshRaycaster()
    rc.add_mesh(back_v, back_f)
    gx, gy, ins = front.gx, front.gy, front.inside
    low = float(back_v[:, 2].min()) - 10
    o = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, low)]
    t = rc.cast(o, np.tile([0.0, 0, 1], (len(o), 1)))["t_hit"].reshape(gx.shape)
    have = nd.binary_erosion(np.isfinite(t), iterations=2) & ins
    zb = Sheet._extend(np.where(have, low + t, 0.0), have)
    gap = nd.gaussian_filter(front.z - zb, 1.0 / front.step)
    # Flange: the two photo surfaces of one cloth differ by noise only -> constant cloth thickness there
    f = np.clip((gap - 2.0) / 4.0, 0, 1)
    fl = front.flange(np.c_[gx.ravel(), gy.ravel()])
    if fl is not None:
        f = f * ~nd.binary_erosion(fl.reshape(gx.shape), iterations=max(1, round(3 / front.step)))
        f = nd.gaussian_filter(f, 1.5 / front.step)
    zb = front.z - (cloth_mm * (1 - f) + np.maximum(gap, cloth_mm) * f)
    v, tri, _ = front.mesh()
    n = len(v)
    vb = v.copy()
    vb[:, 2] = zb[ins]
    e = np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=1)
    d = np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]
    _, first, cnt = np.unique(e, axis=0, return_index=True, return_counts=True)
    r = d[first[cnt == 1]]
    wall = np.r_[np.c_[r[:, 1], r[:, 0], r[:, 0] + n], np.c_[r[:, 1], r[:, 0] + n, r[:, 1] + n]]
    m = trimesh.Trimesh(np.r_[v, vb], np.r_[tri, tri[:, ::-1] + n, wall], process=False)
    m.remove_unreferenced_vertices()
    return m


def build_two_shell(front_pose: dict[str, Path], back_pose: dict[str, Path], centers: dict[str, list[float]], size_mm: float,
                    out_stl: Path, step: float = 1.0, logger: Any = None) -> dict[str, Any]:
    """`*_pose`: {"mesh", "cameras_json", "masks_dir", "photos_dir"}; `size_mm`: longest edge of the object."""
    from core.soft_flip_register import scale_from_background

    say: Callable[..., None] = logger.info if logger else (lambda *a: None)
    keys = ("mesh", "cameras_json", "masks_dir", "photos_dir")
    probe = Sheet(*[front_pose[k] for k in keys], scale=_guess_scale(front_pose, size_mm), step=2.0)
    if probe.cover < 0.75:
        raise RuntimeError(f"two-shell: the photo mesh covers only {probe.cover:.0%} of the front -> size and shape are not reliable")
    s1 = _guess_scale(front_pose, size_mm) * size_mm / longest_edge(probe)
    front = Sheet(*[front_pose[k] for k in keys], scale=s1, step=step, logger=logger)
    T1 = np.eye(4)
    T1[:3, :3] *= s1
    sc = scale_from_background(centers, front_pose["cameras_json"], back_pose["cameras_json"], T1, size_mm)
    if not sc["ok"]:
        raise RuntimeError(f"two-shell: no common scale from the background ({sc['reason']})")
    back = Sheet(*[back_pose[k] for k in keys], scale=sc["mm_per_unit"], step=step, logger=logger)
    if back.cover < 0.75:
        raise RuntimeError(f"two-shell: the photo mesh covers only {back.cover:.0%} of the back")
    bv, bf, rep = bend_back_sheet(front, back, logger=logger)
    m = stitch(front, bv, bf)
    m.export(str(out_stl))
    say("Two-shell mesh: %s mm | %d faces | watertight %s", np.round(m.extents, 1), len(m.faces), m.is_watertight)
    return {**rep, "background_scale": sc, "extents_mm": [float(v) for v in m.extents], "watertight": bool(m.is_watertight),
            "T_front": front.T.tolist(), "out_stl": str(out_stl)}


def _guess_scale(pose: dict[str, Path], size_mm: float) -> float:
    import trimesh

    v = np.asarray(trimesh.load(str(pose["mesh"]), force="mesh", process=False).vertices)
    c = v - np.median(v, axis=0)
    p = c @ np.linalg.svd(c[:: max(1, len(c) // 50000)], full_matrices=False)[2][0]
    return size_mm / float(np.percentile(p, 99.5) - np.percentile(p, 0.5))


def longest_edge(s: Sheet) -> float:
    """Long side of the smallest rectangle around the outline."""
    from scipy.spatial import ConvexHull

    p = s.outline()[:, :2]
    p = p[ConvexHull(p).vertices]
    best = None
    for a in np.radians(np.arange(0, 90, 0.5)):
        q = p @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        w = np.ptp(q, axis=0) + s.step
        if best is None or w.prod() < best[0]:
            best = (w.prod(), w.max())
    return float(best[1])


def run_two_shell_pipeline(
    poses_spec: list[dict[str, Any]], out_dir: Path, config: dict[str, Any], work_dir: Path | None = None,
    out_name: str | None = None, target_size_mm: float = 420.0, resume: bool = False,
) -> dict[str, Any]:
    """No scan: build the closed mesh, then texture it through the scan path (`soft-deformable` + `soft_flip_bend`).
    Alignments and photo meshes are made once and shared by both steps (same file names in the work dir)."""
    import copy

    from core.multiface_orchestrator import run_multiface_pipeline
    from core.orchestrator import MS_SCRIPTS_DIR, _run_metashape_script
    from core.real_qa import normalize_masks_for_metashape
    from core.state import PipelineState, setup_logger
    from core.system_info import resolve_photogrammetry_engine

    if len(poses_spec) != 2 or not all(p.get("masks_dir") for p in poses_spec):
        raise ValueError("two-shell needs exactly 2 poses, both with masks")
    out_dir = Path(out_dir).resolve()
    work_dir = Path(work_dir).resolve() if work_dir else out_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(work_dir)
    config = copy.deepcopy(config)
    ms, mf = config.setdefault("metashape", {}), config.setdefault("multiface", {})
    mf["soft_flip_bend"] = True
    _, exe = resolve_photogrammetry_engine(config)
    name = Path(out_name).stem if out_name else out_dir.name.replace("output_", "")
    stl = work_dir / "two_shell.stl"
    state = PipelineState.load_or_create(work_dir=work_dir, stl_path=stl, photos_dir=poses_spec[0]["photos_dir"], out_dir=out_dir,
                                         masks_dir=poses_spec[0]["masks_dir"], resume=resume)

    def run(script: str, args: list[str]) -> None:
        _run_metashape_script(metashape_exe=exe, script_path=MS_SCRIPTS_DIR / script, script_args=args,
                              timeout_seconds=int(ms.get("timeout_seconds", 7200)), logger=logger)

    poses = []
    for p in poses_spec:
        w = work_dir / p["pose_id"]
        w.mkdir(parents=True, exist_ok=True)
        masks = Path(normalize_masks_for_metashape(photos_dir=p["photos_dir"], masks_dir=p["masks_dir"], out_dir=w / "masks_aligned_raw", logger=logger))
        mesh, stage = w / "rough_mesh.obj", f"stage2_align_{p['pose_id']}"
        if not (resume and state.is_stage_done(stage) and mesh.is_file()):
            state.mark_stage_started(stage)
            run("ms_align_and_rough.py", [
                "--photos", str(p["photos_dir"]), "--project", str(w / "project.psx"), "--tie-points-out", str(w / "tie_points.ply"),
                "--cameras-out", str(w / "cameras.json"), "--metrics-out", str(w / "ms_align_metrics.json"),
                "--min-quality", str(ms.get("min_image_quality", 0.5)), "--match-downscale", str(ms.get("match_downscale", 0)),
                "--keypoint-limit", str(ms.get("keypoint_limit", 60000)), "--tiepoint-limit", str(ms.get("tiepoint_limit", 4000)),
                "--reproj-filter", str(ms.get("gradual_selection_reproj_px", 0.6)), "--masks", str(masks),
                "--build-rough-mesh", "--rough-out", str(mesh), "--depth-downscale", str(mf.get("two_shell_depth_downscale", 4)),
                "--face-count", "high"])  # plain cloth: a finer depth level loses the middle of the pillow
            state.mark_stage_done(stage, json.loads((w / "ms_align_metrics.json").read_text(encoding="utf-8")))
        poses.append({"mesh": mesh, "cameras_json": w / "cameras.json", "masks_dir": masks, "photos_dir": Path(p["photos_dir"])})

    centers = work_dir / "background" / "centers.json"
    if not centers.is_file():
        centers.parent.mkdir(exist_ok=True)
        run("ms_background_align.py", ["--photos", *[str(p["photos_dir"]) for p in poses], "--masks", *[str(p["masks_dir"]) for p in poses],
                                       "--project", str(centers.parent / "background.psx"), "--out", str(centers)])
    stage = "stage2b_two_shell"
    if not (resume and state.is_stage_done(stage) and stl.is_file()):
        state.mark_stage_started(stage)
        rep = build_two_shell(poses[0], poses[1], json.loads(centers.read_text(encoding="utf-8"))["centers"], target_size_mm, stl,
                              step=float(mf.get("two_shell_step_mm", 0.8)), logger=logger)
        state.mark_stage_done(stage, rep)
    import shutil

    shutil.copy2(stl, out_dir / f"{name.removesuffix('_textured')}_reconstructed.stl")
    return run_multiface_pipeline("soft-deformable", stl, poses_spec, out_dir, config, work_dir=work_dir, out_name=out_name, resume=True)
