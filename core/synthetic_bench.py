"""Virtual bench: synthetic multi-pose photo sets with exact ground truth.

From a textured mesh (e.g. Google Scanned Objects OBJ + PNG) build what the rigid-multiface
pipeline sees after Metashape alignment, but with a known answer:

  case/
    stl/model.stl                     geometry only, mm, "STL frame"
    pose_k/photos/*.jpg, masks/*.png  ray-cast renders through a Brown-distorted camera
    pose_k/cameras.json               ``ms_align_and_rough.export_cameras_json`` layout,
                                      transforms in an arbitrary per-pose "chunk internal" frame
    pose_k/tie_points.ply             noisy textured surface points in that internal frame
    joint/cameras.json, tie_points.ply  all poses in one internal frame (joint alignment)
    truth.json                        T_ms_to_stl ground truth, exposure, injected faults

Controlled faults: per-pose exposure gain + white balance, a few drifted cameras, darkened
table-contact zone, drifted pose groups inside the joint chunk. All randomness is seeded.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from core.raycast_camera import MeshRaycaster

# Resting orientations applied to the STL before it is put on the turntable (pose 0 = as scanned).
FLIP_ROTATIONS_DEG: list[tuple[str, float]] = [("x", 0.0), ("x", 180.0), ("x", 90.0), ("y", 90.0), ("x", -90.0), ("y", -90.0)]


@dataclass
class BenchConfig:
    width: int = 1500
    height: int = 1000
    hfov_deg: float = 42.0
    k1: float = -0.06
    k2: float = 0.03
    p1: float = 2.0e-4
    p2: float = -1.0e-4
    n_poses: int = 3
    ring_elevations_deg: list[float] = field(default_factory=lambda: [12.0, 32.0, 55.0])
    cams_per_ring: int = 10
    fill: float = 0.8
    exposure_gain_range: tuple[float, float] = (0.80, 1.18)
    wb_jitter: float = 0.03
    contact_darkening: float = 0.35
    n_bad_cameras: int = 2
    bad_camera_rot_deg: float = 0.8
    joint_pose_drift_deg: float = 0.0
    joint_pose_drift_mm: float = 0.0
    tie_points: int = 6000
    tie_noise_mm: float = 0.15
    tie_outlier_frac: float = 0.03
    noise_sigma: float = 1.5
    jpeg_quality: int = 92
    seed: int = 7


# --------------------------------------------------------------------------- geometry helpers


def rot_axis(axis: str | np.ndarray, deg: float) -> np.ndarray:
    if isinstance(axis, str):
        a = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}[axis]
    else:
        a = np.asarray(axis, dtype=np.float64)
        a = a / max(float(np.linalg.norm(a)), 1e-12)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * (K @ K)


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def similarity(R: np.ndarray, t: np.ndarray, s: float = 1.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = s * np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def apply_T(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def camera_c2w_to_internal(M_c2w: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Metashape keeps camera rotations orthonormal; the chunk scale only moves the centre."""
    A = S[:3, :3]
    s = float(np.cbrt(np.linalg.det(A)))
    R_s = A / s
    out = np.eye(4)
    out[:3, :3] = R_s @ M_c2w[:3, :3]
    out[:3, 3] = apply_T(S, M_c2w[:3, 3][None])[0]
    return out


def look_at_c2w(centre: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    z = target - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, np.array([1.0, 0, 0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, centre
    return M


# --------------------------------------------------------------------------- mesh loading


@dataclass
class TexturedMesh:
    vertices: np.ndarray  # (n,3) mm
    faces: np.ndarray  # (m,3)
    uv: np.ndarray  # (n,2)
    texture: np.ndarray  # (H,W,3) float 0..1

    def sample_albedo(self, face_ids: np.ndarray, bary_uv: np.ndarray) -> np.ndarray:
        f = self.faces[face_ids]
        a, b = bary_uv[:, 0:1], bary_uv[:, 1:2]
        uv = (1.0 - a - b) * self.uv[f[:, 0]] + a * self.uv[f[:, 1]] + b * self.uv[f[:, 2]]
        return bilinear(self.texture, uv)


def bilinear(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    H, W = tex.shape[:2]
    x = np.mod(uv[:, 0], 1.0) * W - 0.5
    y = (1.0 - np.mod(uv[:, 1], 1.0)) * H - 0.5
    x0 = np.clip(np.floor(x).astype(np.int64), 0, W - 1)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, H - 1)
    x1 = np.clip(x0 + 1, 0, W - 1)
    y1 = np.clip(y0 + 1, 0, H - 1)
    fx = np.clip(x - x0, 0, 1)[:, None]
    fy = np.clip(y - y0, 0, 1)[:, None]
    return (tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx) * (1 - fy) + (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy


def load_gso_object(obj_dir: Path, unit_scale: float = 1000.0) -> TexturedMesh:
    """Load a Google Scanned Objects model folder (meshes/model.obj + materials/textures/texture.png)."""
    import trimesh

    obj_dir = Path(obj_dir)
    mesh = trimesh.load(str(obj_dir / "meshes" / "model.obj"), process=False, force="mesh")
    uv = np.asarray(getattr(mesh.visual, "uv", None), dtype=np.float64)
    if uv is None or uv.ndim != 2 or len(uv) != len(mesh.vertices):
        raise ValueError(f"{obj_dir}: mesh has no per-vertex UV")
    tex_path = obj_dir / "materials" / "textures" / "texture.png"
    with Image.open(tex_path) as im:
        tex = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
    return TexturedMesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float64) * unit_scale,
        faces=np.asarray(mesh.faces, dtype=np.int64),
        uv=uv,
        texture=tex,
    )


def write_stl(mesh: TexturedMesh, path: Path) -> None:
    import trimesh

    tm = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)  # merge UV-seam duplicates
    path.parent.mkdir(parents=True, exist_ok=True)
    tm.export(str(path))


# --------------------------------------------------------------------------- bench builder


def make_sensor(cfg: BenchConfig) -> dict[str, Any]:
    f = 0.5 * cfg.width / math.tan(math.radians(0.5 * cfg.hfov_deg))
    return {
        "key": 0,
        "width": int(cfg.width),
        "height": int(cfg.height),
        "f": float(f),
        "cx": 3.0,
        "cy": -2.0,
        "b1": 0.0,
        "b2": 0.0,
        "k1": cfg.k1,
        "k2": cfg.k2,
        "k3": 0.0,
        "k4": 0.0,
        "p1": cfg.p1,
        "p2": cfg.p2,
    }


def pose_placement(vertices_stl: np.ndarray, pose_idx: int, rng: np.random.Generator) -> np.ndarray:
    """Rigid STL->world: flip, random yaw about the turntable axis, rest on z=0, centred."""
    ax, deg = FLIP_ROTATIONS_DEG[pose_idx % len(FLIP_ROTATIONS_DEG)]
    R = rot_axis("z", float(rng.uniform(0, 360))) @ rot_axis(ax, deg)
    p = vertices_stl @ R.T
    lo, hi = p.min(axis=0), p.max(axis=0)
    t = np.array([-0.5 * (lo[0] + hi[0]), -0.5 * (lo[1] + hi[1]), -lo[2]])
    return similarity(R, t)


def ring_cameras(cfg: BenchConfig, target: np.ndarray, radius_obj: float, sensor: dict[str, Any], rng: np.random.Generator) -> list[np.ndarray]:
    vfov = 2 * math.atan(0.5 * cfg.height / sensor["f"])
    dist = radius_obj / math.tan(0.5 * vfov * cfg.fill)
    out = []
    for ri, el in enumerate(cfg.ring_elevations_deg):
        for k in range(cfg.cams_per_ring):
            az = math.radians(360.0 * k / cfg.cams_per_ring + ri * 360.0 / (2 * cfg.cams_per_ring) + rng.uniform(-3, 3))
            e = math.radians(el + rng.uniform(-2, 2))
            d = dist * rng.uniform(0.95, 1.05)
            c = target + d * np.array([math.cos(e) * math.cos(az), math.cos(e) * math.sin(az), math.sin(e)])
            out.append(look_at_c2w(c, target + rng.normal(scale=0.03 * radius_obj, size=3)))
    return out


def _table_texture(rng: np.random.Generator, n: int = 512) -> np.ndarray:
    from scipy import ndimage

    base = ndimage.gaussian_filter(rng.normal(size=(n, n)), 3.0)
    base = (base - base.mean()) / (base.std() + 1e-9)
    return np.clip(0.42 + 0.06 * base, 0, 1)


def render_view(
    rc: MeshRaycaster,
    obj_gid: int,
    mesh_world: TexturedMesh,
    M_c2w: np.ndarray,
    sensor: dict[str, Any],
    table_tex: np.ndarray,
    table_extent: float,
    radius_obj: float,
    gain_rgb: np.ndarray,
    cfg: BenchConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    r = rc.render_camera(M_c2w[:3, :3], M_c2w[:3, 3], sensor, 1.0)
    h, w = r["h"], r["w"]
    gid = r["geometry_ids"].ravel()
    t = r["t_hit"].ravel()
    d = r["dirs_world"]
    img = np.full((h * w, 3), 0.12, dtype=np.float64)
    hitp = r["origin"] + d * np.where(np.isfinite(t), t, 0.0)[:, None]
    n = r["normals"].reshape(-1, 3)
    n = n * np.where(np.einsum("ij,ij->i", n, d) > 0, -1.0, 1.0)[:, None]
    light = r["origin"] + np.array([0.0, 0.0, 0.6 * radius_obj * 4])
    ldir = light - hitp
    ldir /= np.maximum(np.linalg.norm(ldir, axis=1, keepdims=True), 1e-9)
    shade = 0.45 + 0.55 * np.clip(np.einsum("ij,ij->i", n, ldir), 0, 1)

    obj = gid == obj_gid
    if np.any(obj):
        alb = mesh_world.sample_albedo(r["primitive_ids"].ravel()[obj], r["primitive_uvs"].reshape(-1, 2)[obj])
        z = hitp[obj, 2]
        contact = 1.0 - cfg.contact_darkening * np.clip(1.0 - z / (0.12 * radius_obj), 0, 1)
        img[obj] = alb * (shade[obj] * contact)[:, None]
    tab = (gid >= 0) & ~obj
    if np.any(tab):
        n_t = table_tex.shape[0]
        ij = np.clip(((hitp[tab, :2] / table_extent) * 0.5 + 0.5) * (n_t - 1), 0, n_t - 1).astype(np.int64)
        img[tab] = (table_tex[ij[:, 1], ij[:, 0]] * shade[tab])[:, None]
    img = img * gain_rgb[None, :]
    img = img * 255.0 + rng.normal(scale=cfg.noise_sigma, size=img.shape)
    img8 = np.clip(img, 0, 255).astype(np.uint8).reshape(h, w, 3)
    mask = obj.reshape(h, w)
    return img8, mask


def _texture_gradient_weights(mesh: TexturedMesh, face_ids: np.ndarray, bary: np.ndarray) -> np.ndarray:
    lum = mesh.texture.mean(axis=2)
    gy, gx = np.gradient(lum)
    gmag = np.sqrt(gx * gx + gy * gy)[..., None]
    f = mesh.faces[face_ids]
    a, b = bary[:, 0:1], bary[:, 1:2]
    uv = (1.0 - a - b) * mesh.uv[f[:, 0]] + a * mesh.uv[f[:, 1]] + b * mesh.uv[f[:, 2]]
    return bilinear(gmag, uv)[:, 0]


def _sample_surface(mesh: TexturedMesh, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = mesh.vertices[mesh.faces]
    area = 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)
    fid = rng.choice(len(mesh.faces), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    bary = np.stack([r1, r2], axis=1)
    pts = (1 - r1 - r2)[:, None] * v[fid, 0] + r1[:, None] * v[fid, 1] + r2[:, None] * v[fid, 2]
    return pts, fid, bary


def _count_views(rc: MeshRaycaster, pts_world: np.ndarray, cams: list[np.ndarray], sensor: dict[str, Any], tol: float) -> np.ndarray:
    from core.silhouette_qa import project_points_metashape

    cnt = np.zeros(len(pts_world), dtype=np.int64)
    for M in cams:
        u, v, front = project_points_metashape(pts_world, M[:3, :3], M[:3, 3], sensor)
        inside = np.zeros(len(pts_world), dtype=bool)
        idx = np.where(front)[0]
        ok = (u >= 0) & (u < sensor["width"]) & (v >= 0) & (v < sensor["height"])
        inside[idx[ok]] = True
        vis = np.zeros(len(pts_world), dtype=bool)
        if inside.any():
            vis[inside] = rc.visible_from(pts_world[inside], M[:3, 3], tol)
        cnt += vis
    return cnt


def _write_ply(path: Path, pts: np.ndarray) -> None:
    import open3d as o3d

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64))
    path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(path), pc, write_ascii=False)


def _random_internal_frame(rng: np.random.Generator) -> np.ndarray:
    s = float(np.exp(rng.uniform(np.log(0.05), np.log(0.5))))  # Metashape chunks are unitless
    return similarity(random_rotation(rng), rng.normal(scale=3.0, size=3), s)


def _perturb_c2w(M: np.ndarray, deg: float, rng: np.random.Generator) -> np.ndarray:
    out = M.copy()
    out[:3, :3] = rot_axis(rng.normal(size=3), deg) @ M[:3, :3]
    return out


def build_bench_case(
    mesh: TexturedMesh,
    out_dir: Path,
    cfg: BenchConfig | None = None,
    name: str = "object",
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Render a full synthetic multi-pose case. Returns (and writes) ``truth.json``."""
    cfg = cfg or BenchConfig()
    rng = np.random.default_rng(cfg.seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stl_path = out_dir / "stl" / "model.stl"
    write_stl(mesh, stl_path)
    sensor = make_sensor(cfg)
    table_tex = _table_texture(rng)

    lo, hi = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
    radius_obj = 0.5 * float(np.linalg.norm(hi - lo))
    pts_s, fid_s, bary_s = _sample_surface(mesh, 40000, rng)
    tex_w = _texture_gradient_weights(mesh, fid_s, bary_s)

    truth: dict[str, Any] = {
        "name": name,
        "config": asdict(cfg),
        "stl_path": str(stl_path),
        "stl_diag_mm": 2 * radius_obj,
        "sensor": sensor,
        "poses": [],
    }
    joint_cams: list[dict[str, Any]] = []
    joint_tie_stl: list[np.ndarray] = []
    S_joint = _random_internal_frame(rng)
    tie_noise = cfg.tie_noise_mm

    for k in range(cfg.n_poses):
        pid = f"pose_{k + 1}"
        pdir = out_dir / pid
        (pdir / "photos").mkdir(parents=True, exist_ok=True)
        (pdir / "masks").mkdir(parents=True, exist_ok=True)
        P = pose_placement(mesh.vertices, k, rng)
        verts_w = apply_T(P, mesh.vertices)
        mesh_w = TexturedMesh(verts_w, mesh.faces, mesh.uv, mesh.texture)
        target = np.array([0.0, 0.0, 0.5 * (verts_w[:, 2].max())])
        rc = MeshRaycaster()
        obj_gid = rc.add_mesh(verts_w, mesh.faces)
        ext = 4.0 * radius_obj
        rc.add_mesh(
            np.array([[-ext, -ext, -0.02], [ext, -ext, -0.02], [ext, ext, -0.02], [-ext, ext, -0.02]]),
            np.array([[0, 1, 2], [0, 2, 3]]),
        )
        cams = ring_cameras(cfg, target, radius_obj, sensor, rng)
        gain = float(rng.uniform(*cfg.exposure_gain_range)) if k > 0 else 1.0
        wb = np.ones(3) + (rng.uniform(-cfg.wb_jitter, cfg.wb_jitter, size=3) if k > 0 else 0.0)
        gain_rgb = gain * wb / np.mean(wb)

        S = _random_internal_frame(rng)
        T_gt = np.linalg.inv(P) @ np.linalg.inv(S)  # internal -> world -> STL
        bad_idx = sorted(rng.choice(len(cams), size=min(cfg.n_bad_cameras, len(cams)), replace=False).tolist()) if cfg.n_bad_cameras > 0 else []

        drift = np.eye(4)
        if k > 0 and (cfg.joint_pose_drift_deg > 0 or cfg.joint_pose_drift_mm > 0):
            c0 = 0.5 * (lo + hi)
            Rd = rot_axis(rng.normal(size=3), cfg.joint_pose_drift_deg)
            td = rng.normal(size=3)
            td = td / np.linalg.norm(td) * cfg.joint_pose_drift_mm
            drift = similarity(Rd, c0 - Rd @ c0 + td)  # in STL frame, applied to this pose's cameras

        cam_entries = []
        for ci, M in enumerate(cams):
            label = f"{pid}_c{ci:03d}"
            img8, mask = render_view(rc, obj_gid, mesh_w, M, sensor, table_tex, ext, radius_obj, gain_rgb, cfg, rng)
            ph = pdir / "photos" / f"{label}.jpg"
            mk = pdir / "masks" / f"{label}.png"
            Image.fromarray(img8).save(ph, quality=cfg.jpeg_quality)
            Image.fromarray((mask * 255).astype(np.uint8)).save(mk)
            M_est = _perturb_c2w(M, cfg.bad_camera_rot_deg, rng) if ci in bad_idx else M
            cam_entries.append(
                {
                    "key": ci,
                    "label": label,
                    "enabled": True,
                    "aligned": True,
                    "sensor_key": 0,
                    "photo_path": str(ph.resolve()),
                    "mask_path": str(mk.resolve()),
                    "transform_c2w": camera_c2w_to_internal(M_est, S).ravel().tolist(),
                }
            )
            M_stl = np.linalg.inv(P) @ M_est
            M_stl_drift = drift @ M_stl
            M_stl_drift[:3, :3] /= np.cbrt(np.linalg.det(M_stl_drift[:3, :3]))
            joint_cams.append(dict(cam_entries[-1], key=len(joint_cams), transform_c2w=camera_c2w_to_internal(M_stl_drift, S_joint).ravel().tolist()))

        # Tie points: textured surface samples seen by >= 3 cameras of this pose.
        pw = apply_T(P, pts_s)
        nview = _count_views(rc, pw, cams, sensor, tol=0.002 * radius_obj)
        cand = np.where(nview >= 3)[0]
        wts = tex_w[cand] + 0.05 * float(np.median(tex_w) + 1e-6)
        n_tp = min(cfg.tie_points, len(cand))
        pick = rng.choice(cand, size=n_tp, replace=False, p=wts / wts.sum()) if n_tp > 0 else cand
        tp_stl = pts_s[pick] + rng.normal(scale=tie_noise, size=(len(pick), 3))
        n_out = int(cfg.tie_outlier_frac * len(pick))
        if n_out:
            tp_stl[:n_out] = lo + (hi - lo) * rng.uniform(-0.25, 1.25, size=(n_out, 3))
        joint_tie_stl.append(apply_T(drift, tp_stl) if k > 0 else tp_stl)
        _write_ply(pdir / "tie_points.ply", apply_T(S @ P, tp_stl))
        payload = {"metashape_version": "virtual-bench", "sensors": {"0": sensor}, "cameras": cam_entries}
        (pdir / "cameras.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
        np.save(pdir / "T_ms_to_stl_gt.npy", T_gt)
        truth["poses"].append(
            {
                "pose_id": pid,
                "dir": str(pdir),
                "placement_stl_to_world": P.tolist(),
                "internal_from_world": S.tolist(),
                "T_ms_to_stl_gt": T_gt.tolist(),
                "exposure_gain": gain,
                "wb_rgb": (wb / np.mean(wb)).tolist(),
                "bad_cameras": [cam_entries[i]["label"] for i in bad_idx],
                "joint_drift_stl": drift.tolist(),
                "n_cameras": len(cams),
                "n_tie_points": int(len(pick)),
            }
        )
        if logger:
            logger.info("bench %s %s: %d cams, %d tie pts, gain %.3f", name, pid, len(cams), len(pick), gain)

    jdir = out_dir / "joint"
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / "cameras.json").write_text(
        json.dumps({"metashape_version": "virtual-bench", "sensors": {"0": sensor}, "cameras": joint_cams}, indent=1), encoding="utf-8"
    )
    _write_ply(jdir / "tie_points.ply", apply_T(S_joint, np.concatenate(joint_tie_stl)))
    T_joint = np.linalg.inv(S_joint)
    np.save(jdir / "T_ms_to_stl_gt.npy", T_joint)
    truth["joint"] = {"dir": str(jdir), "T_ms_to_stl_gt": T_joint.tolist()}
    (out_dir / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    return truth


# --------------------------------------------------------------------------- error measures


def pose_error(T_est: np.ndarray, T_gt: np.ndarray, pts_stl: np.ndarray) -> dict[str, float]:
    """Difference between two MS->STL similarities, expressed on the STL surface (mm) + angle/scale."""
    D = np.asarray(T_est, dtype=np.float64) @ np.linalg.inv(np.asarray(T_gt, dtype=np.float64))  # STL -> STL
    A = D[:3, :3]
    s = float(np.cbrt(abs(np.linalg.det(A))))
    R = A / s
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    ang = math.degrees(math.acos(float(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    disp = np.linalg.norm(apply_T(D, pts_stl) - pts_stl, axis=1)
    return {
        "rot_deg": ang,
        "scale_err_pct": 100.0 * (s - 1.0),
        "surface_mean_mm": float(disp.mean()),
        "surface_max_mm": float(disp.max()),
    }


def perturb_similarity(T: np.ndarray, rot_deg: float, trans_mm: float, scale_pct: float, centre: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Left-compose a known STL-space error (rotation about ``centre``, translation, scale)."""
    R = rot_axis(rng.normal(size=3), rot_deg)
    t = rng.normal(size=3)
    t = t / np.linalg.norm(t) * trans_mm
    s = 1.0 + scale_pct / 100.0
    E = similarity(s * R, centre - s * R @ centre + t)
    return E @ np.asarray(T, dtype=np.float64)


# --------------------------------------------------------------------------- CLI

# Per-object overrides (thin plate: only 2 faces matter).
OBJECT_OVERRIDES: dict[str, dict[str, Any]] = {"Ecoforms_Plant_Plate_S11Turquoise": {"n_poses": 2}}


def _cli(argv: list[str] | None = None) -> int:
    import argparse
    import time

    ap = argparse.ArgumentParser(description="Render virtual-bench cases from GSO object folders")
    ap.add_argument("gso_root", type=Path)
    ap.add_argument("out_root", type=Path)
    ap.add_argument("--objects", nargs="*", default=None, help="Folder names (default: all with meshes/model.obj)")
    ap.add_argument("--cams-per-ring", type=int, default=10)
    ap.add_argument("--poses", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log = logging.getLogger("bench")
    names = a.objects or sorted(p.parent.parent.name for p in a.gso_root.glob("*/meshes/model.obj"))
    for i, name in enumerate(names):
        case = a.out_root / name
        if (case / "truth.json").is_file() and not a.force:
            log.info("skip %s (exists)", name)
            continue
        cfg = BenchConfig(cams_per_ring=a.cams_per_ring, n_poses=a.poses, seed=a.seed + i)
        for k, v in OBJECT_OVERRIDES.get(name, {}).items():
            setattr(cfg, k, v)
        t0 = time.time()
        build_bench_case(load_gso_object(a.gso_root / name), case, cfg, name=name, logger=log)
        log.info("built %s in %.0fs", name, time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
