import json

import numpy as np
import open3d as o3d

from core.stl_free_merge import build_synthetic_master_from_joint_mesh
from core.stl_free_orchestrator import _split_joint_cameras


def _cam(label, pos):
    M = np.eye(4)
    M[:3, 3] = pos
    return {"label": label, "aligned": True, "enabled": True, "transform_c2w": M.tolist()}


def test_joint_master_scales_and_orients_up_toward_pose1(tmp_path):
    box = o3d.geometry.TriangleMesh.create_box(3.0, 2.0, 1.0)
    box = box.subdivide_midpoint(4)
    box.translate((5.0, 5.0, 5.0))
    mesh_p = tmp_path / "joint.obj"
    o3d.io.write_triangle_mesh(str(mesh_p), box)
    c = np.array([6.5, 6.0, 5.5])
    cams = {"cameras": [_cam("a1", c + [0, -4, 0]), _cam("a2", c + [0.5, -4, 0.2]), _cam("b1", c + [0, 4, 0])]}
    cams_p = tmp_path / "cameras.json"
    cams_p.write_text(json.dumps(cams))

    m = build_synthetic_master_from_joint_mesh(mesh_p, cams_p, {"a1", "a2"}, tmp_path, target_size_mm=300.0)

    assert m["joint_alignment"] is True
    assert m["T_pose1_to_master_path"] != m["T_pose2_to_master_path"]
    T1 = np.load(m["T_pose1_to_master_path"])
    assert np.allclose(T1, np.load(m["T_pose2_to_master_path"]))
    out = o3d.io.read_triangle_mesh(m["synthetic_stl_path"])
    ext = np.ptp(np.asarray(out.vertices), axis=0)
    assert abs(ext.max() - 300.0) < 3.0
    # pose-1 cameras sit at -Y of the box in the MS frame -> that direction becomes +Z
    up = T1[:3, :3] @ np.array([0.0, -1.0, 0.0])
    assert up[2] / np.linalg.norm(up) > 0.95
    assert abs(np.linalg.det(T1[:3, :3])) > 0


def test_cap_small_holes_closes_small_but_not_large_openings():
    from core.stl_free_merge import cap_small_holes

    sph = o3d.geometry.TriangleMesh.create_sphere(radius=100.0, resolution=60)
    v = np.asarray(sph.vertices)
    t = np.asarray(sph.triangles)
    cen = v[t].mean(axis=1)
    small = np.linalg.norm(cen - [100.0, 0, 0], axis=1) < 12.0   # ~small hole
    large = cen[:, 2] < -60.0                                       # big open bottom
    sph.triangles = o3d.utility.Vector3iVector(t[~(small | large)])
    sph.remove_unreferenced_vertices()
    out, n = cap_small_holes(sph, max_perimeter=150.0)
    assert n == 1
    assert len(out.triangles) > len(sph.triangles)
    out2, n2 = cap_small_holes(sph, max_perimeter=2000.0)
    assert n2 == 2 and out2.is_watertight()


def test_split_joint_cameras(tmp_path):
    cams = {"chunk": 1, "cameras": [_cam("x1", [0, 0, 0]), _cam("x2", [1, 0, 0]), _cam("y1", [2, 0, 0])]}
    cams["cameras"][1]["aligned"] = False
    src = tmp_path / "c.json"
    src.write_text(json.dumps(cams))
    members = {"x1": "pose_1", "x2": "pose_1", "y1": "pose_2", "x3": "pose_1"}
    out = tmp_path / "p1" / "cameras.json"
    info = _split_joint_cameras(src, members, "pose_1", out)
    data = json.loads(out.read_text())
    assert [c["label"] for c in data["cameras"]] == ["x1", "x2"]
    assert data["chunk"] == 1
    assert info == {"total_photos": 3, "aligned_cameras": 1}


def test_deform_fuse_warps_bulged_pose2_onto_pose1(tmp_path):
    from core.stl_free_deform import fuse_two_poses_nonrigid

    sph = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=60)
    v = np.asarray(sph.vertices).copy()
    t = np.asarray(sph.triangles)

    def part(keep, verts):
        k = keep[t].all(1)
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(t[k]))
        m.remove_unreferenced_vertices()
        return m

    # pose 1 sees z > -0.6 ; pose 2 sees z < 0.5 and is bulged sideways (soft object flipped)
    m1 = part(v[:, 2] > -0.6, v)
    vb = v.copy()
    vb[:, :2] *= (1.0 + 0.03 * np.cos(np.clip(vb[:, 2], -1, 1) * np.pi / 2))[:, None]
    m2 = part(v[:, 2] < 0.5, vb)
    p1, p2 = tmp_path / "m1.ply", tmp_path / "m2.ply"
    o3d.io.write_triangle_mesh(str(p1), m1)
    o3d.io.write_triangle_mesh(str(p2), m2)
    cams = {"cameras": [_cam("a%d" % i, [0.3 * i, 0.2, 5.0]) for i in range(4)] + [_cam("b1", [0, 0, -5.0])]}
    cams_p = tmp_path / "cameras.json"
    cams_p.write_text(json.dumps(cams))

    m = fuse_two_poses_nonrigid(p1, p2, cams_p, {"a0", "a1", "a2", "a3"}, tmp_path / "out", poisson_depth=7)

    rep = m["warp_pct_of_diag"]
    assert m["warp_accepted"]
    assert rep["band_median_after"] < 0.5 * rep["band_median_before"]
    fused = o3d.io.read_triangle_mesh(m["fused_mesh_path"])
    assert len(fused.triangles) > 1000
    ext = np.ptp(np.asarray(fused.vertices), axis=0)
    assert np.all(np.abs(ext - 2.0) < 0.15)


def test_body_extent_ignores_thin_strap():
    from core.stl_free_merge import body_extent_without_thin_parts

    body = o3d.geometry.TriangleMesh.create_box(240.0, 150.0, 170.0)
    strap = o3d.geometry.TriangleMesh.create_box(4.0, 20.0, 130.0)
    strap.translate((118.0, 65.0, 170.0))  # handle sticking 130 mm up from the lid
    m = body + strap
    ext = body_extent_without_thin_parts(m, np.eye(3))
    assert ext is not None
    assert abs(ext[0] - 240.0) < 12.0
    assert abs(ext[2] - 170.0) < 12.0  # strap not counted in the height


def test_surface_snap_pulls_obj_onto_target_and_keeps_uv(tmp_path):
    from core.nonrigid_warp import read_obj_vertices_and_lines, snap_obj_to_surface

    src = o3d.geometry.TriangleMesh.create_sphere(1.0, resolution=40)
    tgt = o3d.geometry.TriangleMesh.create_sphere(1.01, resolution=80)
    tgt_p = tmp_path / "tgt.obj"
    o3d.io.write_triangle_mesh(str(tgt_p), tgt)
    v = np.asarray(src.vertices)
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v]
    lines += [f"vt {(i % 7) / 7:.4f} {(i % 5) / 5:.4f}" for i in range(len(v))]
    lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in np.asarray(src.triangles)]
    obj_p = tmp_path / "w.obj"
    obj_p.write_text("\n".join(lines) + "\n")

    m = snap_obj_to_surface(obj_p, tgt_p, max_dist_ratio=0.02)

    nv, _, nl = read_obj_vertices_and_lines(obj_p)
    r = np.linalg.norm(nv, axis=1)
    assert m["snap_valid_ratio"] > 0.95
    assert abs(np.median(r) - 1.01) < 0.002
    assert [ln.rstrip("\n") for ln in nl if ln.startswith(("vt", "f "))] == [ln for ln in lines if ln.startswith(("vt", "f "))]


def test_flatten_top_hanger_removes_thin_stub_keeps_body():
    from core.hanger_cleanup import flatten_top_hanger

    box = o3d.geometry.TriangleMesh.create_box(60.0, 40.0, 50.0).subdivide_midpoint(4)
    stub = o3d.geometry.TriangleMesh.create_cylinder(1.5, 10.0, resolution=12, split=6)
    stub.translate((30.0, 20.0, 55.0))
    m = box + stub
    v = np.asarray(m.vertices)
    nv, info = flatten_top_hanger(v, np.asarray(m.triangles), thin_mm=9.0, smooth_radius_mm=10.0)

    assert info["applied"] and info["stub_height_mm"] >= 8.0
    assert nv[:, 2].max() < 51.0
    far = np.linalg.norm(v[:, :2] - [30.0, 20.0], axis=1) > 25.0
    assert np.allclose(nv[far], v[far])
    nv2, info2 = flatten_top_hanger(np.asarray(box.vertices), np.asarray(box.triangles))
    assert not info2["applied"]
