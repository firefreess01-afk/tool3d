import numpy as np

from core.photo_primary_fuse import icp_band_delta, region_faces


def test_region_faces_core_and_band():
    xs, ys = np.meshgrid(np.arange(100.0), np.arange(20.0))
    pts = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], 1)
    w = (pts[:, 0] >= 70).astype(float)
    centers = pts + 0.3
    core, band = region_faces(centers, pts, w, band_mm=10)
    x = centers[:, 0]
    assert core[x > 71].all() and not core[x < 69].any()
    assert band[(x > 61) & (x < 69)].all() and not band[x < 58].any() and not band[core].any()


def test_icp_band_delta_recovers_small_shift(tmp_path):
    import open3d as o3d

    box = o3d.geometry.TriangleMesh.create_box(100, 60, 40)
    box = box.subdivide_midpoint(3)
    o3d.io.write_triangle_mesh(str(tmp_path / "p.obj"), box)
    moved = o3d.geometry.TriangleMesh(box)
    moved.translate((0.8, -0.5, 0.3))
    o3d.io.write_triangle_mesh(str(tmp_path / "s.obj"), moved)
    band = np.asarray(moved.sample_points_uniformly(20000).points)
    D, info = icp_band_delta(tmp_path / "s.obj", tmp_path / "p.obj", band, n_points=40000)
    assert np.allclose(D[:3, 3], [-0.8, 0.5, -0.3], atol=0.15)
