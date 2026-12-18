import numpy as np

from core.photo_consistency import detail_correlation, yaw180_transform


def test_yaw180_transform_rotates_about_axis_through_center():
    Y = yaw180_transform(np.array([0.0, 0.0, 2.0]), np.array([10.0, 0.0, 0.0]))
    p = np.array([12.0, 1.0, 5.0, 1.0])
    q = Y @ p
    assert np.allclose(q[:3], [8.0, -1.0, 5.0])
    assert np.allclose(Y @ Y, np.eye(4))


def test_detail_correlation_prefers_matching_side_pattern():
    rng = np.random.default_rng(0)
    # Points on the 4 side walls of a box (normals horizontal), z vertical
    n = 6000
    side = rng.integers(0, 4, n)
    t = rng.uniform(-1, 1, n)
    z = rng.uniform(-1, 1, n)
    nrm = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], float)[side]
    pts = nrm * 1.0 + np.stack([np.where(side < 2, 0, t), np.where(side < 2, t, 0), z], 1)
    # A "stencil" pattern only on the +x wall
    lum = 200.0 + 40.0 * ((side == 0) & (np.sin(8 * t) * np.sin(8 * z) > 0.3))
    col = np.repeat(lum[:, None], 3, 1)
    seen = np.ones(n, bool)
    same = detail_correlation(pts, nrm, col, seen, col, seen, np.array([0, 0, 1.0]), k=15)
    # The other pose sees the stencil on the -x wall instead (rotated 180 deg)
    lum_rot = 200.0 + 40.0 * ((side == 1) & (np.sin(-8 * t) * np.sin(8 * z) > 0.3))
    rot = detail_correlation(pts, nrm, col, seen, np.repeat(lum_rot[:, None], 3, 1), seen, np.array([0, 0, 1.0]), k=15)
    assert same["detail_corr"] > 0.9
    assert rot["detail_corr"] < same["detail_corr"] - 0.5
