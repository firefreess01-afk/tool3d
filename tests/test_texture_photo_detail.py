import numpy as np

from core.texture_photo_detail import _norm_blur, _raster_faces, _texel_positions


def test_texel_positions_follow_uv_triangle():
    # one triangle filling the lower-left half of the page, 3D = 10 x UV in mm
    V = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    F = np.array([[0, 1, 2]])
    VT = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    FT = np.array([[0, 1, 2]])
    fmap = _raster_faces(VT, FT, np.array([0]), 32)
    ys, xs, f, P = _texel_positions(V, F, VT, FT, fmap, 32)
    assert len(ys) > 400 and (f == 0).all()
    u, v = (xs + 0.5) / 32, 1 - (ys + 0.5) / 32
    inside = u + v < 0.97
    assert np.allclose(P[inside, 0], 10 * u[inside], atol=1e-6)
    assert np.allclose(P[inside, 1], 10 * v[inside], atol=1e-6)


def test_norm_blur_ignores_outside_mask():
    x = np.zeros((40, 40), np.float32)
    m = np.zeros((40, 40), np.float32)
    x[:, :20] = 100.0
    m[:, :20] = 1.0
    lp = _norm_blur(x, m, 4.0)
    assert np.allclose(lp[:, :20], 100.0, atol=1e-3)  # no darkening at the chart border
