import json

import numpy as np
from PIL import Image

from core.thin_pattern_sync import PlaneGrid, closeup_texture_cameras
from core.thin_relief_sync import fit_relief_offset, thickness_map

RES = 4.0


def _motif(X, Y):
    """Hem along the edge and an asymmetric motif in one corner (mm)."""
    m = ((np.abs(X) > 53) | (np.abs(Y) > 43)).astype(float)
    m[(X > 15) & (X < 35) & (Y > 10) & (Y < 16)] = 1.0
    m[(X > 24) & (X < 29) & (Y > 0) & (Y < 28)] = 1.0
    m[(X > 10) & (X < 14) & (Y > -4) & (Y < 6)] = 1.0
    return m


def _grid():
    gx, gy = np.arange(-65, 65, 1 / RES), np.arange(-55, 55, 1 / RES)
    return np.meshgrid(gx, gy)


def test_photo_is_moved_onto_the_relief_and_outline_stays():
    X, Y = _grid()
    ok = (np.abs(X) <= 60) & (np.abs(Y) <= 50)
    rng = np.random.default_rng(0)
    relief = 0.5 + 0.2 * _motif(X, Y) + rng.normal(0, 0.01, X.shape)
    photo = 120 + 50 * _motif(X / 1.02 - 0.8, Y / 1.02 + 0.5) + rng.normal(0, 3, X.shape)  # drawn 2 % larger and moved
    off, info = fit_relief_offset(relief * ok, photo * ok, ok, RES)
    assert info["applied"] and info["motif_before_mm"] > 0.8 and info["motif_after_mm"] <= 0.3, info
    i = int((12 + 55) * RES), int((26 + 65) * RES)
    want = np.array([(26 + 0.8) * 1.02 - 26, (12 - 0.5) * 1.02 - 12])
    assert np.abs(off[i] - want).max() < 0.35
    assert np.abs(off[~ok]).max() == 0


def test_no_common_pattern_is_rejected():
    X, Y = _grid()
    ok = (np.abs(X) <= 60) & (np.abs(Y) <= 50)
    rng = np.random.default_rng(1)
    off, info = fit_relief_offset(0.5 + rng.normal(0, 0.05, X.shape), 120 + rng.normal(0, 9, X.shape), ok, RES)
    assert off is None and not info["applied"]


def test_thickness_map_cancels_folds():
    g = np.arange(-30, 30.1, 0.5)
    X, Y = np.meshgrid(g, g, indexing="ij")
    n = len(g)
    fold = 2.0 * np.sin(X / 5)
    t = 0.5 + 0.3 * ((np.abs(X - 10) < 4) & (np.abs(Y) < 4))
    V = np.vstack([np.c_[X.ravel(), Y.ravel(), (fold + s * t / 2).ravel()] for s in (1, -1)])
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    top = np.vstack([np.c_[a, a + n, a + n + 1], np.c_[a, a + n + 1, a + 1]])
    grid = PlaneGrid(V, np.array([0, 0, 1.0]), res_px_per_mm=2.0)
    D, ok = thickness_map(V, np.vstack([top, top[:, ::-1] + n * n]), grid)
    uv = grid.to_uv(np.array([[10.0, 0, 0], [-10.0, 10, 0]]))
    iy, ix = ((uv[:, 1] - grid.lo[1]) * 2).astype(int), ((uv[:, 0] - grid.lo[0]) * 2).astype(int)
    assert ok[iy, ix].all() and np.allclose(D[iy, ix], [0.8, 0.5], atol=0.06)


def test_closeup_is_picked_and_blurred_one_is_not(tmp_path):
    g = np.arange(-60, 60.1, 1.0)
    X, Y = np.meshgrid(g, g)
    pts = np.vstack([np.c_[X.ravel(), Y.ravel(), np.full(X.size, s * 0.25)] for s in (1, -1)])
    rng = np.random.default_rng(0)
    pat = rng.integers(60, 200, (600, 600)).astype(float)  # 0.2 mm cells over 120 mm
    sensor = {"width": 1000, "height": 1000, "f": 2000.0, "cx": 0.0, "cy": 0.0}

    def cam(label, dist, blur):
        yy, xx = np.mgrid[0:1000, 0:1000]
        x, y = (xx - 500) * dist / 2000.0, -(yy - 500) * dist / 2000.0
        img = np.full((1000, 1000), 10.0)
        on = (abs(x) < 60) & (abs(y) < 60)
        img[on] = pat[((y[on] + 60) * 5).astype(int), ((x[on] + 60) * 5).astype(int)]
        from scipy.ndimage import gaussian_filter
        p = tmp_path / f"{label}.png"
        Image.fromarray(gaussian_filter(img, blur).astype(np.uint8)).save(p)
        c2w = [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, dist, 0, 0, 0, 1]
        return {"label": label, "enabled": True, "aligned": True, "sensor_key": 0, "photo_path": str(p), "transform_c2w": c2w}

    cj = tmp_path / "c.json"
    cj.write_text(json.dumps({"sensors": {"0": sensor}, "cameras": [cam("full", 300.0, 0.5), cam("near", 120.0, 0.5), cam("soft", 120.0, 9.0)]}))
    got = closeup_texture_cameras(pts, cj, np.eye(4), np.array([0, 0, 1.0]), ["full"])
    assert [c["label"] for c in got] == ["near"]
