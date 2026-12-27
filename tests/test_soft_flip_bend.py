"""Flipped cloth: fold the flange of a scanned pillow onto its other-pose shape (core/cloth_arap.py, core/soft_flip_register.py)."""
import numpy as np
from scipy.spatial import cKDTree

from core.cloth_arap import ClothWarp
from core.nonrigid_warp import compute_vertex_visibility_weights
from core.soft_flip_register import fit_similarity, openwork_points


def _sheet(nx=60, ny=40, step=2.0):
    x, y = np.meshgrid(np.arange(nx) * step, np.arange(ny) * step, indexing="ij")
    v = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    i = np.arange(nx * ny).reshape(nx, ny)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return v, np.r_[np.c_[a, b, c], np.c_[a, c, d]]


def _fold(v, x0=80.0, deg=35.0):
    """The part beyond x0 hangs down by `deg`; lengths are kept."""
    out, a = v.copy(), np.radians(deg)
    t = np.clip(v[:, 0] - x0, 0, None)
    out[:, 0] = np.minimum(v[:, 0], x0) + t * np.cos(a)
    out[:, 2] -= t * np.sin(a)
    n = np.where((v[:, 0] > x0)[:, None], [np.sin(a), 0, np.cos(a)], [0, 0, 1.0])
    return out, n


def test_bend_follows_a_folded_flange_without_stretching():
    v, _ = _sheet()
    n = np.tile([0, 0, 1.0], (len(v), 1))
    target, tn = _fold(v)
    w = ClothWarp(v, n, np.ones(len(v), bool), node_spacing=6.0)
    w.solve(target, tn, 40.0, 4.0, 40)
    x = w.skin()
    assert np.linalg.norm(v - target, axis=1).max() > 20
    assert np.median(cKDTree(target).query(x)[0]) < 1.5  # on the surface (2 mm grid), may still slide along it
    # The photo outline (here: the two short edges) stops the sliding
    edge = np.where((v[:, 0] == 0) | (v[:, 0] == v[:, 0].max()))[0]
    for _ in range(4):
        w.solve(target, tn, 6.0, 4.0, 10, (x[edge], np.tile(np.eye(3), (len(edge), 1, 1)), target[edge]))
        x = w.skin()
    err = np.linalg.norm(x - target, axis=1)
    assert np.median(err) < 1.0 and np.percentile(err, 95) < 3.0
    assert w.stretch_p95() < 0.05


def test_fit_similarity_recovers_scale_with_outliers():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(60, 3))
    c, s = np.cos(0.7), np.sin(0.7)
    b = 2.5 * a @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + [3, 4, 5]
    b[:5] += 8.0
    T, _, keep = fit_similarity(a, b)
    assert abs(np.cbrt(np.linalg.det(T[:3, :3])) - 2.5) < 1e-3
    assert not keep[:5].any()


def test_occluded_and_downward_faces_are_not_seen():
    top, f = _sheet()
    low = top - [0, 0, 20.0]
    v, tri = np.r_[top, low], np.r_[f, f + len(top)]
    n = np.tile([0, 0, 1.0], (len(v), 1))
    cams = np.array([[60, 40, 400.0], [50, 45, 380.0]])
    free = compute_vertex_visibility_weights(v, n, cams)
    occ = compute_vertex_visibility_weights(v, n, cams, tri)
    assert free[len(top):].min() > 0.9  # old behaviour: counts through the upper sheet
    assert (occ[len(top):] < 0.1).mean() > 0.9 and occ[: len(top)].min() > 0.9
    down = compute_vertex_visibility_weights(top, -n[: len(top)], np.array([[60, 40, -400.0], [60, 40, 900.0], [60, 41, 900.0]]), f)
    assert down.max() == 0.0


def test_openwork_points_find_a_row_of_holes():
    v, f = _sheet(nx=140, ny=80, step=1.0)
    c = v[f].mean(1)
    hole = (np.abs(c[:, 1] - 40) < 1.0) & (c[:, 0] % 4 < 2) & (c[:, 0] > 10) & (c[:, 0] < 130)
    w = openwork_points(np.c_[v[:, :2], v[:, 2]], f[~hole], axis=2, min_holes=20)
    assert w is not None and len(w) >= 25 and np.abs(w[:, 1] - 40).max() < 1.5
    assert openwork_points(v, f, axis=2) is None
