"""Azimuth of round woven bodies from the relief under the tie points."""

from __future__ import annotations

import numpy as np

from core.axisym_refine import _rot_about
from core.axisym_tiepoints import refine_azimuth_by_tie_points

Z = np.array([0.0, 0.0, 1.0])


def _woven_bowl(n: int, seed: int, relief: float) -> tuple[np.ndarray, np.ndarray]:
    """Open bowl whose 60 strands vary in height, so only one azimuth fits all of them."""
    rng = np.random.default_rng(seed)
    a, h = rng.uniform(-np.pi, np.pi, n), rng.uniform(0.0, 120.0, n)
    amp = relief * (1.0 + 0.6 * np.sin(3 * a + 0.4) + 0.4 * np.cos(7 * a))

    def surf(a_, h_):
        r = 120.0 + 0.5 * h_ + amp * np.sin(60 * a_) * np.cos(h_ / 6.0)
        return np.column_stack([r * np.cos(a_), r * np.sin(a_), h_])

    e = 1e-4
    nrm = np.cross(surf(a + e, h) - surf(a - e, h), surf(a, h + 1e-2) - surf(a, h - 1e-2))
    return surf(a, h), nrm / np.linalg.norm(nrm, axis=1, keepdims=True)


def _tie_points(relief: float) -> np.ndarray:
    pts, _ = _woven_bowl(20000, 5, relief)
    return pts + np.random.default_rng(6).normal(0.0, 0.15, pts.shape)


def _angle(T: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))


def test_locks_the_strands_from_several_degrees_off():
    pts, nrm = _woven_bowl(100000, 1, 1.5)
    T, info = refine_azimuth_by_tie_points(pts, nrm, _tie_points(1.5), _rot_about(Z, np.zeros(3), 8.7))
    assert info["applied"], info
    assert abs(_angle(T)) < 0.15
    assert info["residual_after"] < 0.6 * info["residual_before"]


def test_keeps_a_right_angle_and_a_smooth_body():
    pts, nrm = _woven_bowl(100000, 1, 1.5)
    T, info = refine_azimuth_by_tie_points(pts, nrm, _tie_points(1.5), np.eye(4))
    assert not info["applied"] and np.allclose(T, np.eye(4))
    pts, nrm = _woven_bowl(100000, 1, 0.0)
    T0 = _rot_about(Z, np.zeros(3), 5.0)
    T, info = refine_azimuth_by_tie_points(pts, nrm, _tie_points(0.0), T0)
    assert not info["applied"] and np.allclose(T, T0)


def test_leaves_a_flat_box_alone():
    rng = np.random.default_rng(0)
    p = rng.uniform(-1, 1, (60000, 3)) * [100.0, 40.0, 20.0]
    p[:, 2] = 20.0 * np.sign(p[:, 2])
    T, info = refine_azimuth_by_tie_points(p, np.tile(Z, (len(p), 1)), p, np.eye(4))
    assert not info["applied"] and np.allclose(T, np.eye(4)), info
