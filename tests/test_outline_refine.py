"""Full-res outline refinement of the 2-sided thin-sheet match (comb 7330 KL.1448)."""

import numpy as np
from scipy import ndimage

from core.outline_refine import _delta, refine_outline_similarity


def _comb(size=1024):
    m = np.zeros((size, size), bool)
    m[440:560, 150:880] = True  # spine 730 x 120 px
    for x in range(300, 860, 14):  # 40 teeth, 7 px wide, 7 px gaps, 90 px long
        m[560:650, x:x + 7] = True
    m[400:440, 150:230] = True  # tail fin: breaks the 180 deg symmetry
    return m


def _warp(mask, M):
    Mi = np.linalg.inv(M)
    M_rc = np.array([[Mi[1, 1], Mi[1, 0]], [Mi[0, 1], Mi[0, 0]]])
    off = np.array([Mi[1, 2], Mi[0, 2]])
    return ndimage.affine_transform(mask.astype(np.float32), M_rc, offset=off, order=0) > 0.5


def _teeth_iou(a, b):
    ta, tb = a[560:650], b[560:650]
    return (ta & tb).sum() / max((ta | tb).sum(), 1)


def test_refine_recovers_small_rotation_and_scale():
    a = _comb()
    c = (a.shape[0] - 1) * 0.5
    true = _delta(np.array([0.4, np.log(1.015), 3.0, -2.0]), c)  # b = A seen with a 0.4 deg / 1.5 % error
    b = _warp(a, true)
    M0 = np.eye(3)  # coarse match result: identity, i.e. off by `true`
    assert _teeth_iou(a, _warp(b, M0)) < 0.6
    M1, info = refine_outline_similarity(a, b, M0)
    assert info["applied"]
    assert info["chamfer_px_after"] < 0.5 * info["chamfer_px_before"]
    assert _teeth_iou(a, _warp(b, M1)) > 0.85
    assert np.allclose(M1 @ true, np.eye(3), atol=2e-3 * c)


def test_refine_keeps_exact_match():
    a = _comb()
    M1, info = refine_outline_similarity(a, a, np.eye(3))
    assert np.allclose(M1, np.eye(3), atol=0.05)
    assert info["chamfer_px_before"] < 0.05
