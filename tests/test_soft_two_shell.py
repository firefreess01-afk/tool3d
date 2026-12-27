"""No-scan pillow: two photo sheets -> one closed mesh (core/soft_two_shell.py). Synthetic sheets, no Metashape."""
import numpy as np

from core.soft_two_shell import Sheet, bend_back_sheet, longest_edge, stitch

L, W, FL = 200.0, 140.0, 25.0  # outer size and flange width, mm


def _sheet(dome: float, droop: float, mirror: bool, step: float = 2.0) -> Sheet:
    """Pillow side seen from above: dome inside the seam, flange hanging by `droop` degrees outside it."""
    s = Sheet.__new__(Sheet)
    s.step = step
    s.x, s.y = np.arange(-120, 120, step), np.arange(-90, 90, step)
    s.gx, s.gy = np.meshgrid(s.x, s.y)
    c, sn = np.cos(np.radians(droop)), np.sin(np.radians(droop))
    ix, iy = L / 2 - FL, W / 2 - FL
    gx = -s.gx if mirror else s.gx
    notch = 5.0 * np.exp(-(((gx - 40) / 10) ** 2))  # one dent in the long edge: tells 0 from 180 deg
    out = np.maximum(np.abs(s.gx) - ix, np.abs(s.gy) - iy)
    top = s.gy > 0
    s.inside = (np.abs(s.gx) < ix + FL * c) & (np.abs(s.gy) < iy + FL * c - np.where(top, notch, 0))
    dome_z = dome * np.clip(1 - (s.gx / ix) ** 2, 0, 1) ** 0.5 * np.clip(1 - (s.gy / iy) ** 2, 0, 1) ** 0.5
    s.z = np.where(out > 0, -out * sn / c, dome_z)
    s.have, s.views_used = s.inside.copy(), 8
    ring = np.abs(out) <= step / 2
    s.seam = np.c_[s.gx[ring], s.gy[ring], s.z[ring]]
    return s


def test_two_sheets_close_into_one_pillow():
    front, back = _sheet(30, 15, False), _sheet(25, 15, False)
    # Flipping about X mirrors Y: the dent of the back sheet must sit on the other long side
    back.inside, back.z = back.inside[::-1], back.z[::-1]
    v, f, rep = bend_back_sheet(front, back)
    assert rep["outline_mm"] < 2 and rep["openwork_mm"] < 3.5  # 2 mm grid
    m = stitch(front, v, f)
    assert m.is_watertight
    assert abs(m.extents[0] - (L - 2 * FL * (1 - np.cos(np.radians(15))))) < 5
    # belly below, dome above: about dome + dome thick in the middle, one cloth thick at the flange
    mid = np.hypot(m.vertices[:, 0], m.vertices[:, 1]) < 6
    assert 45 < np.ptp(m.vertices[mid, 2]) < 62
    rim = (np.abs(m.vertices[:, 0]) > L / 2 - 14) & (np.abs(m.vertices[:, 1]) < 5) & (m.vertices[:, 0] > 0)
    x = np.round(m.vertices[rim, 0], 3)
    thick = [np.ptp(m.vertices[rim][x == k, 2]) for k in np.unique(x)]
    assert np.median(thick) < 6


def test_flange_is_outside_the_ring_and_longest_edge():
    s = _sheet(30, 0, False)
    assert s.flange(np.array([[95.0, 0, 0], [0, 0, 0], [0, 64.0, 0]])).tolist() == [True, False, True]
    assert abs(longest_edge(s) - L) < 5
    s.seam = None
    assert s.flange(np.zeros((1, 3))) is None
