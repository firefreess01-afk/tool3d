import numpy as np

from core.thin_edge_clean import clean_table_bleed

SIZE = 512
MM = 40.0  # square cloth
CLOTH, TABLE = np.array([180, 175, 160]), np.array([12, 12, 12])


def _sheet(n=80):
    """Front (left half of the atlas) and back (right half) of a flat square, plus the edge wall."""
    g = np.linspace(0, MM, n + 1)
    X, Y = np.meshgrid(g, g, indexing="ij")
    xy = np.c_[X.ravel(), Y.ravel()]
    k = len(xy)
    V = np.vstack([np.c_[xy, np.full(k, 0.25)], np.c_[xy, np.full(k, -0.25)]])
    uv = xy / MM * 0.45 + 0.02
    UV = np.vstack([uv, uv + [0.5, 0.0]])
    i = np.arange(n)
    a = (i[:, None] * (n + 1) + i[None, :]).ravel()
    b, c, d = a + n + 1, a + n + 2, a + 1
    F = np.vstack([np.c_[a, b, c], np.c_[a, c, d], np.c_[a, c, b] + k, np.c_[a, d, c] + k])
    return V, UV, F


def _px(x, y, back=False):
    u, v = x / MM * 0.45 + 0.02 + (0.5 if back else 0.0), y / MM * 0.45 + 0.02
    return int((1 - v) * SIZE), int(u * SIZE)


def _texture():
    tex = np.zeros((SIZE, SIZE, 3), np.uint8)
    tex[:] = CLOTH
    return tex


def _paint(tex, x0, x1, y0, y1, colour, back=False):
    r1, c0 = _px(x0, y0, back)
    r0, c1 = _px(x1, y1, back)
    tex[r0:r1 + 1, c0:c1 + 1] = colour


def test_table_strip_at_the_outline_is_repaired_and_motif_inside_kept():
    V, UV, F = _sheet()
    tex = _texture()
    _paint(tex, 0.0, 0.9, 10, 30, TABLE)  # bleed along one edge, front only
    _paint(tex, 5.0, 7.0, 15, 17, TABLE)  # black thread well inside
    before = tex.copy()
    out, info = clean_table_bleed(tex, V, UV, F, F, np.array([0, 0, 1.0]), TABLE)
    assert info["applied"] and info["front_repaired_texels"] > 0 and info["back_repaired_texels"] == 0
    assert np.array_equal(tex, before)  # input untouched
    assert np.abs(out[_px(0.4, 20)].astype(int) - CLOTH).max() <= 2
    assert np.array_equal(out[_px(6.0, 16)], TABLE)
    assert np.array_equal(out[_px(20, 20, back=True)], CLOTH)


def test_clean_edge_is_left_alone():
    V, UV, F = _sheet()
    out, info = clean_table_bleed(_texture(), V, UV, F, F, np.array([0, 0, 1.0]), TABLE)
    assert not info["applied"] and np.array_equal(out, _texture())


def test_dark_cloth_on_dark_table_is_left_alone():
    V, UV, F = _sheet()
    tex = _texture()
    tex[:] = (40, 40, 45)
    _paint(tex, 0.0, 0.9, 10, 30, TABLE)
    out, info = clean_table_bleed(tex, V, UV, F, F, np.array([0, 0, 1.0]), TABLE)
    assert not info["applied"] and np.array_equal(out, tex)
