"""Painted hemstitch holes beside the real ones are removed; aligned ones and closed cloth stay untouched."""
import numpy as np
from PIL import Image

from core.openwork_clean import clean_openwork_texture, painted_offset


def _sheet(tmp_path, shift_mm, holes=True):
    """200x100 mm two-sided cloth, 1 mm grid, a row of 2x2 mm holes every 4 mm; both sides show them `shift_mm` off."""
    nx, ny = 201, 101
    x, y = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float))
    cols = range(10, 190, 4)
    quads = [(i, j) for j in range(ny - 1) for i in range(nx - 1)
             if not (holes and j in (50, 51) and any(i in (c, c + 1) for c in cols))]
    lines, faces = [], []
    for z in (1.0, 0.0):
        lines += [f"v {a} {b} {z}" for a, b in zip(x.ravel(), y.ravel())]
    for k in range(2):  # top sheet uses the upper half of the page, bottom sheet the lower half
        lines += [f"vt {a / 200} {b / 200 + (0.5 if k == 0 else 0)}" for a, b in zip(x.ravel(), y.ravel())]
    for k in range(2):
        for i, j in quads:
            a, b, c, d = (1 + k * nx * ny + v for v in (j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i))
            for t in ((a, b, c), (a, c, d)):
                faces.append("f " + " ".join(f"{v}/{v}" for v in (t if k == 0 else t[::-1])))
    obj, tex = tmp_path / "a.obj", tmp_path / "a.png"
    obj.write_text("\n".join(lines + faces) + "\n")
    s = 5  # px per mm
    img = np.full((1000, 1000, 3), 200, np.uint8)
    for off in (0, 500):
        for c in cols:
            y0 = off + 500 - int((52 + shift_mm) * s)
            img[y0: y0 + 2 * s, c * s: (c + 2) * s] = 30
    Image.fromarray(img).save(tex)
    return obj, tex, img


def test_shifted_painted_holes_are_repainted(tmp_path):
    obj, tex, img = _sheet(tmp_path, 1.6)
    rep = clean_openwork_texture(obj, tex)
    out = np.asarray(Image.open(tex))
    assert rep["applied"] and rep["holes"] > 40
    dark = lambda a: int((a[..., 0] < 100).sum())
    # What is left lies inside the real holes, where no face shows it
    assert dark(out) < 0.35 * dark(img)
    assert (out[:200] == 200).all()


def test_aligned_holes_and_closed_cloth_are_left_alone(tmp_path):
    obj, tex, img = _sheet(tmp_path, 0.0)
    assert not clean_openwork_texture(obj, tex)["applied"]
    assert (np.asarray(Image.open(tex)) == img).all()
    obj, tex, img = _sheet(tmp_path, 1.6, holes=False)
    assert not clean_openwork_texture(obj, tex)["applied"]
    assert (np.asarray(Image.open(tex)) == img).all()


def test_painted_offset_measures_the_shift():
    h = np.array([[0.0, 0.0], [10.0, 0.0]])
    g = np.stack(np.meshgrid(np.arange(-3, 14, 0.1), np.arange(-3, 3, 0.1)), -1).reshape(-1, 2)
    dark = (np.linalg.norm(g[:, None] - (h + [0, 1.0]), axis=2).min(1) < 0.8).astype(float)
    assert abs(painted_offset(g, dark, h) - 1.0) < 0.1
