import numpy as np

from core.texture_detail_transfer import face_correspondence
from core.texture_retouch import detect_marks, fill_marks, grow_region, neutralize_paint_tint


def _metal(h=200, w=300, seed=0):
    rng = np.random.default_rng(seed)
    base = 170 + rng.normal(0, 6, (h, w, 1))
    return np.clip(np.repeat(base, 3, axis=2), 0, 255).astype(np.uint8)


def test_marker_stroke_detected_and_filled():
    img = _metal()
    img[90:100, 60:240] = 40  # thin dark marker stroke
    region = np.zeros(img.shape[:2], bool)
    region[60:130, 40:260] = True
    marks = detect_marks(img, region, stroke_px=12)
    assert marks[95, 150] and not marks[20, 20]
    out, n = fill_marks(img, marks, np.ones_like(marks) & ~marks)
    assert n >= 1
    assert abs(float(out[90:100, 60:240].mean()) - 170) < 15  # ink gone, metal level back


def test_big_dark_blob_is_not_a_stroke():
    img = _metal()
    img[40:160, 100:220] = 40  # large patina patch, much wider than a stroke
    region = np.ones(img.shape[:2], bool)
    marks = detect_marks(img, region, stroke_px=12)
    assert not marks[100, 160]  # blob centre kept


def test_paint_tint_neutralised():
    img = _metal()
    img[96:104, 100:200] = (200, 190, 120)  # faint yellow residue of a paint stroke
    region = np.zeros(img.shape[:2], bool)
    region[60:140, 80:220] = True
    out = neutralize_paint_tint(img, region, win=41)
    px = out[100, 150].astype(int)
    assert abs(px[0] - px[2]) < 30  # no longer yellow (R ~ B)


def test_grow_region_stays_on_same_side():
    # two parallel sheets 1 mm apart facing opposite ways (inside / outside wall)
    xs = np.arange(0, 20, 1.0)
    V, F = [], []
    for z, flip in ((0.0, False), (1.0, True)):
        off = len(V)
        for x in xs:
            for y in xs:
                V.append((x, y, z))
        n = len(xs)
        for i in range(n - 1):
            for j in range(n - 1):
                a, b, c, d = off + i * n + j, off + (i + 1) * n + j, off + i * n + j + 1, off + (i + 1) * n + j + 1
                F += [(a, b, c), (b, d, c)] if not flip else [(a, c, b), (b, c, d)]
    V, F = np.array(V, float), np.array(F)
    seed = np.zeros(len(F), bool)
    seed[0] = True
    grown = grow_region(V, F, seed, radius_mm=5.0)
    half = len(F) // 2
    assert grown[:half].sum() > 1 and grown[half:].sum() == 0


def test_face_correspondence_reordered():
    rng = np.random.default_rng(1)
    V = rng.normal(size=(60, 3))
    F = np.array([(i, i + 1, i + 2) for i in range(0, 57, 3)])
    perm = rng.permutation(len(F))
    corr = face_correspondence(V, F, V, F[perm])
    assert np.array_equal(perm[corr], np.arange(len(F)))
