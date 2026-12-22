import numpy as np

from core.rigid_unseen_fix import faces_from_samples, face_normals, fix_unseen_texels


def _slab(th=2.0):
    """A 40x20 mm strap, top face (z=+th/2, normal +z) on the left half of a 64x64 page, bottom face
    (z=-th/2, normal -z) on the right half; UV x of the bottom mirrors the top's."""
    V = np.array([
        [0, 0, th / 2], [40, 0, th / 2], [40, 20, th / 2], [0, 20, th / 2],
        [0, 0, -th / 2], [40, 0, -th / 2], [40, 20, -th / 2], [0, 20, -th / 2],
    ], float)
    fv = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]])
    uvv = {0: (0.02, 0.02), 1: (0.48, 0.02), 2: (0.48, 0.98), 3: (0.02, 0.98),
           4: (0.52, 0.02), 5: (0.98, 0.02), 6: (0.98, 0.98), 7: (0.52, 0.98)}
    uv = np.array([[uvv[i] for i in f] for f in fv], float)
    return {"V": V, "fv": fv, "uv": uv, "pages": np.zeros(4, np.int64), "centers": V[fv].mean(1)}


def test_strap_underside_takes_topside_pattern_through_thickness():
    m = _slab()
    img = np.zeros((64, 64, 3), np.uint8)
    # Top texture: vertical stripes whose colour encodes position along the strap (u).
    for x in range(32):
        img[:, x] = (8 * x % 256, 100, 50)
    trusted = np.array([True, True, False, False])
    rep = fix_unseen_texels(m, [img], trusted, mirror_max_mm=5)
    assert rep["texels_through_thickness_pct"] > 90
    right = img[4:60, 36:60]
    assert right[..., 1].mean() > 90  # no longer black
    # Texel above the same strap point: bottom u=0.52..0.98 runs x 0..40 like the top.
    assert abs(int(img[32, 40, 0]) - int(img[32, 40 - 32, 0])) < 40


def test_faces_from_samples_picks_same_side_on_thin_strap():
    m = _slab(th=1.0)
    fn = face_normals(m["V"], m["fv"])
    pts = np.array([[20, 10, 0.5], [20, 10, -0.5]])
    nrm = np.array([[0, 0, 1.0], [0, 0, -1.0]])
    vals, sign = faces_from_samples(m["centers"], fn, pts, nrm, np.array([True, False]), k=2, default=False)
    assert sign == 1
    assert vals.tolist() == [True, True, False, False]
