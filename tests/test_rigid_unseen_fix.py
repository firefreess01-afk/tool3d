import numpy as np
from PIL import Image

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


def test_faces_left_black_by_metashape_take_the_nearest_painted_texture(tmp_path):
    from PIL import Image

    from core.rigid_unseen_fix import fill_unpainted

    m = _slab()
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, :32] = (120, 90, 40)
    Image.fromarray(img).save(tmp_path / "a.png")  # RGB: no alpha channel to tell the unpainted half by
    (tmp_path / "a.mtl").write_text("newmtl m\nmap_Kd a.png\n")
    o = ["mtllib a.mtl", "usemtl m"] + ["v %f %f %f" % tuple(v) for v in m["V"]] + ["vt %f %f" % tuple(t) for t in m["uv"].reshape(-1, 2)]
    o += ["f " + " ".join(f"{v + 1}/{3 * i + k + 1}" for k, v in enumerate(f)) for i, f in enumerate(m["fv"])]
    (tmp_path / "a.obj").write_text("\n".join(o))
    rep = fill_unpainted(tmp_path / "a.obj", tmp_path / "a.stl", [], {})
    assert rep["changed"] and rep["unpainted_faces"] == 2
    right = np.asarray(Image.open(tmp_path / "a.png"))[8:56, 40:56]
    assert (np.abs(right.astype(int) - (120, 90, 40)).max(axis=2) <= 2).mean() > 0.95
    assert not fill_unpainted(tmp_path / "a.obj", tmp_path / "a.stl", [], {})["changed"]
    # With an average-blended texture on the same UV, that one is used first.
    Image.fromarray(img).save(tmp_path / "a.png")
    for ext in ("obj", "mtl"):
        (tmp_path / f"b.{ext}").write_text((tmp_path / f"a.{ext}").read_text().replace("a.mtl", "b.mtl").replace("a.png", "b.png"))
    Image.fromarray(np.full((64, 64, 3), 200, np.uint8)).save(tmp_path / "b.png")
    rep = fill_unpainted(tmp_path / "a.obj", tmp_path / "a.stl", [], {}, average_obj=tmp_path / "b.obj")
    page = np.asarray(Image.open(tmp_path / "a.png"))
    assert rep["unpainted_after_average"] == 0
    assert page[32, 48].tolist() == [200] * 3 and page[32, 16].tolist() == [120, 90, 40]


def test_blended_in_colour_runs_smoothly_between_both_sides():
    from core.rigid_unseen_fix import blend_in_colour

    n = 30  # a flat strip: red at one end, blue at the other, the middle third to redo
    V = np.array([[x, y, 0.0] for x in range(n + 1) for y in (0, 1)])
    fv = np.array([f for x in range(n) for f in ([2 * x, 2 * x + 2, 2 * x + 3], [2 * x, 2 * x + 3, 2 * x + 1])])
    uv = V[fv][..., :2] / (n, 1)
    img = np.zeros((16, 300, 3), np.uint8)
    img[:, :150], img[:, 150:] = (200, 0, 0), (0, 0, 200)
    m = {"V": V, "fv": fv, "uv": uv, "pages": np.zeros(len(fv), int), "centers": V[fv].mean(1)}
    blend_in_colour(m, [img], (m["centers"][:, 0] > 10) & (m["centers"][:, 0] < 20))
    red = img[8, 100:200, 0].astype(int)
    assert red[2] > 170 and red[-3] < 30 and 70 < red[50] < 130
    assert np.diff(red).max() <= 3 and np.abs(np.diff(red)).max() < 40


def test_blended_in_colour_ignores_the_other_side_of_a_thin_strap():
    """Tin box 6787: the underside of the 2 mm handle was filled with the brighter colour of its top."""
    from core.rigid_unseen_fix import blend_in_colour

    n, V, fv = 30, [], []
    for z, flip in ((0.0, True), (2.0, False)):  # underside dark, top bright
        o = len(V)
        V += [[x, y, z] for x in range(n + 1) for y in (0, 4)]
        for x in range(n):
            a, b, c, d = o + 2 * x, o + 2 * x + 1, o + 2 * x + 2, o + 2 * x + 3
            fv += [[a, d, c], [a, b, d]] if flip else [[a, c, d], [a, d, b]]
    V, fv = np.array(V, float), np.array(fv)
    top = V[fv][..., 2].mean(1) > 1
    uv = np.stack([V[fv][..., 0] / n, V[fv][..., 1] / 8 + 0.5 * top[:, None]], -1)
    img = np.zeros((32, 300, 3), np.uint8)
    img[:16], img[16:] = 200, 20
    m = {"V": V, "fv": fv, "uv": uv, "pages": np.zeros(len(fv), int), "centers": V[fv].mean(1)}
    bad = ~top & (np.abs(m["centers"][:, 0] - 15) < 7)
    img[17:31, 90:210] = 255  # the streak
    plain, kept = img.copy(), img.copy()
    blend_in_colour(m, [plain], bad)
    blend_in_colour(m, [kept], bad, normal_mm=20.0)
    assert plain[24, 150, 0] > 100  # what went wrong
    assert kept[24, 150, 0] < 60 and (kept[:15] == 200).all()


def test_black_of_a_filled_page_is_left_alone_when_told_so(tmp_path):
    from core.rigid_unseen_fix import fill_unpainted

    m = _slab()
    Image.fromarray(np.zeros((64, 64, 3), np.uint8)).save(tmp_path / "a.png")
    (tmp_path / "a.mtl").write_text("newmtl m\nmap_Kd a.png\n")
    o = ["mtllib a.mtl", "usemtl m"] + ["v %f %f %f" % tuple(v) for v in m["V"]] + ["vt %f %f" % tuple(t) for t in m["uv"].reshape(-1, 2)]
    o += ["f " + " ".join(f"{v + 1}/{3 * i + k + 1}" for k, v in enumerate(f)) for i, f in enumerate(m["fv"])]
    (tmp_path / "a.obj").write_text("\n".join(o))
    rep = fill_unpainted(tmp_path / "a.obj", tmp_path / "a.stl", [], {}, black_is_unpainted=False)
    assert rep == {"unpainted_faces": 0, "changed": False}


def test_photo_only_build_runs_no_touch_up_by_default():
    from core.stl_free_rigid import _retouch_texture

    assert _retouch_texture("x.obj", "x.stl", "c.json", "T.npy", [], {}, None) == {}
