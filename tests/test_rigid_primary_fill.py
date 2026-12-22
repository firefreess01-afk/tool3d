import numpy as np

from core.rigid_primary_fill import (
    fill_weights,
    match_colour,
    rasterize_weight,
    read_obj_uv_faces,
    resolve_primary_pose,
    two_band_blend,
)


def _grid(n=120, step=1.0):
    xs, ys = np.meshgrid(np.arange(n) * step, np.arange(n) * step)
    return np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)


def test_resolve_primary_pose_by_id_or_folder():
    prs = [{"pose_id": "pose_1"}, {"pose_id": "pose_2"}]
    dirs = {"pose_1": "C:/x/jpg/mat-day", "pose_2": "C:/x/jpg/mat-tren"}
    assert resolve_primary_pose("mat-tren", prs, dirs) == "pose_2"
    assert resolve_primary_pose("POSE_1", prs, dirs) == "pose_1"
    assert resolve_primary_pose("", prs, dirs) is None
    assert resolve_primary_pose("nope", prs, dirs) is None
    assert resolve_primary_pose("pose_1", prs[:1], dirs) is None  # one pose: nothing to fill


def test_fill_weights_only_where_primary_blind_with_outward_ramp():
    pts = _grid()
    x = pts[:, 0]
    blind = x >= 80  # e.g. the basket bottom: primary session never sees it
    q_p = np.where(blind, 0.0, 6.0)
    n_p = np.where(blind, 0, 20)
    q_s = np.full(len(pts), 6.0)
    n_s = np.full(len(pts), 20)
    w, st = fill_weights(pts, q_p, n_p, q_s, n_s, area_per_pt=1.0, feather_mm=8, smooth_mm=2.5, min_island_mm2=50)
    assert np.all(w[x >= 81] == 1.0)
    assert np.all(w[x <= 70] == 0.0)  # primary kept texel for texel away from the seam
    ring = (x > 72) & (x < 80)
    assert np.all((w[ring] > 0) & (w[ring] < 1))
    assert 30 < st["fill_area_pct"] < 36


def test_fill_weights_drops_small_islands_and_needs_good_fill():
    pts = _grid()
    x, y = pts[:, 0], pts[:, 1]
    speck = (np.abs(x - 30) < 3) & (np.abs(y - 30) < 3)  # ~36 mm2 crevice the primary misses
    q_p = np.where(speck, 0.0, 6.0)
    n_p = np.where(speck, 0, 20)
    w, _ = fill_weights(pts, q_p, n_p, np.full(len(pts), 6.0), np.full(len(pts), 20), 1.0,
                        smooth_mm=0, min_island_mm2=400)
    assert w.max() == 0.0
    # Region blind to the primary but also poorly seen by the fill session: keep the primary.
    blind = x >= 80
    w2, _ = fill_weights(pts, np.where(blind, 0.0, 6.0), np.where(blind, 0, 20),
                         np.full(len(pts), 1.0), np.full(len(pts), 1), 1.0, smooth_mm=0, min_island_mm2=50)
    assert w2.max() == 0.0


def test_rasterize_weight_paints_faces_and_gutters():
    # Two triangles on a 64x64 page: left half weight 0, right half weight 1.
    uv = np.array([
        [[0.05, 0.05], [0.45, 0.05], [0.25, 0.95]],
        [[0.55, 0.05], [0.95, 0.05], [0.75, 0.95]],
    ])
    for down in (1, 4):
        w = rasterize_weight(uv, np.array([0.0, 1.0]), (64, 64), down=down)
        assert w.shape == (64, 64)
        assert w[58, 16] == 0.0 and w[58, 48] == 1.0
        assert w[2, 62] == 1.0  # gutter texel follows the nearest island


def test_two_band_blend_keeps_sources_exact_and_no_double_pattern():
    rng = np.random.default_rng(1)
    prim = rng.integers(40, 200, (64, 64, 3)).astype(np.uint8)
    fill = rng.integers(40, 200, (64, 64, 3)).astype(np.uint8)
    w = np.zeros((64, 64), np.float32)
    w[:, 40:] = 1.0
    w[:, 30:40] = np.linspace(0, 1, 10)[None, :]
    out = two_band_blend(prim, fill, w)
    assert np.abs(out[:, :20].astype(int) - prim[:, :20]).max() <= 1
    assert np.abs(out[:, 50:].astype(int) - fill[:, 50:]).max() <= 1
    # In the ramp, detail comes from one source: high-pass of out matches one input's high-pass.
    from scipy.ndimage import gaussian_filter

    hp = lambda a: a.astype(np.float32) - gaussian_filter(a.astype(np.float32), (3.0, 3.0, 0))
    col = 37  # w > 0.5 -> fill detail
    assert np.abs(hp(out)[8:56, col] - hp(fill)[8:56, col]).mean() < np.abs(hp(out)[8:56, col] - hp(prim)[8:56, col]).mean()


def test_match_colour_moves_fill_stats_to_primary():
    rng = np.random.default_rng(2)
    ref = rng.normal(120, 20, (50, 50, 3)).clip(0, 255)
    src = (ref * 0.85).clip(0, 255)
    out, gains = match_colour(src, ref, np.ones((50, 50), bool))
    assert len(gains) == 3
    assert np.abs(out.mean() - ref.mean()) < 1.0
    assert np.allclose(gains, 1 / 0.85, atol=0.01)


def test_read_obj_uv_faces_two_pages(tmp_path):
    (tmp_path / "m.mtl").write_text(
        "newmtl a\nmap_Kd a.png\n\nnewmtl b\nmap_Kd b.png\n", encoding="utf-8"
    )
    (tmp_path / "m.obj").write_text(
        "mtllib m.mtl\n"
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"
        "vt 0 0\nvt 1 0\nvt 0 1\nvt 1 1\n"
        "vn 0 0 1\n"
        "usemtl a\nf 1/1/1 2/2/1 3/3/1\n"
        "usemtl b\nf 2/2/1 4/4/1 3/3/1\n",
        encoding="utf-8",
    )
    c, uv, pages, imgs = read_obj_uv_faces(tmp_path / "m.obj")
    assert pages.tolist() == [0, 1]
    assert [p.name for p in imgs] == ["a.png", "b.png"]
    assert np.allclose(c[0], [1 / 3, 1 / 3, 0])
    assert np.allclose(uv[1], [[1, 0], [1, 1], [0, 1]])


def test_fill_weights_keeps_main_blind_region_drops_minor_ones():
    pts = _grid(160)
    x, y = pts[:, 0], pts[:, 1]
    bottom = x >= 110  # big region the primary never faced
    strap = (np.abs(x - 40) < 6) & (np.abs(y - 40) < 6)  # 144 mm2 loose strap underside
    blind = bottom | strap
    w, st = fill_weights(pts, np.where(blind, 0.0, 6.0), np.where(blind, 0, 20),
                         np.full(len(pts), 6.0), np.full(len(pts), 20), 1.0, smooth_mm=0, min_island_mm2=50)
    assert w[strap].max() == 0.0
    assert np.all(w[x >= 111] == 1.0)
    assert st["fill_islands"] == 1
