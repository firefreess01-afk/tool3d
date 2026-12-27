"""core/photo_focus.py: blurred areas are masked per photo, exposure differences are evened out."""

import json

import numpy as np
from PIL import Image
from scipy import ndimage

from core.photo_focus import blurred_blocks, photo_gains, prepare_texture_photos, white_background


def test_blurred_half_is_found_and_best_view_stays():
    rng = np.random.default_rng(0)
    cells = [np.arange(200).reshape(10, 20) for _ in range(6)]
    sharp = [np.full((10, 20), 5.0) + rng.normal(0, 0.3, (10, 20)) for _ in range(6)]
    sharp[0][:, :10] = 1.5  # left half out of focus in photo 0
    bad = blurred_blocks(sharp, cells)
    assert bad[0][:, :8].all() and not bad[0][:, 12:].any()
    assert not any(b.any() for b in bad[1:])


def test_plain_surface_and_few_views_are_not_judged():
    cells = [np.zeros((6, 6), int) for _ in range(6)]
    assert not any(b.any() for b in blurred_blocks([np.full((6, 6), 0.4 if i else 0.1) for i in range(6)], cells))
    assert not any(b.any() for b in blurred_blocks([np.full((6, 6), 5.0), np.full((6, 6), 1.0)], cells[:2]))


def test_gains_undo_exposure_and_limit_tint():
    rng = np.random.default_rng(1)
    base = rng.uniform(40, 120, (15, 20, 3))
    cells = [np.arange(300).reshape(15, 20)] * 5
    true = np.array([0.8, 1.0, 1.25, 1.0, 1.0])
    colour = [base * g for g in true]
    colour[3] = base * np.array([1.2, 1.0, 1.0])
    gain, wb, info = photo_gains(colour, cells, [np.ones((15, 20), bool)] * 5)
    assert np.allclose((gain * true)[[0, 1, 2, 4]], (gain * true)[1], rtol=0.02)
    assert wb.min() >= 0.96 and wb.max() <= 1.04 and wb[3, 0] < 0.99
    assert info["spread_after"] < info["spread_before"]


def test_white_background_ignores_warm_strips():
    a = np.full((60, 60, 3), (150, 110, 60), np.uint8)
    a[20:26, 20:26] = 220
    w = white_background(a, np.ones((60, 60), bool))
    assert w[22, 22] and not w[40, 40] and w.mean() < 0.1


def test_prepare_texture_photos_end_to_end(tmp_path):
    """A textured plate seen by 6 cameras; one photo has a blurred half and one is darker."""
    import trimesh

    stl = tmp_path / "plate.stl"
    trimesh.creation.box(extents=(100, 70, 4)).export(stl)
    rng = np.random.default_rng(2)
    W, H, f = 1500, 1000, 1500.0
    tex = ndimage.gaussian_filter(rng.uniform(0, 255, (H, W)), 1.2)
    tex = np.clip(110 + (tex - tex.mean()) * 1.2, 20, 200)
    photos, masks, wd = tmp_path / "jpg", tmp_path / "masks_eroded", tmp_path / "pose_1"
    for d in (photos, masks, wd):
        d.mkdir()
    # Camera 120 mm above the top face looking down: 100 mm = 1250 px wide.
    c2w = [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 122, 0, 0, 0, 1]
    m = np.zeros((H, W), np.uint8)
    m[70:930, 130:1370] = 255
    cams = []
    for i in range(6):
        im = tex.copy()
        if i == 0:
            im[:, : W // 2] = ndimage.gaussian_filter(tex, 5)[:, : W // 2]
        if i == 1:
            im = im * 0.75
        rgb = np.where(m[..., None] > 0, im[..., None] * np.array([1.0, 0.8, 0.6]), 235).astype(np.uint8)
        Image.fromarray(rgb).save(photos / f"P{i}.png")
        Image.fromarray(m).save(masks / f"P{i}_mask.png")
        cams.append({"label": f"P{i}", "photo_path": str(photos / f"P{i}.png"), "sensor_key": 0, "transform_c2w": c2w})
    (wd / "cameras.json").write_text(json.dumps({"sensors": {"0": {"width": W, "height": H, "f": f}}, "cameras": cams}))
    np.save(wd / "T.npy", np.eye(4))
    pr = {"pose_id": "pose_1", "work_dir": wd, "cameras_json": wd / "cameras.json", "T_ms_to_stl_path": wd / "T.npy", "eroded_masks_dir": masks}
    info = prepare_texture_photos([pr], stl, focus=True, even=True, workers=2)
    assert info["applied"] and set(info["blurred_share"]) == {"P0"}
    out = np.asarray(Image.open(pr["texture_masks_dir"] / "P0_mask.png")) > 0
    assert out[200:800, 200:650].mean() < 0.05 and out[200:800, 850:1300].mean() > 0.95
    assert (np.asarray(Image.open(pr["texture_masks_dir"] / "P3_mask.png")) == m).all()
    fixed = [v for k, v in pr["photo_map"].items() if k.endswith("P1.png")]
    assert fixed and abs(np.asarray(Image.open(fixed[0]))[300:700, 400:1100].mean() / np.asarray(Image.open(photos / "P3.png"))[300:700, 400:1100].mean() - 1) < 0.03


def test_unpainted_gap_becomes_soft_shadow():
    from core.texture_retouch import shade_empty_gaps

    a = np.full((120, 120, 3), (110, 80, 60), np.uint8)
    a[40:70, 50:80] = 0
    out, hole = shade_empty_gaps(a)
    assert (out[~hole] == a[~hole]).all() and out.min() > 15
    assert np.abs(out[55, 65].astype(int) - (40, 29, 21)).max() <= 2
    assert out[55, 48, 0] > 80  # no hard edge
