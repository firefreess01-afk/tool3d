"""Shadow evening for the thin-sheet sharp texture pass (core/photo_shading.py)."""

import json

import numpy as np
from PIL import Image

from core.photo_shading import even_photo_shading, gain_fields

W, H, F = 600, 480, 600.0


def _scene(tmp_path, shades):
    """Flat 200 x 160 mm striped cloth seen from straight above by one camera per shading field."""
    yy, xx = np.mgrid[0:H, 0:W]
    cloth = (np.abs(xx - W / 2) < 200) & (np.abs(yy - H / 2) < 160)
    stripes = 170.0 + 20.0 * ((xx // 4) % 2)
    cams = []
    for i, shade in enumerate(shades):
        img = np.where(cloth, stripes * shade(xx / W), 8.0)
        p = tmp_path / f"P{i}.png"
        Image.fromarray(np.repeat(np.clip(img, 0, 255).astype(np.uint8)[..., None], 3, axis=2)).save(p)
        c2w = np.diag([1.0, -1.0, -1.0, 1.0])
        c2w[2, 3] = 300.0  # 2 px/mm on the cloth
        cams.append({"label": f"P{i}", "aligned": True, "enabled": True, "sensor_key": 0,
                     "photo_path": str(p), "transform_c2w": c2w.tolist()})
    cj = tmp_path / "cameras.json"
    cj.write_text(json.dumps({"sensors": {"0": {"f": F, "width": W, "height": H}}, "cameras": cams}), encoding="utf-8")
    gx, gy = np.meshgrid(np.linspace(-100, 100, 101), np.linspace(-80, 80, 81))
    return cj, np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)


def _inner(path):
    return np.asarray(Image.open(path).convert("L"), dtype=float)[120:360, 140:460]


def test_shadow_removed_threads_kept_original_untouched(tmp_path):
    flat, shadow = (lambda x: 1.0 + 0 * x), (lambda x: 0.75 + 0.25 * x)
    cj, verts = _scene(tmp_path, [flat, flat, flat, flat, shadow])
    before = (tmp_path / "P4.png").read_bytes()
    out = even_photo_shading(verts, cj, np.eye(4), np.array([0, 0, 1.0]), ["P0", "P4"], tmp_path / "even")

    assert set(out["photo_paths"]) == {"P4"}  # evenly lit photo is used as is
    ref, raw, fixed = _inner(tmp_path / "P0.png"), _inner(tmp_path / "P4.png"), _inner(out["photo_paths"]["P4"])
    assert np.abs(raw - ref).mean() > 15
    assert np.abs(fixed - ref).mean() < 3
    assert np.std(np.diff(fixed, axis=1)) > 0.9 * np.std(np.diff(ref, axis=1))
    assert Image.open(out["photo_paths"]["P4"]).size == (W, H)
    assert (tmp_path / "P4.png").read_bytes() == before


def test_too_few_photos_changes_nothing(tmp_path):
    cj, verts = _scene(tmp_path, [lambda x: 1.0 + 0 * x] * 3)
    out = even_photo_shading(verts, cj, np.eye(4), np.array([0, 0, 1.0]), ["P0"], tmp_path / "even")
    assert out["photo_paths"] == {}


def test_reference_ignores_photos_that_do_not_see_the_spot():
    lows = [np.full((2, 2, 3), v) for v in (100.0, 100.0, 40.0)]
    seen = [np.ones((2, 2), bool), np.ones((2, 2), bool), np.array([[True, False], [True, False]])]
    g = gain_fields(lows, seen)
    assert np.allclose(g[0], 1.0) and np.allclose(g[2], 1.6)


def test_misplaced_photo_is_shifted_onto_the_reference(tmp_path):
    rng = np.random.default_rng(0)
    tex = np.kron(rng.integers(90, 220, (H // 6, W // 6)), np.ones((6, 6)))
    cams, base = [], np.diag([1.0, -1.0, -1.0, 1.0])
    base[2, 3] = 300.0
    for i, dx in enumerate((0, 0, 0, 0, 3)):  # 3 px = 1.5 mm to the right
        p = tmp_path / f"P{i}.png"
        Image.fromarray(np.repeat(np.roll(tex, dx, axis=1).astype(np.uint8)[..., None], 3, axis=2)).save(p)
        cams.append({"label": f"P{i}", "aligned": True, "enabled": True, "sensor_key": 0,
                     "photo_path": str(p), "transform_c2w": base.tolist()})
    cj = tmp_path / "cameras.json"
    cj.write_text(json.dumps({"sensors": {"0": {"f": F, "width": W, "height": H}}, "cameras": cams}), encoding="utf-8")
    gx, gy = np.meshgrid(np.linspace(-100, 100, 101), np.linspace(-80, 80, 81))
    verts = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    out = even_photo_shading(verts, cj, np.eye(4), np.array([0, 0, 1.0]), ["P0", "P4"], tmp_path / "even")
    ref, raw, fixed = _inner(tmp_path / "P0.png"), _inner(tmp_path / "P4.png"), _inner(out["photo_paths"]["P4"])
    assert out["position_ref"] == "P0"
    assert np.abs(fixed - ref).mean() < 0.35 * np.abs(raw - ref).mean()
