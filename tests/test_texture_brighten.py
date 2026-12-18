import os
import time

import numpy as np
from PIL import Image

from core.texture_brighten import apply_exposure, auto_ev_for, brighten_obj_textures, brighten_texture_image


def _dark_texture(path, h=256, w=256):
    rng = np.random.default_rng(0)
    img = np.zeros((h, w, 3), np.uint8)
    img[: h // 2] = rng.integers(20, 60, (h // 2, w, 3))  # dark object
    img[h // 2 : h // 2 + 8, : w // 2] = (200, 180, 40)  # bright yellow thread
    # bottom-half rest stays pure black = atlas gutter
    Image.fromarray(img).save(path)
    return img


def _obj(tmp_path, pages):
    mtl = tmp_path / "a.mtl"
    mtl.write_text("".join(f"newmtl m{i}\nmap_Kd {p.name}\n" for i, p in enumerate(pages)))
    obj = tmp_path / "a.obj"
    obj.write_text("mtllib a.mtl\nv 0 0 0\n")
    return obj


def test_exposure_keeps_black_hue_and_highlights():
    px = np.array([[[0, 0, 0], [40, 20, 10], [250, 240, 120], [255, 255, 255]]], np.uint8)
    out = apply_exposure(px, 1.5)
    assert tuple(out[0, 0]) == (0, 0, 0)
    # hue order / ratios kept on the dark pixel (R > G > B) and it got brighter
    r, g, b = out[0, 1].astype(int)
    assert r > g > b and r > 40
    # highlights roll off instead of clipping all channels to 255
    assert out[0, 2, 2] < out[0, 2, 0]
    assert out[0, 3].max() <= 255


def test_auto_ev_ignores_gutter_and_is_capped():
    dark = np.full((100, 100, 3), 30, np.uint8)
    dark[50:] = 0
    ev = auto_ev_for(dark, None)
    assert 0.5 < ev <= 2.0
    bright = np.full((100, 100, 3), 180, np.uint8)
    assert auto_ev_for(bright, None) == 0.0


def test_non_cumulative_restore_and_rebase(tmp_path):
    tex = tmp_path / "t.png"
    orig = _dark_texture(tex)
    i1 = brighten_texture_image(tex, 1.0)
    a1 = np.array(Image.open(tex))
    i2 = brighten_texture_image(tex, 1.0)  # same EV again -> same result, not compounded
    assert i2["base"] == "backup"
    assert np.array_equal(np.array(Image.open(tex)), a1)
    assert i1["mean_srgb_after"] > i1["mean_srgb_before"]
    brighten_texture_image(tex, 0)  # restore
    assert np.array_equal(np.array(Image.open(tex)), orig)

    # another tool edits the texture -> that edit becomes the new base
    edited = orig.copy()
    edited[0, 0] = (90, 90, 90)
    time.sleep(0.05)
    Image.fromarray(edited).save(tex)
    os.utime(tex, (time.time() + 10, time.time() + 10))
    i3 = brighten_texture_image(tex, 0)
    assert i3["base"] == "current"
    assert tuple(np.array(Image.open(tex))[0, 0]) == (90, 90, 90)


def test_obj_pages_share_one_ev(tmp_path):
    p0, p1 = tmp_path / "a.png", tmp_path / "a1.png"
    _dark_texture(p0)
    Image.fromarray(np.full((256, 256, 3), 70, np.uint8)).save(p1)
    res = brighten_obj_textures(_obj(tmp_path, [p0, p1]), "auto")
    evs = {t["ev"] for t in res["textures"]}
    assert len(evs) == 1 and res["ev"] > 0
