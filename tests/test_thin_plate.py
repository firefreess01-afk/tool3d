"""Rigid 2-sided plate (comb 7330 KL.1448): preset, narrow rim clean, direct photo fill."""

import json

import numpy as np
from PIL import Image

from core.artifact_presets import apply_preset_config, resolve_preset_mode
from core.thin_direct_fill import fill_empty_face_texels
from core.thin_sheet_fix import _metal_rim_fill, _perimeter_fill


def test_plate_preset():
    assert resolve_preset_mode("plate-2side", has_stl=False) == "photo-only-thin"
    mf = apply_preset_config({"multiface": {"thin_ortho_size": 768}}, "plate-2side")["multiface"]
    assert mf["thin_ortho_size"] == 2048 and mf["thin_direct_fill"] and mf["thin_outline_refine"]
    assert mf["thin_rim_clean"]["edge_px"] == 4
    assert mf["thin_direct_fill_mode"] == "all" and mf["thin_rim_mode"] == "metal"


def _tooth_tex():
    # 400 px face with a 60 px wide "tooth" of grey metal; rim outside
    face = np.zeros((400, 400), bool)
    face[50:350, 50:200] = True
    face[150:210, 200:380] = True  # tooth
    tex = np.zeros((400, 400, 4), np.uint8)
    tex[..., 3] = 255
    tex[face, :3] = (150, 150, 145)  # neutral grey metal
    rng = np.random.default_rng(0)
    tex[face, :3] = np.clip(tex[face, :3].astype(int) + rng.integers(-30, 30, (face.sum(), 1)), 0, 255)
    rim = np.zeros_like(face)
    rim[140:220, 200:395] = True
    rim &= ~face
    return tex, face, rim


def test_narrow_clean_keeps_tooth_texture():
    tex, face, rim = _tooth_tex()
    wide = _perimeter_fill(tex, face, rim)  # paper default: grey texels 80 px in are repainted
    narrow = _perimeter_fill(tex, face, rim, clean={"edge_px": 4, "outer_px": 4, "max_sat": 0.0})
    mid = (slice(170, 190), slice(250, 330))
    assert np.array_equal(narrow[mid], tex[mid])
    assert not np.array_equal(wide[mid], tex[mid])


def _sheet_obj(path):
    # 20 x 20 mm sheet, front at z=+0.5 (uv 0.1..0.4), back at z=-0.5 (uv 0.6..0.9)
    v = [(-10, -10, 0.5), (10, -10, 0.5), (10, 10, 0.5), (-10, 10, 0.5),
         (-10, -10, -0.5), (10, -10, -0.5), (10, 10, -0.5), (-10, 10, -0.5)]
    vt = [(0.1, 0.1), (0.4, 0.1), (0.4, 0.4), (0.1, 0.4), (0.9, 0.1), (0.6, 0.1), (0.6, 0.4), (0.9, 0.4)]
    lines = [f"v {a} {b} {c}" for a, b, c in v] + [f"vt {a} {b}" for a, b in vt]
    lines += ["f 1/1 2/2 3/3", "f 1/1 3/3 4/4", "f 5/5 7/7 6/6", "f 5/5 8/8 7/7"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_direct_fill_paints_empty_front_texels(tmp_path):
    obj = tmp_path / "m.obj"
    _sheet_obj(obj)
    photo = np.zeros((1000, 1000, 3), np.uint8)
    photo[:, :500] = (200, 30, 30)
    photo[:, 500:] = (30, 30, 200)
    Image.fromarray(photo).save(tmp_path / "p.png")
    Image.fromarray(np.full((1000, 1000), 255, np.uint8)).save(tmp_path / "p_mask.png")
    c2w = np.diag([1.0, -1.0, -1.0, 1.0])
    c2w[2, 3] = 100.0  # looking down -Z from 100 mm
    cams = {"sensors": {"0": {"width": 1000, "height": 1000, "f": 1000.0}},
            "cameras": [{"aligned": True, "enabled": True, "sensor_key": 0, "photo_path": str(tmp_path / "p.png"),
                         "mask_path": str(tmp_path / "p_mask.png"), "transform_c2w": c2w.ravel().tolist()}]}
    (tmp_path / "cams.json").write_text(json.dumps(cams), encoding="utf-8")
    tex_p = tmp_path / "tex.png"
    tex = np.zeros((200, 200, 3), np.uint8)
    tex[100:, 100:] = (90, 90, 90)  # already painted texels stay
    Image.fromarray(tex).save(tex_p)
    info = fill_empty_face_texels(tex_p, obj, 1.0, tmp_path / "cams.json", None, np.eye(4))
    out = np.asarray(Image.open(tex_p))
    assert info["applied"] and info["filled_texels"] > 1000
    assert tuple(out[150, 30]) == (200, 30, 30)  # u=0.15 -> x<0 -> red half of the photo
    assert tuple(out[150, 70]) == (30, 30, 200)  # u=0.35 -> x>0 -> blue half
    assert tuple(out[30, 150]) == (0, 0, 0)  # back island untouched


def _cam(tmp_path, name, rgb, dist, mask=None):
    photo = np.zeros((1000, 1000, 3), np.uint8)
    photo[:] = rgb
    Image.fromarray(photo).save(tmp_path / f"{name}.png")
    m = np.full((1000, 1000), 255, np.uint8) if mask is None else mask
    Image.fromarray(m).save(tmp_path / f"{name}_mask.png")
    c2w = np.diag([1.0, -1.0, -1.0, 1.0])
    c2w[2, 3] = dist
    return {"aligned": True, "enabled": True, "sensor_key": 0, "photo_path": str(tmp_path / f"{name}.png"),
            "mask_path": str(tmp_path / f"{name}_mask.png"), "transform_c2w": c2w.ravel().tolist()}


def test_direct_fill_takes_best_camera_not_mean(tmp_path):
    obj = tmp_path / "m.obj"
    _sheet_obj(obj)
    near_mask = np.full((1000, 1000), 255, np.uint8)
    near_mask[:, :500] = 0  # the near (sharper) view does not see the left half (x < 0)
    cams = {"sensors": {"0": {"width": 1000, "height": 1000, "f": 1000.0}},
            "cameras": [_cam(tmp_path, "far", (30, 30, 200), 200.0), _cam(tmp_path, "near", (200, 30, 30), 100.0, near_mask)]}
    (tmp_path / "cams.json").write_text(json.dumps(cams), encoding="utf-8")
    tex_p = tmp_path / "tex.png"
    tex = np.zeros((200, 200, 3), np.uint8)
    tex[100:, 100:] = (90, 90, 90)
    tex[150, 70] = (90, 90, 90)  # an already painted front texel
    Image.fromarray(tex).save(tex_p)
    info = fill_empty_face_texels(tex_p, obj, 1.0, tmp_path / "cams.json", None, np.eye(4), only_empty=False)
    out = np.asarray(Image.open(tex_p))
    assert info["cameras"][0] == "near.png"
    assert tuple(out[150, 70]) == (200, 30, 30)  # repainted, and pure: the far view is not mixed in
    assert tuple(out[150, 30]) == (30, 30, 200)  # near view masked out there -> far view fills
    assert tuple(out[150, 150]) == (90, 90, 90)  # back island untouched


def test_metal_rim_has_no_perimeter_streaks():
    tex, face, rim = _tooth_tex()
    # wide stripes across the tooth (vary along the perimeter of its top edge, like edge stains)
    cols = np.arange(400)
    stripe = np.where((cols // 40) % 2 == 0, 60, 230).astype(np.uint8)
    tex[face, :3] = stripe[np.nonzero(face)[1]][:, None]
    clean = {"edge_px": 4, "outer_px": 4, "max_sat": 0.0}
    per = _perimeter_fill(tex, face, rim, clean=clean)
    met = _metal_rim_fill(tex, face, rim, clean=clean)
    row = (slice(140, 148), slice(220, 360))  # rim above the tooth
    std_per = per[row][..., 0].astype(float).mean(0).std()
    std_met = met[row][..., 0].astype(float).mean(0).std()
    assert std_met < 0.35 * std_per
    assert np.array_equal(met[face], per[face])  # faces: same narrow outline clean as "perimeter"
