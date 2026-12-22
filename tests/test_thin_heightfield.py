"""Pleated fan vs flat cloth: fold clamp and see-through holes of the thin-sheet builder."""

import numpy as np
import pytest

from core.artifact_presets import apply_preset_config, resolve_preset_mode
from core.thin_heightfield import build_clean_heightfield_thin_sheet, fill_small_holes


def _fan_like(**kw):
    # 200 x 120 mm sheet at 2 px/mm, pleats of +/-10 mm, one 20 x 20 mm gap and one 3 x 3 mm pinhole
    meta = {"img_size": 512, "px_per_unit": 2.0, "cx": 0.0, "cy": 0.0}
    mask = np.zeros((512, 512), bool)
    mask[136:376, 56:456] = True
    mask[236:276, 236:276] = False
    mask[160:166, 100:106] = False
    x, y = np.meshgrid(np.arange(-100, 100.5, 1.0), np.arange(-60, 60.5, 1.0))
    pts = np.column_stack([x.ravel(), y.ravel(), 10 * np.sin(2 * np.pi * x.ravel() / 50)])
    return build_clean_heightfield_thin_sheet(pts, mask, meta, target_size_mm=200, thickness_mm=0.8,
                                              grid_res=200, z_smooth_iters=4, **kw)[0]


def test_default_stays_flat_cloth_without_holes():
    m = _fan_like()
    assert m.is_watertight
    assert m.extents[2] < 8.0
    assert m.euler_number == 2  # no see-through hole


def test_fan_options_keep_pleats_and_rib_gap(tmp_path):
    uv = tmp_path / "uv.obj"
    m = _fan_like(z_clamp_mm=25, keep_holes_mm2=40, out_master_uv_obj=uv)
    assert m.is_watertight
    assert m.extents[2] == pytest.approx(20.5, abs=1.5)
    assert m.euler_number == 0  # exactly one hole: the gap stays, the pinhole is filled
    inside = (np.abs(m.triangles_center[:, :2]) < 8).all(axis=1)
    assert not inside.any()
    assert uv.is_file()


def test_fill_small_holes_threshold():
    a = np.ones((20, 20), bool)
    a[5:9, 5:9] = False
    a[15, 15] = False
    assert fill_small_holes(a).all()
    assert (~fill_small_holes(a, 10)).sum() == 16


def test_fan_preset():
    assert resolve_preset_mode("fan", has_stl=False) == "photo-only-thin"
    mf = apply_preset_config({"multiface": {"thin_z_clamp_mm": 3.5}}, "fan")["multiface"]
    assert mf["thin_z_clamp_mm"] == 25 and mf["thin_keep_holes_mm2"] == 40


def test_bleed_mode_removes_table_but_keeps_edge_colours():
    from core.thin_sheet_fix import clean_outline_bleed

    face = np.zeros((400, 400), bool)
    face[50:350, 50:350] = True
    tex = np.full((400, 400, 4), 255, np.uint8)
    tex[..., :3] = (150, 90, 85)
    tex[50:150, 50:200, :3] = (215, 200, 165)  # cream lace at the edge
    tex[50:70, 250:300, :3] = (205, 208, 210)  # white table showing through
    tex[330:350, 100:150, :3] = (18, 48, 45)  # dark marker
    tex[330:350, 200:250, :3] = (60, 36, 34)  # shaded fold of the same cloth
    out = clean_outline_bleed(tex, face, max_sat=0.10, edge_px=6, hue_dist=0.12)
    assert np.abs(out[338, 125, :3].astype(int) - (150, 90, 85)).max() < 12
    assert np.abs(out[338, 225, :3].astype(int) - (60, 36, 34)).max() < 6
    assert np.abs(out[60, 275, :3].astype(int) - (150, 90, 85)).max() < 12
    assert np.abs(out[65, 120, :3].astype(int) - (215, 200, 165)).max() < 6


def test_bleed_mode_keeps_trim_around_see_through_hole():
    from core.thin_sheet_fix import clean_outline_bleed

    face = np.zeros((800, 800), bool)
    face[50:750, 50:750] = True
    face[350:450, 350:450] = False
    tex = np.full((800, 800, 4), 255, np.uint8)
    tex[..., :3] = (110, 190, 190)
    tex[310:490, 310:490, :3] = (215, 80, 35)  # red-orange trim around the gap
    out = clean_outline_bleed(tex, face, max_sat=0.10, edge_px=6, hue_dist=0.12)
    assert np.abs(out[330, 400, :3].astype(int) - (215, 80, 35)).max() < 6
