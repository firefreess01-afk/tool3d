"""thin-2sided: sharp camera selection + front/back pattern sync (synthetic sheet, 2 cameras)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from core.thin_pattern_sync import (
    estimate_offset_field,
    select_sharp_texture_cameras,
    sync_two_sided_patterns,
    verify_thin_back_orientation_by_pattern,
)

PX_MM = 5.0  # pattern raster resolution (px/mm), covers [-120, 120] mm


def _pattern() -> np.ndarray:
    rng = np.random.default_rng(3)
    n = int(240 * PX_MM)
    noise = ndimage.gaussian_filter(rng.normal(size=(n, n)), 3.0)
    noise = (noise - noise.min()) / (noise.max() - noise.min())
    yy, xx = np.mgrid[0:n, 0:n] / PX_MM
    lines = ((np.abs(((xx + 0.3 * yy) % 14.0) - 7.0) < 0.6) | (np.abs((yy % 11.0) - 5.5) < 0.5)).astype(float)
    return (60 + 150 * noise - 90 * lines).clip(0, 255)


def _sample(pat: np.ndarray, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return ndimage.map_coordinates(pat, [(Y + 120) * PX_MM, (X + 120) * PX_MM], order=1, mode="constant")


def test_offset_field_recovers_constant_shift():
    pat = _pattern()
    res = 6.0
    gy, gx = np.mgrid[0:900, 0:900] / res - 75.0
    A = _sample(pat, gx, gy)
    B = _sample(pat, gx + 0.9, gy - 0.6)  # B(p) = A(p + d)
    rows = estimate_offset_field(A, B, np.ones_like(A, dtype=bool), res)
    assert len(rows) > 30
    assert abs(np.median(rows[:, 2]) - 0.9) < 0.08
    assert abs(np.median(rows[:, 3]) + 0.6) < 0.08


def test_select_sharp_texture_cameras_keeps_crisp_nadir_frames():
    scores = [
        {"label": "a", "cos": 1.0, "detail": 13.0},
        {"label": "b", "cos": 0.99, "detail": 11.0},
        {"label": "c", "cos": 0.99, "detail": 10.0},
        {"label": "d", "cos": 0.98, "detail": 9.5},
        {"label": "e", "cos": 0.99, "detail": 9.0},
        {"label": "f", "cos": 0.97, "detail": 8.6},
        {"label": "g", "cos": 0.99, "detail": 6.0},  # soft frame
        {"label": "h", "cos": 0.86, "detail": 12.0},  # oblique
    ]
    keep = select_sharp_texture_cameras(scores)
    assert keep == ["a", "b", "c", "d", "e", "f"]
    # too few near-nadir frames -> no sharp pass
    assert select_sharp_texture_cameras(scores[:3]) == []


def _camera(label: str, z: float, photo: Path) -> dict:
    down = z > 0
    xc = np.array([1.0, 0.0, 0.0])
    zc = np.array([0.0, 0.0, -1.0 if down else 1.0])
    yc = np.cross(zc, xc)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = xc, yc, zc, [0.0, 0.0, z]
    return {
        "label": label, "aligned": True, "enabled": True, "sensor_key": 0,
        "transform_c2w": M.ravel().tolist(), "photo_path": str(photo),
    }


def _render(pat: np.ndarray, cam: dict, sensor: dict, surf_z: float, shift=(0.0, 0.0)) -> np.ndarray:
    M = np.asarray(cam["transform_c2w"]).reshape(4, 4)
    w, h, f = sensor["width"], sensor["height"], sensor["f"]
    vv, uu = np.mgrid[0:h, 0:w].astype(np.float64)
    d = np.stack([(uu - w / 2) / f, (vv - h / 2) / f, np.ones_like(uu)], axis=-1) @ M[:3, :3].T
    t = (surf_z - M[2, 3]) / d[..., 2]
    X = M[0, 3] + t * d[..., 0]
    Y = M[1, 3] + t * d[..., 1]
    img = _sample(pat, X + shift[0], Y + shift[1])
    img[(np.abs(X) > 100) | (np.abs(Y) > 100)] = 0
    return img.astype(np.uint8)


def _scene(tmp_path: Path, shift_b: tuple[float, float]) -> tuple[dict, np.ndarray]:
    pat = _pattern()
    sensor = {"width": 2000, "height": 2000, "f": 4800.0, "cx": 0.0, "cy": 0.0}
    paths = {}
    for pid, z, surf, shift in (("a", 600.0, 1.5, (0.0, 0.0)), ("b", -600.0, -1.5, shift_b)):
        photo = tmp_path / f"{pid}.png"
        cam = _camera(pid, z, photo)
        Image.fromarray(_render(pat, cam, sensor, surf, shift)).save(photo)
        cj = tmp_path / f"cams_{pid}.json"
        cj.write_text(json.dumps({"sensors": {"0": sensor}, "cameras": [cam]}), encoding="utf-8")
        paths[pid] = cj
    gy, gx = np.mgrid[-100:100.5:1.0, -100:100.5:1.0]
    top = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 1.5)], axis=1)
    return paths, np.vstack([top, top * [1, 1, -1]])


def test_sync_measures_in_master_space_with_per_face_warp(tmp_path: Path):
    """Photos agree, but face B's projection mesh carries its own outline warp (+1 mm x):
    final B(p) = photo(p + w) -> textures mismatch by w on the master; sync must remove it."""
    paths, base = _scene(tmp_path, (0.0, 0.0))
    w = np.array([1.0, 0.0, 0.0])
    va, vb = base.copy(), base + w
    na, nb, info = sync_two_sided_patterns(
        va, vb, paths["a"], paths["b"], np.eye(4), np.eye(4), np.array([0.0, 0.0, 1.0]), base_verts=base
    )
    assert info["applied"], info
    assert info["before"]["median_mm"] > 0.8
    assert info["after"]["median_mm"] < 0.3
    # both faces end at base + w/2 (meet in the middle)
    assert np.allclose(np.median(na - base, axis=0), 0.5 * w, atol=0.12)
    assert np.allclose(np.median(nb - base, axis=0), 0.5 * w, atol=0.12)


def test_sync_two_sided_patterns_meets_in_the_middle(tmp_path: Path):
    pat = _pattern()
    sensor = {"width": 2000, "height": 2000, "f": 4800.0, "cx": 0.0, "cy": 0.0}
    d_true = (0.9, -0.6)
    paths = {}
    for pid, z, surf, shift in (("a", 600.0, 1.5, (0.0, 0.0)), ("b", -600.0, -1.5, d_true)):
        photo = tmp_path / f"{pid}.png"
        cam = _camera(pid, z, photo)
        Image.fromarray(_render(pat, cam, sensor, surf, shift)).save(photo)
        cj = tmp_path / f"cams_{pid}.json"
        cj.write_text(json.dumps({"sensors": {"0": sensor}, "cameras": [cam]}), encoding="utf-8")
        paths[pid] = cj
    gy, gx = np.mgrid[-100:100.5:1.0, -100:100.5:1.0]
    top = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 1.5)], axis=1)
    verts = np.vstack([top, top * [1, 1, -1]])
    na, nb, info = sync_two_sided_patterns(
        verts, verts, paths["a"], paths["b"], np.eye(4), np.eye(4), np.array([0.0, 0.0, 1.0])
    )
    assert info["applied"], info
    assert info["before"]["median_mm"] > 0.9
    assert info["after"]["median_mm"] < 0.3
    da = np.median(na - verts, axis=0)
    db = np.median(nb - verts, axis=0)
    # A moves +d/2, B moves -d/2 (in the plane only); grid e1/e2 may be any in-plane basis
    assert np.allclose(np.hypot(da[0], da[1]), 0.5 * np.hypot(*d_true), atol=0.12)
    assert np.allclose(da[:2], -db[:2], atol=0.05)
    assert abs(da[2]) < 1e-9 and abs(db[2]) < 1e-9
    assert np.allclose(da[:2] / np.linalg.norm(da[:2]), np.array(d_true) / np.hypot(*d_true), atol=0.1)


def test_verify_thin_back_orientation_fixes_180_and_keeps_0(tmp_path: Path):
    """Asymmetric pattern on a square sheet: flipped 180 deg back face must be detected and fixed;
    already-correct 0 deg back face must stay at 0 deg."""
    n = int(240 * PX_MM)
    yy, xx = np.mgrid[0:n, 0:n] / PX_MM - 120.0
    # Strongly asymmetric corner emblem (like 9185D-2117 / 9352D-2127)
    pat = np.full((n, n), 200.0, dtype=np.float64)
    pat[(xx > 20) & (xx < 70) & (yy > 15) & (yy < 65)] = 60.0
    pat[(xx > 30) & (xx < 55) & (yy > 25) & (yy < 45)] = 210.0
    pat[(xx > -65) & (xx < -45) & (yy > -20) & (yy < 35)] = 90.0

    sensor = {"width": 2000, "height": 2000, "f": 4800.0, "cx": 0.0, "cy": 0.0}
    paths = {}
    for pid, z, surf in (("a", 600.0, 1.5), ("b", -600.0, -1.5)):
        photo = tmp_path / f"{pid}.png"
        cam = _camera(pid, z, photo)
        # Simulate inverted background color on back face (like 9352D-2127 orange vs white)
        img = _render(pat if pid == "a" else (255.0 - pat), cam, sensor, surf)
        Image.fromarray(img).save(photo)
        cj = tmp_path / f"cams_{pid}.json"
        cj.write_text(json.dumps({"sensors": {"0": sensor}, "cameras": [cam]}), encoding="utf-8")
        paths[pid] = cj

    gy, gx = np.mgrid[-100:100.5:2.0, -100:100.5:2.0]
    top = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 1.5)], axis=1)
    pts = np.vstack([top, top * [1, 1, -1]])
    axis = np.array([0.0, 0.0, 1.0])

    # 1) Already aligned -> must keep 0 deg
    T_ok, info_ok = verify_thin_back_orientation_by_pattern(
        pts, paths["a"], np.eye(4), paths["b"], np.eye(4), axis, refine_on_flip=False
    )
    assert info_ok["applied"] is False, info_ok
    assert info_ok["chosen_deg"] == 0

    # 2) Deliberately rotate pose_2 by 180 deg around Z -> must detect & rotate back 180 deg!
    T_flip180 = np.diag([-1.0, -1.0, 1.0, 1.0])
    T_fixed, info_fix = verify_thin_back_orientation_by_pattern(
        pts, paths["a"], np.eye(4), paths["b"], T_flip180, axis, refine_on_flip=False
    )
    assert info_fix["applied"] is True, info_fix
    assert info_fix["chosen_deg"] == 180
    assert np.allclose(T_fixed[:3, :3], np.eye(3), atol=1e-6)


def test_verify_thin_back_orientation_small_motif_on_plain_weave(tmp_path: Path):
    """9172D-2105: one small motif near a corner, the two faces' weave uncorrelated. The frame of the
    scored region must not drown it (all rotations used to score about the same)."""
    n = int(240 * PX_MM)
    yy, xx = np.mgrid[0:n, 0:n] / PX_MM - 120.0
    rng = np.random.default_rng(3)
    sensor = {"width": 2000, "height": 2000, "f": 4800.0, "cx": 0.0, "cy": 0.0}
    paths = {}
    for pid, z, surf in (("a", 600.0, 1.5), ("b", -600.0, -1.5)):
        pat = 150.0 + rng.normal(0.0, 6.0, (n, n))
        pat[(xx > 45) & (xx < 63) & (yy > 45) & (yy < 55)] = 215.0
        pat[(xx > 52) & (xx < 57) & (yy > 36) & (yy < 66)] = 215.0
        photo = tmp_path / f"{pid}.png"
        cam = _camera(pid, z, photo)
        Image.fromarray(_render(pat, cam, sensor, surf)).save(photo)
        cj = tmp_path / f"cams_{pid}.json"
        cj.write_text(json.dumps({"sensors": {"0": sensor}, "cameras": [cam]}), encoding="utf-8")
        paths[pid] = cj
    gy, gx = np.mgrid[-100:100.5:2.0, -100:100.5:2.0]
    top = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 1.5)], axis=1)
    pts = np.vstack([top, top * [1, 1, -1]])
    for T_b, deg in ((np.eye(4), 0), (np.diag([-1.0, -1.0, 1.0, 1.0]), 180)):
        _, info = verify_thin_back_orientation_by_pattern(
            pts, paths["a"], np.eye(4), paths["b"], T_b, np.array([0.0, 0.0, 1.0]), refine_on_flip=False
        )
        assert info["chosen_deg"] == deg, info
        ncc = {c["deg"]: c["ncc"] for c in info["candidates"]}
        assert ncc[deg] > 2 * max(v for k, v in ncc.items() if k != deg), info


def test_turn_front_instead_picks_the_face_that_misses_the_outline(monkeypatch):
    """The faces are 180 deg apart: turn the one whose outline fits worse, not always the back."""
    import core.thin_pattern_sync as tps

    gx, gy = np.meshgrid(np.arange(-60, 61, 2.0), np.arange(-50, 51, 2.0))
    pts = np.vstack([np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, z)] for z in (0.3, -0.3)])
    axis = np.array([0.0, 0.0, 1.0])
    turned = np.diag([-1.0, -1.0, 1.0, 1.0])
    monkeypatch.setattr(tps, "_polish_inplane_4dof", lambda p, c, T, g: T)
    monkeypatch.setattr(tps, "outline_iou", lambda p, cams, T: 0.98 if np.allclose(T, np.eye(4), atol=1e-6) else 0.95)
    new, rep = tps.turn_front_instead(pts, "a", turned, "b", np.eye(4), turned, axis, 180)
    assert new is not None and np.allclose(new, np.eye(4), atol=1e-6) and rep["iou_turn_front"] > rep["iou_turn_back"]
    keep, _ = tps.turn_front_instead(pts, "a", np.eye(4), "b", turned, np.eye(4), axis, 180)
    assert keep is None
