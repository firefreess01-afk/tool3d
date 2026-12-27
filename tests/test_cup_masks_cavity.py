"""Shiny hollow objects: turntable-dot matching masks and smoothing limited to the inside."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from core.align_masks import build_dot_match_masks
from core.artifact_presets import get_preset


def _spec(root: Path, dots: int) -> dict:
    jpg, msk = root / "jpg", root / "mask"
    jpg.mkdir(parents=True)
    msk.mkdir()
    members = {}
    for i in range(4):
        im = Image.new("RGB", (1500, 1000), (12, 12, 14))
        d = ImageDraw.Draw(im)
        d.rectangle((600, 300, 900, 700), fill=(190, 195, 200))
        for k in range(dots):
            x = 80 + 170 * k + 5 * i
            d.ellipse((x, 850, x + 14, 860), fill=(230, 230, 225))
        d.ellipse((1300, 100, 1312, 112), fill=(255, 0, 0))  # LED of the turntable motor: does not turn
        d.rectangle((0, 940, 1499, 944), fill=(200, 200, 200))  # turntable rim
        m = Image.new("L", im.size, 0)
        ImageDraw.Draw(m).rectangle((600, 300, 900, 700), fill=255)
        im.save(jpg / f"P{i}.jpg", quality=95)
        m.save(msk / f"P{i}_mask.png")
        members[f"P{i}"] = "pose_1" if i < 2 else "pose_2"
    return {"photos_dir": jpg, "masks_dir": msk, "members": members}


def test_dots_only_in_first_pose(tmp_path):
    out = build_dot_match_masks(_spec(tmp_path, 8), tmp_path / "mm")
    a = np.asarray(Image.open(out / "P0_mask.png")) > 127
    assert a[500, 750] and a[855, 87]  # object and first dot
    assert not a[106, 1306] and not a[942, 700]  # red LED and turntable rim stay hidden
    b = np.asarray(Image.open(out / "P3_mask.png")) > 127
    assert b[500, 750] and not b[800:].any()  # flipped pose: object only


def test_no_dots_falls_back(tmp_path):
    assert build_dot_match_masks(_spec(tmp_path, 0), tmp_path / "mm") is None


def test_cavity_smoothing_leaves_the_outside_alone(tmp_path):
    o3d = pytest.importorskip("open3d")
    from core.cavity_smooth import smooth_cavity

    # cup = lathe profile (outside up, over the lip, down inside, floor), lumps on every surface
    prof = [(0.0, 0.0)] + [(x, 0.0) for x in np.linspace(1, 35, 35)] + [(35.0, z) for z in np.linspace(1, 85, 85)]
    prof += [(33.0, z) for z in np.linspace(85, 2, 84)] + [(x, 2.0) for x in np.linspace(32, 1, 32)] + [(0.0, 2.0)]
    prof, n = np.array(prof), 200
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = np.stack([np.outer(prof[:, 0], np.cos(th)), np.outer(prof[:, 0], np.sin(th)), np.repeat(prof[:, 1:], n, 1)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(prof) - 1), np.arange(n), indexing="ij")
    p, q = (i * n + j).ravel(), (i * n + (j + 1) % n).ravel()
    f = np.vstack([np.c_[p, q, q + n], np.c_[p, q + n, p + n]])
    clean = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
    clean.remove_duplicated_vertices()
    clean.remove_degenerate_triangles()
    base = np.asarray(clean.vertices).copy()
    noisy = base + np.random.default_rng(0).normal(0, 0.12, base.shape)
    clean.vertices = o3d.utility.Vector3dVector(noisy)

    ax = np.arange(-40.0, 95.0, 1.5)  # silhouettes cannot see into the cup: hull is a solid cylinder
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    np.savez(tmp_path / "hull.npz", occ=((np.hypot(X, Y) <= 35) & (Z >= 0) & (Z <= 85)).ravel(), shape=np.array(X.shape),
             origin=np.full(3, ax[0]), step=1.5)
    smooth_cavity(clean, tmp_path / "hull.npz", 0.04)
    x = np.asarray(clean.vertices)
    r = np.hypot(base[:, 0], base[:, 1])
    floor = (base[:, 2] == 2.0) & (r < 25) & (r > 5)
    outside = (r > 34.9) & (base[:, 2] > 5) & (base[:, 2] < 80)
    assert x[floor, 2].std() < 0.4 * noisy[floor, 2].std()
    assert np.array_equal(x[outside], noisy[outside])

    # a 3 mm false mound low on the wall, agreed points only high on the wall and in the middle of the floor
    wall = np.isclose(r, 33.0) & (base[:, 2] > 5) & (base[:, 2] < 75)
    lump = base.copy()
    deep = wall & (base[:, 2] < 30)
    lump[deep, :2] *= (1 - 3 * np.exp(-((base[deep, 2] - 15) / 8) ** 2) / 33)[:, None]
    clean.vertices = o3d.utility.Vector3dVector(lump)
    inward = np.c_[-base[:, :2] / np.maximum(r, 1e-9)[:, None], np.zeros(len(base))]
    high, mid = wall & (base[:, 2] > 40), (base[:, 2] == 2.0) & (r < 28)
    trusted = np.vstack([np.hstack([base[high], inward[high]]), np.hstack([base[mid], np.tile([0.0, 0.0, 1.0], (mid.sum(), 1))])])
    info = smooth_cavity(clean, tmp_path / "hull.npz", 0.04, trusted=trusted)
    y = np.asarray(clean.vertices)
    assert info["trusted_points"] > 300
    low = deep & (base[:, 2] > 8)
    assert np.abs(np.hypot(y[low, 0], y[low, 1]) - 33.0).mean() < 0.35 < np.abs(np.hypot(lump[low, 0], lump[low, 1]) - 33.0).mean()
    assert np.allclose(y[outside], lump[outside])


def test_upright_uses_only_the_standing_pose(tmp_path):
    import json

    from core.mannequin_frame import upright_axes

    cams = []
    for i in range(24):
        flip = i >= 12  # second pose: same turntable ring, object upside down -> cameras below it
        a = np.deg2rad(30 * i)
        c = 400 * np.array([np.cos(a), np.sin(a), -0.5 if flip else 0.5])
        z = -c / np.linalg.norm(c)
        x = np.cross(z, [0, 0, -1.0 if flip else 1.0])
        x /= np.linalg.norm(x)
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = np.stack([x, np.cross(z, x), z], 1), c
        cams.append({"label": f"C{i}", "aligned": True, "transform_c2w": M.tolist(), "photo_path": ""})
    (tmp_path / "c.json").write_text(json.dumps({"sensors": {}, "cameras": cams}), encoding="utf-8")
    R = upright_axes(tmp_path / "c.json", np.zeros(3), labels={f"C{i}" for i in range(12)})
    assert np.allclose(R[2], [0, 0, 1], atol=1e-6)


def test_shiny_preset_turns_the_steps_on():
    mf = get_preset("shiny")["config"]["multiface"]
    assert get_preset("metal")["config"]["multiface"] == mf and mf["photo_only_rigid_consensus_mesh"]
    assert "web_glb_metal_mask" not in get_preset("shiny")["config"]["metashape"]  # white glaze is not metal
    assert mf["photo_only_rigid_turntable_dots"] and not mf["photo_only_rigid_volumetric_masks"]
    assert mf["photo_only_rigid_cavity_smooth"] > 0


def test_votes_tell_the_two_sides_of_a_thin_wall_apart():
    """Flat wall 0.8 thick, photographed from both sides; a ghost point floats 1.0 in front of it."""
    from core.depth_consensus import vote

    size, views = 100.0, []
    for side in (1.0, -1.0):
        for dx in (-20.0, 0.0, 20.0):
            z = np.array([0.0, 0.0, -side])  # looks at the wall
            y = np.array([0.0, 1.0, 0.0])
            T = np.eye(4)
            T[:3, :3] = np.c_[np.cross(y, z), y, z]
            T[:3, 3] = [dx, 0.0, side * 200.0]
            d = np.full((200, 200), 200.0 - 0.4, dtype=np.float32)
            n = np.zeros((200, 200, 3), dtype=np.int8)
            n[..., 2] = int(127 * side)
            views.append({"d": d, "fac": np.ones_like(d), "n": n, "bg": np.zeros(d.shape, bool), "x0": 0, "y0": 0, "w": 200,
                          "h": 200, "f": 200.0, "cx": 0.0, "cy": 0.0, "T": T, "Ti": np.linalg.inv(T).astype(np.float32)})
    p = np.array([[0, 0, 0.5], [0, 0, -0.4], [0, 0, 1.4]], dtype=np.float32)
    n = np.array([[0, 0, 1], [0, 0, -1], [0, 0, 1]], dtype=np.float32)
    sup, con, moved, _ = vote(p, n, views, size)
    assert sup.tolist() == [3, 3, 0] and con.tolist() == [0, 0, 3]
    assert abs(moved[0, 2] - 0.4) < 0.03  # pulled onto the measured surface, not to the far side


def test_dark_dots_on_a_white_table():
    from core.align_masks import detect_dots

    rgb = np.full((300, 400, 3), 225, np.uint8)
    yy, xx = np.mgrid[:300, :400]
    for x, y in ((60, 60), (200, 40), (330, 90), (80, 240), (320, 240)):
        r = np.hypot(xx - x, yy - y)
        rgb[(r < 6) & (r > 2)] = 40
    obj = np.zeros((300, 400), bool)
    obj[120:190, 100:300] = True
    rgb[obj] = 50
    assert detect_dots(rgb, obj, dark=True)[1] == 5
    assert detect_dots(rgb, obj, dark=False)[1] == 0


def test_white_gaps_in_weave_become_shadow():
    from core.texture_retouch import darken_white_gaps

    rng = np.random.default_rng(0)
    a = np.clip(np.array([115, 78, 48]) + rng.normal(0, 6, (400, 400, 1)), 0, 255).astype(np.uint8)
    a[:, 300:340] = (190, 150, 85)  # pale yellow strip: stays
    b = a.copy()
    b[100:130, 100:130] = (165, 168, 160)
    out, _ = darken_white_gaps(b)
    assert out[110:120, 110:120].mean() < 50
    assert np.abs(out[250:].astype(int) - b[250:]).max() == 0
