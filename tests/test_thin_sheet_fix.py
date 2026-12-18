import numpy as np
import pytest

from core.thin_sheet_fix import read_obj, recolor_rim, set_thickness, write_obj_vertices


def _sheet():
    # 2x2 quad front (z=+1 + bump) / back (z=-1 + bump), one rim wall on the x=0 edge
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    bump = np.array([0.0, 0.2, 0.4, 0.1])
    V = np.vstack([np.column_stack([xy, bump + 1.0]), np.column_stack([xy, bump - 1.0])])
    return V, bump


def test_set_thickness_keeps_midsurface():
    V, bump = _sheet()
    out = set_thickness(V, 0.3)
    n = 4
    assert np.allclose(out[:n, 2] - out[n:, 2], 0.3)
    assert np.allclose(0.5 * (out[:n, 2] + out[n:, 2]), bump)
    assert np.allclose(out[:, :2], V[:, :2])


def test_set_thickness_rejects_non_sheet():
    V, _ = _sheet()
    V[5, 0] += 0.5
    with pytest.raises(ValueError):
        set_thickness(V, 0.3)


def test_obj_roundtrip_only_vertices_change(tmp_path):
    V, _ = _sheet()
    p = tmp_path / "s.obj"
    lines = ["mtllib s.mtl"] + [f"v {x} {y} {z}" for x, y, z in V] + ["vt 0 0", "vt 1 0", "vt 1 1", "f 1/1 2/2 3/3"]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ln, V0, VT, FV, FT = read_obj(p)
    write_obj_vertices(ln, set_thickness(V0, 0.3), p)
    ln2, V1, VT1, FV1, FT1 = read_obj(p)
    assert ln2[0] == "mtllib s.mtl" and np.array_equal(FV, FV1) and np.array_equal(VT, VT1)
    assert np.allclose(V1[:4, 2] - V1[4:, 2], 0.3)


def test_recolor_rim_repaints_offcolour_edge_only():
    # front faces in the left half of the atlas, a rim strip of 4 walls along the top
    n = 4
    VT, FV, FT = [], [], []
    def add_tri(uv, fv):
        base = len(VT)
        VT.extend(uv)
        FT.append([base, base + 1, base + 2])
        FV.append(fv)
    add_tri([(0.0, 0.0), (0.5, 0.0), (0.5, 0.6)], [0, 1, 2])  # front face (not rim)
    for k in range(4):  # rim walls: mix front and back vertex ids
        u0, u1 = k * 0.25, (k + 1) * 0.25
        add_tri([(u0, 0.8), (u1, 0.8), (u1, 0.95)], [0, 1, n + 1])
        add_tri([(u0, 0.8), (u1, 0.95), (u0, 0.95)], [0, n + 1, n])
    VT, FV, FT = np.array(VT), np.array(FV), np.array(FT)
    h = w = 200
    tex = np.zeros((h, w, 4), np.uint8)
    tex[..., 3] = 255
    tex[..., :3] = (190, 166, 113)  # cream rim
    tex[0:45, 0:50, :3] = (150, 40, 40)  # red bleed on the first rim wall (top-left)
    tex[100:, :100, :3] = (200, 30, 30)  # red front face: must stay untouched
    out, info = recolor_rim(tex, VT, FV, FT, n, mode="outliers")
    assert info["repainted_texels"] > 0
    red_left = out[10:30, 5:45, :3].astype(int)
    assert np.all(np.abs(red_left - np.array([190, 166, 113])).max(axis=-1) < 25)
    assert np.array_equal(out[120:190, 5:90], tex[120:190, 5:90])


def test_round_edges_soft_lip():
    from core.thin_sheet_fix import round_edges, sheet_pairs_ok

    # 20 x 20 mm sheet on a 1 mm grid, 1 mm thick, rim joins the outline pairs
    xs, ys = np.meshgrid(np.arange(21.0), np.arange(21.0))
    n = xs.size
    top = np.column_stack([xs.ravel(), ys.ravel(), np.full(n, 0.5)])
    V = np.vstack([top, top * [1, 1, -1]])
    idx = np.arange(n).reshape(21, 21)
    F = [[idx[i, j], idx[i, j + 1], idx[i + 1, j]] for i in range(20) for j in range(20)]
    ring = list(idx[0, :]) + list(idx[1:, -1]) + list(idx[-1, -2::-1]) + list(idx[-2:0:-1, 0])
    for a, b in zip(ring, ring[1:] + ring[:1]):
        F += [[a, a + n, b], [b, a + n, b + n]]
    F = np.array(F)
    out, info = round_edges(V, F, radius_mm=2.0, edge_ratio=0.2)
    assert info["applied"] and sheet_pairs_ok(out)
    t = out[:n, 2] - out[n:, 2]
    assert abs(t[idx[0, 10]] - 0.2) < 1e-9  # thin lip on the outline
    assert abs(t[idx[10, 10]] - 1.0) < 1e-9  # full thickness inside
    assert 0.2 < t[idx[1, 10]] < 1.0  # rolls in between
    assert np.allclose(out[:, :2], V[:, :2])  # outline / size unchanged


def _grid_sheet(thick=1.0):
    xs, ys = np.meshgrid(np.arange(21.0), np.arange(21.0))
    n = xs.size
    top = np.column_stack([xs.ravel(), ys.ravel(), np.full(n, thick / 2)])
    V = np.vstack([top, top * [1, 1, -1]])
    idx = np.arange(n).reshape(21, 21)
    F = [[idx[i, j], idx[i, j + 1], idx[i + 1, j]] for i in range(20) for j in range(20)]
    ring = list(idx[0, :]) + list(idx[1:, -1]) + list(idx[-1, -2::-1]) + list(idx[-2:0:-1, 0])
    for a, b in zip(ring, ring[1:] + ring[:1]):
        F += [[a, a + n, b], [b, a + n, b + n]]
    return V, np.array(F), idx, n


def test_hem_edge_and_sheet_info(tmp_path):
    from core.thin_sheet_fix import round_edges, sheet_info

    V, F, idx, n = _grid_sheet(0.4)
    out, _ = round_edges(V, F, radius_mm=4.0, edge_ratio=1.6)  # towel hem: thicker than the body
    t = out[:n, 2] - out[n:, 2]
    assert abs(t[idx[0, 10]] - 0.64) < 1e-9 and abs(t[idx[10, 10]] - 0.4) < 1e-9
    p = tmp_path / "s.obj"
    lines = [f"v {x} {y} {z}" for x, y, z in out] + ["vt 0 0"] + [f"f {a+1}/1 {b+1}/1 {c+1}/1" for a, b, c in F]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    info = sheet_info(p)
    assert info["is_sheet"] and abs(info["thickness_mm"] - 0.4) < 1e-6 and abs(info["edge_mm"] - 0.64) < 1e-6


def test_rim_pass_not_repeated(tmp_path):
    import json as _json

    from core.thin_sheet_fix import _rim_already_done

    (tmp_path / "work").mkdir()
    assert not _rim_already_done(tmp_path)
    (tmp_path / "ui_run_config.yaml").write_text("multiface:\n  thin_rim_mode: perimeter\n", encoding="utf-8")
    assert _rim_already_done(tmp_path)  # pipeline already coloured the rim
    (tmp_path / "ui_run_config.yaml").unlink()
    (tmp_path / "work" / "thin_sheet_fix.json").write_text(_json.dumps({"rim": {"mode": "perimeter"}}), encoding="utf-8")
    assert _rim_already_done(tmp_path)
