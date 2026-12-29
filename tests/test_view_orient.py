"""Canonical first view: judged by a fake vision model (no network)."""
import json

import numpy as np
import pytest
from PIL import Image

from core import view_orient as vo
from core.obj_view_export import bake_glb_rotation
from tests.test_glb_upright import _write_glb



@pytest.fixture(autouse=True)
def _small_pictures(monkeypatch):
    monkeypatch.setattr(vo, "N_SAMPLES", 40_000)


CFG = {"metashape": {"view_auto_orient": True, "web_glb_turn_deg": "auto"}}


def _box(size, n=6):
    """Closed box surface (triangles) centred on the origin."""
    V, F = [], []
    g = np.linspace(-0.5, 0.5, n)
    for ax in range(3):
        for s in (-0.5, 0.5):
            a, b = np.meshgrid(g, g, indexing="ij")
            p = np.zeros((n * n, 3))
            p[:, ax], p[:, (ax + 1) % 3], p[:, (ax + 2) % 3] = s, a.ravel(), b.ravel()
            base = len(V) * n * n
            V.append(p)
            for i in range(n - 1):
                for j in range(n - 1):
                    k = base + i * n + j
                    F += [[k, k + n, k + 1], [k + 1, k + n, k + n + 1]]
    return np.vstack(V) * np.asarray(size, float), F


def _points(path):
    return vo.load_glb_surface(path)[0]


def _asker(pick):
    """Fake model: `pick(question, tiles)` gives the tile index (or None); counts the questions."""
    def ask(question, tiles):
        ask.calls += 1
        i = pick(question, tiles)
        return {"choice": "none" if i is None else "ABCDEF"[i], "reason": "vì thế"}
    ask.calls = 0
    return ask


def _out(tmp_path, size=(120, 0.4, 80)):
    (tmp_path / "work").mkdir()
    p = tmp_path / "x_textured.glb"
    V, F = _box(size)
    _write_glb(p, V, F)
    return p


def test_vote_needs_two_equal_answers_and_survives_shuffling():
    pics = {k: Image.new("RGB", (8, 8), (k, 0, 0)) for k in (10, 20, 30, 40)}
    ask = _asker(lambda q, t: next(i for i, im in enumerate(t) if im.getpixel((0, 0))[0] == 30))
    r = vo.vote(ask, "q", pics)
    assert r["value"] == 30 and r["agreed"] and ask.calls == 2
    n = iter((10, 20, 30))
    r = vo.vote(_asker(lambda q, t: (lambda w: next(i for i, im in enumerate(t) if im.getpixel((0, 0))[0] == w))(next(n))), "q", pics)
    assert r["value"] is None and not r["agreed"]


def test_sheet_turned_as_judged_and_reused_on_reexport(tmp_path, monkeypatch):
    p = _out(tmp_path)
    raw = p.read_bytes()
    monkeypatch.setattr(vo, "propose_view", lambda s, ask, flat, turns: {
        "R": np.vstack([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]).astype(float), "turn_deg": 90, "front": "+z", "votes": {},
        "up_known": True, "needs_review": False, "reason": "chữ xuôi"})
    v = vo.finalize_view_outputs(p, CFG, "thin-2sided", ask=_asker(lambda q, t: 0))
    ext = np.ptp(_points(p), axis=0)
    assert np.allclose(ext, [80, 120, 0.4], atol=0.01) and abs(_points(p)[:, 1].min()) < 1e-3
    assert v["orientation"]["source"] == "ai" and v["orientation"]["turn_deg"] == 90
    assert (tmp_path / vo.SHEET_NAME).is_file()
    posed = _points(p)
    p.write_bytes(raw)  # a re-export starts again from the raw pose: same axes, no new question
    ask = _asker(lambda q, t: 1 / 0)
    v = vo.finalize_view_outputs(p, CFG, "thin-2sided", ask=ask)
    assert v["orientation"]["reused"] and ask.calls == 0 and np.allclose(_points(p), posed, atol=1e-3)


def test_without_or_with_broken_ai_the_shape_pose_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(vo, "default_asker", lambda *a, **k: None)
    p = _out(tmp_path)
    v = vo.finalize_view_outputs(p, CFG, "thin-2sided")
    assert v["orientation"]["needs_review"] and np.allclose(np.ptp(_points(p), axis=0), [120, 80, 0.4], atol=0.01)
    (tmp_path / "work" / vo.STATE_NAME).unlink()

    def broken(q, t):
        raise RuntimeError("HTTP 429")
    v = vo.finalize_view_outputs(p, CFG, "thin-2sided", ask=broken)
    assert v["orientation"]["needs_review"] and "429" in v["orientation"]["reason"]


def test_sheet_is_turned_over_only_when_unanimous():
    P, F = _box((120, 80, 0.4))
    s = vo.sample_surface(P, None, np.array(F), None, n=20000)

    def run(front_votes):
        it = iter(front_votes)
        seen = []

        def fake_vote(ask, q, options, seed=0, rounds=3):
            if q == vo._Q_UP:
                return {"value": 0, "agreed": True, "votes": [0, 0], "reason": ""}
            v = next(it)
            seen.append(v)
            return {"value": v[-1], "agreed": True, "votes": v, "reason": ""}
        orig, vo.vote = vo.vote, fake_vote
        try:
            return vo.propose_view(s, None, flat=True)["front"]
        finally:
            vo.vote = orig
    assert run([["-z", "-z"]]) == "-z"
    assert run([["-z", "+z", "-z"], ["-z"], ["-z"]]) == "-z"  # split, then clear
    assert run([["-z", "+z", "-z"], ["+z"], ["-z"]]) == "+z"  # a coin toss: stays as scanned


def test_end_views_of_a_long_object_are_not_offered():
    P, F = _box((1000, 30, 40))
    s = vo.sample_surface(P, None, np.array(F), None, n=20000)
    counts = []
    vo.propose_view(s, _asker(lambda q, t: counts.append(len(t)) or 0), flat=False)
    assert counts[0] == 4  # +-x (end on) dropped


def test_solid_is_levelled_on_its_flat_base_only():
    P, F = _box((60, 90, 60), n=30)
    a = np.radians(20)
    T = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    s = vo.sample_surface(P @ T.T, None, np.array(F), None, n=60000)
    L, tilt = vo.level_on_base(s[0], s[2])
    assert abs(tilt - 20) < 0.2 and abs(np.ptp(s[0] @ L.T, axis=0)[1] - 90) < 0.5
    rng = np.random.default_rng(0)
    ball = rng.normal(size=(60000, 3))
    ball /= np.linalg.norm(ball, axis=1)[:, None]
    assert vo.level_on_base(ball, ball)[1] == 0.0


def test_manual_turn_is_remembered(tmp_path, monkeypatch):
    monkeypatch.setattr(vo, "default_asker", lambda *a, **k: None)
    p = _out(tmp_path)
    raw = p.read_bytes()
    vo.finalize_view_outputs(p, CFG, "thin-2sided")
    vo.turn_output(tmp_path, 90)
    assert np.allclose(np.ptp(_points(p), axis=0), [80, 120, 0.4], atol=0.01)
    posed = _points(p)
    p.write_bytes(raw)
    v = vo.finalize_view_outputs(p, CFG, "thin-2sided")
    assert np.allclose(_points(p), posed, atol=1e-3) and not v["orientation"]["needs_review"]


def test_fixed_turn_never_asks(tmp_path):
    p = _out(tmp_path)
    ask = _asker(lambda q, t: 0)
    vo.finalize_view_outputs(p, {"metashape": {"view_auto_orient": True, "web_glb_turn_deg": 90}}, "thin-2sided", ask=ask)
    assert ask.calls == 0 and np.allclose(np.ptp(_points(p), axis=0), [80, 120, 0.4], atol=0.01)


def test_bake_folds_in_the_node_rotation(tmp_path):
    p = _out(tmp_path, size=(120, 40, 80))
    import struct
    raw = p.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    g = json.loads(raw[20 : 20 + n])
    g["nodes"][0]["rotation"] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    j = json.dumps(g).encode()
    j += b" " * (-len(j) % 4)
    rest = raw[20 + n :]
    p.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(j) + len(rest)) + struct.pack("<I4s", len(j), b"JSON") + j + rest)
    before = np.ptp(_points(p), axis=0)
    bake_glb_rotation(p, np.eye(3))
    assert np.allclose(before, [120, 80, 40], atol=0.01) and np.allclose(np.ptp(_points(p), axis=0), before, atol=0.01)
    assert b'"rotation"' not in p.read_bytes()[:2000]


def test_a_slanted_rod_is_laid_along_the_screen_but_a_standing_one_is_kept(tmp_path, monkeypatch):
    """6526KL685: a needle pointing at the viewer showed half its length."""
    monkeypatch.setattr(vo, "default_asker", lambda *a, **k: None)
    (tmp_path / "work").mkdir()
    V, F = _box((116, 3, 2))
    d = np.array([0.45, 0.25, 0.86]) / np.linalg.norm([0.45, 0.25, 0.86])
    p = tmp_path / "x_textured.glb"
    _write_glb(p, V @ vo._tilt_between(np.array([1.0, 0, 0]), d).T, F)
    v = vo.finalize_view_outputs(p, CFG, "rigid-multiface")
    assert np.ptp(_points(p), axis=0)[0] > 115 and v["orientation"]["laid_deg"] > 50
    assert vo.lay_long_axis(V[:, [1, 0, 2]])[1] == 0.0  # standing
    assert vo.lay_long_axis(_box((60, 30, 20))[0])[1] == 0.0  # not a rod
