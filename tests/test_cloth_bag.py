"""Cloth-bag merge (core/cloth_bag): geometry helpers on synthetic bags, dispatch and panel preset."""
import numpy as np
import pytest

from core.artifact_presets import apply_preset_config, get_preset, resolve_preset_mode
from core.cloth_bag import base, body, match, qa
from core.cloth_bag.common import (HALF_GIRTH, Bag, ClothBagError, adjacency, clean, edge_key, edges, fill, fit_similarity, loops,
                                   mouth_and_foot, read_obj, slice_mesh)
from core.cloth_bag.merge import _write_obj, zip_oriented


def tube(nu=120, nz=40, h=4.0, a=2.0, b=0.5):
    """Open elliptic tube with outward faces."""
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    V = np.vstack([np.c_[a * np.cos(u), b * np.sin(u), np.full(nu, z)] for z in np.linspace(0, h, nz)])
    i = np.arange(nu)
    F = []
    for k in range(nz - 1):
        p, q, r, s = k * nu + i, k * nu + (i + 1) % nu, (k + 1) * nu + i, (k + 1) * nu + (i + 1) % nu
        F += [np.c_[p, q, s], np.c_[p, s, r]]
    return V, np.vstack(F).astype(np.int64)


def test_perimeter_coordinate_is_monotonic_and_closed():
    bag = Bag(ax=1.3)
    u = np.linspace(-np.pi / 2 + 0.01, 1.5 * np.pi - 0.01, 400)
    s, r, d = bag.coords(np.c_[2 * np.cos(u), 0.5 * np.sin(u), np.ones(400)])
    jumps = np.diff(s)
    assert (jumps < 0).sum() <= 1 and s.min() >= 0 and s.max() <= bag.per + 1e-9
    assert np.allclose(np.linalg.norm(d, axis=1), 1) and (r > 0).all()


def test_slice_fill_and_loops_keep_a_clean_mesh():
    V, F = tube()
    V1, F1 = clean(*slice_mesh(V, F, V[:, 2] - 1.03))
    assert abs(V1[:, 2].min() - 1.03) < 1e-6
    top, low = mouth_and_foot(V1, F1)
    assert V1[top][:, 2].min() > 3.9 and np.allclose(V1[low][:, 2], 1.03)
    hole = np.ones(len(F1), bool)
    hole[np.where((np.abs(V1[F1].mean(1) - [0, 0.5, 2.5]) < [0.15, 0.1, 0.15]).all(1))[0]] = False
    assert not hole.all()
    V2, F2, n = fill(V1, F1[hole], 0.8, 0.05)
    assert n == 1 and len(loops(F2)) == 2
    _, c = np.unique(edge_key(np.sort(edges(F2), 1)), return_counts=True)
    assert c.max() == 2


def test_zip_joins_two_loops_without_gaps():
    V, F = tube()
    top, low = mouth_and_foot(V, F)
    W, G = tube(nu=77, nz=3)
    other = mouth_and_foot(W, G)[0]

    def ang(P):
        return np.arctan2(P[:, 1] / 0.5, P[:, 0] / 2) % (2 * np.pi)

    T, own = zip_oriented(F, low, ang(V[low]), other, ang(W[other]), 2 * np.pi, len(V))
    assert len(T) == len(low) + len(other) and np.isin(own, low).all()
    A = np.vstack([F, T])
    _, c = np.unique(edge_key(np.sort(edges(A), 1)), return_counts=True)
    assert c.max() == 2
    e = edge_key(edges(A))
    assert len(np.unique(e)) == len(e)  # consistent winding


def test_table_frame_recovers_pose_and_normalises_girth():
    rng = np.random.default_rng(1)
    V, _ = tube(nu=300, nz=120, h=9, a=5, b=1.2)
    table = np.c_[rng.uniform(-9, 9, (4000, 2)), rng.normal(0, 0.002, 4000)]
    cams = np.c_[12 * np.cos(np.arange(20)), 12 * np.sin(np.arange(20)), np.full(20, 8.0)]
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    Q *= np.sign(np.linalg.det(Q))
    T = body.table_frame(V @ Q.T + 3, table @ Q.T + 3, cams @ Q.T + 3)
    L = (V @ Q.T + 3) @ T[:3, :3].T + T[:3, 3]
    h = np.percentile(L[:, 2], 99.9)
    assert abs(L[:, 2].min()) < 0.02 and np.linalg.det(T[:3, :3]) > 0
    assert body.half_girth(L, h, band=0.01) == pytest.approx(HALF_GIRTH, rel=0.02)
    assert np.ptp(L[:, 0]) > 3 * np.ptp(L[:, 1]) and abs(L[:, :2].mean(0)).max() < 0.05


def test_pose_similarity_survives_outliers_and_rejects_noise():
    rng = np.random.default_rng(2)
    A = rng.uniform(-2, 2, (400, 3))
    R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    R *= np.sign(np.linalg.det(R))
    B = 1.3 * A @ R.T + [1, 2, 3] + rng.normal(0, 0.02, A.shape)
    B[:240] = rng.uniform(-3, 3, (240, 3))
    S, n, _ = match._ransac_similarity(A, B, 1.3, iters=3000)
    assert n >= 150 and np.allclose(S[:3, :3], 1.3 * R, atol=0.03)
    with pytest.raises(ClothBagError):
        match._ransac_similarity(A[:40], B[:40], 1.3)
    k, R2, t = fit_similarity(A, 2 * A @ R.T + 1)
    assert k == pytest.approx(2) and np.allclose(R2, R) and np.allclose(t, 1)


def test_obj_roundtrip(tmp_path):
    V, F = tube(nu=12, nz=3)
    uv = np.random.default_rng(0).random((len(V), 2))
    p = tmp_path / "a.obj"
    _write_obj(p, "a.mtl", V, uv, [("m1", F[:10], F[:10]), ("m2", F[10:], F[10:])])
    V2, T2, F2, FT2, M = read_obj(p)
    assert np.allclose(V2, V, atol=1e-4) and np.allclose(T2, uv, atol=1e-5) and (F2 == F).all() and (FT2 == F).all()
    assert (M[:10] == "m1").all() and (M[10:] == "m2").all()


def good_metrics():
    return {"align": {"pose_1": {"photos": 100, "aligned": 100}}, "match": {"inliers": 600}, "flow": {"wall_correlation": 0.7},
            "seam": {"seam_reliable": 0.6}, "base": {"base_stretch_p1_p50_p99": [0.8, 1.0, 1.7]},
            "merge": {"nonmanifold_edges": 0, "inner_photo_share": 0.8},
            "silhouette": {"evaluated_cameras": 20, "median_iou": 0.97, "min_iou": 0.9}}


def test_quality_warnings_only_when_needed():
    assert qa.quality_warnings(good_metrics()) == []
    m = good_metrics()
    m["silhouette"]["median_iou"] = 0.8
    m["match"]["inliers"] = 90
    assert len(qa.quality_warnings(m)) == 2


def test_preset_turns_the_merge_on_and_default_stays_off(tmp_path, monkeypatch):
    import core.cloth_bag.pipeline as pipe
    from core.state import HARNESS_ROOT, load_config
    from core.stl_free_orchestrator import run_stl_free_pipeline

    cfg = load_config(HARNESS_ROOT / "config.yaml")
    assert cfg["multiface"]["photo_only_merge"] != "cloth-bag"
    assert resolve_preset_mode("cloth-bag", has_stl=False) == "photo-only-soft" and get_preset("cloth-bag")["size_label"]
    seen = {}
    monkeypatch.setattr(pipe, "run_cloth_bag_pipeline", lambda poses, out, c, **kw: seen.update(kw, poses=poses) or {"status": "SUCCESS"})
    poses = [{"pose_id": "pose_1"}, {"pose_id": "pose_2"}]
    run_stl_free_pipeline(poses, tmp_path, apply_preset_config(cfg, "cloth-bag"), target_size_mm=340)
    assert seen["target_size_mm"] == 340 and seen["poses"] is poses


def test_pipeline_refuses_missing_masks(tmp_path):
    from core.cloth_bag.pipeline import run_cloth_bag_pipeline

    with pytest.raises(ValueError, match="mask"):
        run_cloth_bag_pipeline([{"pose_id": "pose_1", "masks_dir": "x"}, {"pose_id": "pose_2"}], tmp_path, {})


def test_adjacency_is_row_normalised():
    V, F = tube(nu=10, nz=3)
    assert np.allclose(np.asarray(adjacency(F, len(V)).sum(1)).ravel(), 1)


def test_plain_cloth_follows_the_marks_around_it():
    """Cells without pattern prefer a random place; a few clear marks must carry them along."""
    rng = np.random.default_rng(3)
    cost = -rng.uniform(0, 0.15, (8, 40, 23, 23))
    cost[4, ::8, 13, 9] = -0.9
    lab = match._agree(cost, match.BEND, match.JUMP)
    assert (np.abs(lab - [13, 9]).max(-1) <= 1).mean() > 0.95


def test_agreement_still_allows_a_slip_at_a_corner():
    cost = np.zeros((1, 40, 23, 23))
    cost[0, :20, 4, 11] = -0.9
    cost[0, 20:, 18, 11] = -0.9
    lab = match._agree(cost, match.BEND, match.JUMP)[0, :, 0]
    assert (lab[:20] == 4).all() and (lab[20:] == 18).all()


def test_base_is_cut_off_even_when_a_bridge_crosses_the_cut():
    nu, nz = 60, 30
    V, F = tube(nu, nz)
    path = 9 * nu + np.arange(nu)
    assert len(base._cut_along(V, F, path)) == 9 * 2 * nu
    a, b = F[2 * nu * 7], F[2 * nu * 11]             # loose thread next to the cut: a prism between two removed triangles
    keep = np.ones(len(F), bool)
    keep[[2 * nu * 7, 2 * nu * 11]] = False
    b = b[::-1]
    T = [[a[i], a[(i + 1) % 3], b[(i + 1) % 3]] for i in range(3)] + [[a[i], b[(i + 1) % 3], b[i]] for i in range(3)]
    G = base._cut_along(V, np.vstack([F[keep], T]), path)
    z = V[G].mean(1)[:, 2]
    low = V[F].mean(1)[:, 2] < V[path[0], 2]
    assert abs(len(G) - low.sum()) < 10 and (z < V[path[0], 2]).mean() > 0.99


def test_hanging_cord_is_kept_and_specks_are_not():
    rng = np.random.default_rng(1)
    wall = np.c_[np.full(4000, 2.0), rng.uniform(-0.5, 0.5, 4000), rng.uniform(1, 3, 4000)]
    u = np.linspace(0, np.pi, 1500)
    cord = np.c_[2.0 + 0.3 * np.sin(u), np.zeros(1500), 2 + 0.5 * np.cos(u)] + rng.normal(0, 0.004, (1500, 3))
    speck = [2.6, 0, 1.2] + rng.normal(0, 0.004, (200, 3))
    P = np.vstack([wall, cord, speck])
    out = P[:, 0] > 2.05
    keep = body._cords(P, out, ~out)
    assert (keep[4000:5500] == out[4000:5500]).all() and not keep[:4000].any() and not keep[5500:].any()


def test_cord_does_not_change_the_measured_width():
    V, _ = tube(nu=400, nz=400)
    z = np.linspace(1.9, 2.1, 300)
    W = np.vstack([V, np.c_[np.full(300, 2.6), np.zeros(300), z]])
    assert body.half_girth(W, 4.0, band=0.01) == pytest.approx(body.half_girth(V, 4.0, band=0.01), rel=0.005)
