"""Virtual bench + P0/P1a/P3a (rigid-multiface) on a small procedural textured object."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from core.multipose_consistency import (
    colour_pair_stats,
    evaluate_multipose,
    load_stl,
    load_views,
    stl_raycaster,
)
from core.pose_exposure import harmonize_pose_photos, solve_pose_gains
from core.raycast_camera import (
    MeshRaycaster,
    camera_ray_grid,
    extract_contour_points,
    mask_signed_distance,
    sample_grid_bilinear,
    silhouette_mask,
)
from core.silhouette_qa import project_points_metashape
from core.silhouette_refine import refine_pose_by_silhouette
from core.synthetic_bench import BenchConfig, TexturedMesh, build_bench_case, perturb_similarity, pose_error

SENSOR = dict(width=320, height=240, f=380.0, cx=2.0, cy=-1.5, b1=0.3, b2=0.1, k1=-0.06, k2=0.03, k3=0.0, k4=0.0, p1=2e-4, p2=-1e-4)


def _textured_blob() -> TexturedMesh:
    import trimesh

    m = trimesh.creation.icosphere(subdivisions=3, radius=40.0)
    v = np.asarray(m.vertices, dtype=np.float64) * np.array([1.4, 1.0, 0.8])  # asymmetric ellipsoid
    v[:, 0] += 6.0 * np.sin(v[:, 2] / 9.0)
    d = v / np.linalg.norm(v, axis=1, keepdims=True)
    uv = np.stack([0.5 + np.arctan2(d[:, 1], d[:, 0]) / (2 * math.pi), 0.5 + np.arcsin(np.clip(d[:, 2], -1, 1)) / math.pi], axis=1)
    rng = np.random.default_rng(0)
    from scipy import ndimage

    tex = np.stack([ndimage.gaussian_filter(rng.random((256, 256)), 2.0) for _ in range(3)], axis=2)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    return TexturedMesh(v, np.asarray(m.faces, dtype=np.int64), uv, 0.25 + 0.6 * tex)


@pytest.fixture(scope="module")
def bench_case(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("bench") / "blob"
    cfg = BenchConfig(width=320, height=240, hfov_deg=50.0, n_poses=2, ring_elevations_deg=[20.0, 50.0], cams_per_ring=6,
                      n_bad_cameras=1, bad_camera_rot_deg=2.0, tie_points=1500, seed=3)
    truth = build_bench_case(_textured_blob(), out, cfg, name="blob")
    return truth


def test_ray_grid_inverts_metashape_projection() -> None:
    d, w, h = camera_ray_grid(SENSOR, 1.0)
    u, v, _ = project_points_metashape(d * 300.0, np.eye(3), np.zeros(3), SENSOR)
    jj, ii = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    assert np.abs(u - jj.ravel()).max() < 1e-6
    assert np.abs(v - ii.ravel()).max() < 1e-6


def test_contour_points_are_subpixel_on_sphere() -> None:
    import trimesh

    s = dict(SENSOR, k1=0.0, k2=0.0, p1=0.0, p2=0.0, b1=0.0, b2=0.0)
    m = trimesh.creation.icosphere(subdivisions=5, radius=30.0)
    rc = MeshRaycaster()
    rc.add_mesh(m.vertices, m.faces)
    c = np.array([0.0, 0.0, -200.0])
    pts, uv = extract_contour_points(rc, np.eye(3), c, s, scale=0.5)
    assert len(pts) > 50
    r = np.hypot(uv[:, 0] - 160 - s["cx"], uv[:, 1] - 120 - s["cy"])
    r_true = s["f"] * math.tan(math.asin(30.0 / 200.0))
    assert abs(float(np.mean(r - r_true))) < 0.1
    full = silhouette_mask(rc, np.eye(3), c, s, 1.0)
    sd = mask_signed_distance(full)
    assert float(np.median(np.abs(sample_grid_bilinear(sd, uv[:, 0], uv[:, 1])))) < 0.35


def test_bench_writes_pipeline_layout(bench_case: dict) -> None:
    assert len(bench_case["poses"]) == 2
    p = bench_case["poses"][0]
    data = json.loads((Path(p["dir"]) / "cameras.json").read_text(encoding="utf-8"))
    cam = data["cameras"][0]
    for k in ("label", "enabled", "aligned", "sensor_key", "photo_path", "mask_path", "transform_c2w"):
        assert k in cam
    assert Path(cam["photo_path"]).is_file() and Path(cam["mask_path"]).is_file()
    assert (Path(p["dir"]) / "tie_points.ply").is_file()
    assert Path(bench_case["stl_path"]).is_file()


def test_m1_edge_error_small_at_truth_and_grows_with_pose_error(bench_case: dict) -> None:
    stl = Path(bench_case["stl_path"])
    poses = [(p["pose_id"], Path(p["dir"]) / "cameras.json", np.array(p["T_ms_to_stl_gt"])) for p in bench_case["poses"]]
    excl = {p["pose_id"]: p["bad_cameras"] for p in bench_case["poses"]}
    rep = evaluate_multipose(stl, poses, exclude=excl, n_points=8000, do_m2=False)
    assert rep["summary"]["m1_median_px"] < 0.35
    V, _ = load_stl(stl)
    T_bad = perturb_similarity(poses[1][2], 1.5, 2.0, 0.0, V.mean(axis=0), np.random.default_rng(1))
    rep2 = evaluate_multipose(stl, [poses[0], (poses[1][0], poses[1][1], T_bad)], exclude=excl, n_points=8000, do_m2=False, do_m3=False)
    assert rep2["poses"][poses[1][0]]["m1_edge"]["median_px"] > 3 * rep["summary"]["m1_median_px"]


def test_p1a_recovers_perturbed_pose_and_flags_drifted_camera(bench_case: dict) -> None:
    stl = Path(bench_case["stl_path"])
    V, F = load_stl(stl)
    rc = stl_raycaster(V, F)
    lo, hi = V.min(axis=0), V.max(axis=0)
    p = bench_case["poses"][1]
    T_gt = np.array(p["T_ms_to_stl_gt"])
    T0 = perturb_similarity(T_gt, 1.0, 1.5, 0.4, 0.5 * (lo + hi), np.random.default_rng(4))
    err0 = pose_error(T0, T_gt, V)["surface_mean_mm"]
    res = refine_pose_by_silhouette(rc, load_views(Path(p["dir"]) / "cameras.json"), T0, 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo)))
    assert res["applied"]
    err1 = pose_error(res["T"], T_gt, V)["surface_mean_mm"]
    assert err1 < 0.15 * err0
    assert set(p["bad_cameras"]) <= set(res["rejected_cameras"])


def test_p1a_keeps_pose_when_no_gain(bench_case: dict) -> None:
    stl = Path(bench_case["stl_path"])
    V, F = load_stl(stl)
    lo, hi = V.min(axis=0), V.max(axis=0)
    p = bench_case["poses"][0]
    T_gt = np.array(p["T_ms_to_stl_gt"])
    views = [v for v in load_views(Path(p["dir"]) / "cameras.json") if v.label not in p["bad_cameras"]]
    res = refine_pose_by_silhouette(stl_raycaster(V, F), views, T_gt, 0.5 * (lo + hi), 0.5 * float(np.linalg.norm(hi - lo)))
    assert not res["applied"]
    assert np.allclose(res["T"], T_gt)


def test_m3_and_p3a_recover_injected_exposure(bench_case: dict, tmp_path: Path) -> None:
    stl = Path(bench_case["stl_path"])
    poses = [(p["pose_id"], Path(p["dir"]) / "cameras.json", np.array(p["T_ms_to_stl_gt"])) for p in bench_case["poses"]]
    excl = {p["pose_id"]: p["bad_cameras"] for p in bench_case["poses"]}
    rep = evaluate_multipose(stl, poses, exclude=excl, n_points=8000, do_m1=False, do_m2=False)
    stats = {k: v["m3_colour"] for k, v in rep["pairs"].items()}
    sol = solve_pose_gains([p[0] for p in poses], stats)
    g = {p["pose_id"]: p["exposure_gain"] for p in bench_case["poses"]}
    a, b = poses[0][0], poses[1][0]
    # residual exposure step clearly smaller than the injected one (bench lighting is harsher than a
    # light tent: flipping changes shading, so exact recovery is not expected)
    assert abs(math.log((g[b] * sol["gains"][b]) / (g[a] * sol["gains"][a]))) < 0.75 * abs(math.log(g[b] / g[a])) + 0.02
    for wb in sol["wb_rgb"].values():
        assert all(0.96 - 1e-9 <= x <= 1.04 + 1e-9 for x in wb)
    hj = tmp_path / "cams_h.json"
    r = harmonize_pose_photos(poses[1][1], sol["gains"][b], sol["wb_rgb"][b], tmp_path / "h", hj)
    assert r["photos"] == len(json.loads(poses[1][1].read_text())["cameras"])
    assert all(Path(c["photo_path"]).is_file() for c in json.loads(hj.read_text())["cameras"])


def test_solve_pose_gains_exact_ratios() -> None:
    lg = {"p1": 0.0, "p2": math.log(1.2), "p3": math.log(0.8)}
    stats = {}
    for a, b in (("p1", "p2"), ("p1", "p3"), ("p2", "p3")):
        r = lg[b] - lg[a]
        stats[f"{a}|{b}"] = {"n_points": 5000, "log_lum_ratio_b_over_a": r, "log_rgb_ratio_b_over_a": [r + 0.02, r, r - 0.02]}
    sol = solve_pose_gains(["p1", "p2", "p3"], stats, reference="p1")
    assert sol["gains"]["p1"] == pytest.approx(1.0, abs=1e-6)
    assert sol["gains"]["p2"] == pytest.approx(1 / 1.2, rel=1e-4)
    assert sol["gains"]["p3"] == pytest.approx(1 / 0.8, rel=1e-4)
    assert all(0.96 <= x <= 1.04 for x in sol["wb_rgb"]["p2"])
    assert solve_pose_gains(["p1"], {})["applied"] is False


def test_colour_pair_stats_needs_overlap() -> None:
    empty = {"rgb": np.zeros((10, 3)), "seen": np.zeros(10, dtype=bool)}
    assert colour_pair_stats(empty, empty)["n_points"] == 0


def test_bulk_disable_guard() -> None:
    from core.multiface_orchestrator import cap_bulk_camera_disable

    assert cap_bulk_camera_disable(["a", "b"], 10) == ["a", "b"]
    assert cap_bulk_camera_disable([f"c{i}" for i in range(30)], 30) == []
    assert cap_bulk_camera_disable(["a"], None) == ["a"]


def test_agisoft_export_ignores_over_flagged_audit(tmp_path: Path) -> None:
    from core.agisoft_export import _bad_cameras

    p = tmp_path / "camera_iou.json"
    p.write_text(json.dumps({"audited_cameras": 30, "bad_cameras": [f"c{i}" for i in range(30)]}))
    assert _bad_cameras(p) == []
    p.write_text(json.dumps({"audited_cameras": 30, "bad_cameras": ["c1", "c2"]}))
    assert _bad_cameras(p) == ["c1", "c2"]


def test_pipeline_hook_is_off_and_safe(tmp_path: Path, bench_case: dict) -> None:
    from core.rigid_multipose import run_rigid_multipose_steps

    cfg = {"multiface": {"rigid_silhouette_refine": False, "rigid_exposure_harmonize": False, "rigid_consistency_report": False}}
    assert run_rigid_multipose_steps([{"pose_id": "x"}], Path("missing.stl"), tmp_path, cfg) == {}
    bad = run_rigid_multipose_steps([{"pose_id": "x", "cameras_json": "nope", "T_ms_to_stl_path": "nope"}], Path("missing.stl"), tmp_path,
                                    {"multiface": {"rigid_consistency_report": True}})
    assert "error" in bad


def test_pipeline_hook_refines_and_maps_photos(tmp_path: Path, bench_case: dict) -> None:
    from core.rigid_multipose import run_rigid_multipose_steps

    stl = Path(bench_case["stl_path"])
    V, _ = load_stl(stl)
    prs = []
    for i, p in enumerate(bench_case["poses"]):
        wd = tmp_path / p["pose_id"]
        wd.mkdir()
        T = np.array(p["T_ms_to_stl_gt"])
        if i == 1:
            T = perturb_similarity(T, 0.8, 1.5, 0.0, V.mean(axis=0), np.random.default_rng(9))
        np.save(wd / "T_ms_to_stl.npy", T)
        prs.append({"pose_id": p["pose_id"], "work_dir": wd, "cameras_json": Path(p["dir"]) / "cameras.json",
                    "T_ms_to_stl_path": wd / "T_ms_to_stl.npy", "reg_metrics": {"silhouette_audit": {"bad_cameras": []}}})
    cfg = {"multiface": {"rigid_silhouette_refine": True, "rigid_exposure_harmonize": True, "rigid_consistency_report": True}}
    info = run_rigid_multipose_steps(prs, stl, tmp_path, cfg)
    assert "error" not in info, info
    assert info["silhouette_refine"][prs[1]["pose_id"]]["applied"]
    assert (tmp_path / prs[1]["pose_id"] / "T_ms_to_stl_tiepoints.npy").is_file()
    T_new = np.load(prs[1]["T_ms_to_stl_path"])
    assert pose_error(T_new, np.array(bench_case["poses"][1]["T_ms_to_stl_gt"]), V)["surface_mean_mm"] < 0.3
    assert (tmp_path / "multipose_consistency.json").is_file()
    assert prs[0].get("photo_map") and all(Path(v).is_file() for v in prs[0]["photo_map"].values())


def test_axial_lock_abstains_on_asymmetric_object(bench_case: dict) -> None:
    from core.axisym_photo import lock_axial_rotation

    stl = Path(bench_case["stl_path"])
    V, F = load_stl(stl)
    poses = [(p["pose_id"], load_views(Path(p["dir"]) / "cameras.json"), np.array(p["T_ms_to_stl_gt"])) for p in bench_case["poses"]]
    r = lock_axial_rotation(stl_raycaster(V, F), V, F, poses, n_points=8000)
    assert r["applied"] is False  # never rotates a flip without a clear photo-detail peak


def test_axial_scan_finds_known_rotation() -> None:
    from core.axisym_photo import azimuth_scan, local_detail
    from core.axisym_refine import _rot_about

    rng = np.random.default_rng(0)
    th = rng.uniform(0, 2 * np.pi, 40000)
    z = rng.uniform(0, 100, 40000)
    pts = np.stack([50 * np.cos(th), 50 * np.sin(th), z], axis=1)  # cylinder, axis z
    blobs = np.stack([rng.uniform(-np.pi, np.pi, 300), rng.uniform(0, 100, 300), rng.normal(size=300)], axis=1)

    def pattern(p: np.ndarray) -> np.ndarray:  # random, non-repeating decoration
        phi = np.arctan2(p[:, 1], p[:, 0])
        dphi = (phi[:, None] - blobs[None, :, 0] + np.pi) % (2 * np.pi) - np.pi
        return (np.exp(-((50 * dphi) ** 2 + (p[:, 2:3] - blobs[None, :, 1]) ** 2) / 18.0) * blobs[None, :, 2]).sum(axis=1)

    ref = pattern(pts)
    D = _rot_about(np.array([0, 0, 1.0]), np.zeros(3), 33.0)
    k = pattern(pts @ np.linalg.inv(D)[:3, :3].T)  # pose k painted rotated by +33 deg
    seen = np.ones(len(pts), dtype=bool)
    r = azimuth_scan(pts, local_detail(pts, ref, seen), seen, local_detail(pts, k, seen), seen, np.array([0, 0, 1.0]), np.zeros(3), 3.0)
    assert abs(abs(r["theta_deg"]) - 33.0) < 1.0
    assert r["corr_best"] > 0.4 and r["corr_best"] - r["corr_second_peak"] > 0.1
