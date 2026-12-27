"""Cameras from turntable dots + where the object was in every photo (6700-kl859)."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core.dot_resection import camera_to_world, project, resect
from core.object_motion import Outline, fit_photos, hull_mesh, main_axes, match_flip
from core.raycast_camera import MeshRaycaster, mask_signed_distance

LENS = np.array([900.0, 0, 0, 0, 0, 0, 0, 0])
W, H = 640, 480


def _camera(az, el, dist=400.0):
    a, e = np.radians(az), np.radians(el)
    c = dist * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    z = -c / np.linalg.norm(c)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.stack([x, np.cross(z, x), z], 1), c
    return M


def _wedge():
    """Closed, asymmetric body (thick handle, thin blade bent to one side)."""
    import trimesh

    a = trimesh.creation.box((70, 16, 12))
    b = trimesh.creation.box((60, 26, 4), trimesh.transformations.translation_matrix((60, 9, 3)))
    m = trimesh.util.concatenate([a, b])
    return np.asarray(m.vertices, float), np.asarray(m.faces)


def _views(v, f, moves, els=(2, 40, 65)):
    rc = MeshRaycaster()
    rc.add_mesh(v, f)
    sensor = dict(zip(("f", "cx", "cy", "k1", "k2", "k3", "p1", "p2"), map(float, LENS)), width=W, height=H)
    out = []
    for i, T in enumerate(moves):
        M = _camera(i * 360.0 / 12, els[i // 12 % len(els)])
        C = T @ M  # camera seen from the object
        m = rc.render_camera(C[:3, :3], C[:3, 3], sensor, 1.0)["geometry_ids"] >= 0
        out.append(Outline(f"p{i:02d}", M, sensor, mask_signed_distance(m).astype(np.float32), 0, 0, 1.0))
    return out


def _move(deg, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_rotvec(np.radians(deg)).as_matrix(), t
    return T


def test_hull_and_creeping_object_are_recovered():
    v, f = _wedge()
    still = _views(v, f, [np.eye(4)] * 36)
    hv, hf = hull_mesh(still, np.array([v.min(0) - 8, v.max(0) + 8]), np.eye(3), 1.5, tolerate=0)
    assert np.allclose(hv.min(0), v.min(0), atol=2.5) and np.allclose(hv.max(0), v.max(0), atol=2.5)
    n = np.cross(hv[hf[:, 1]] - hv[hf[:, 0]], hv[hf[:, 2]] - hv[hf[:, 0]])
    assert (n * hv[hf[:, 0]]).sum() > 0  # faces look outwards

    # the object slides between photo 17 and 18
    true = [_move([0, 0, 1], [1, 0, 0])] * 18 + [_move([0, 2, -4], [4, -3, 1])] * 18
    rc = MeshRaycaster()
    rc.add_mesh(v, f)
    got, err = fit_photos(rc, _views(v, f, true), [np.eye(4)] * 36, v.mean(0), 40.0, iters=20)
    assert np.median(err) < 0.6
    d = [np.linalg.norm((g @ np.r_[v.mean(0), 1] - t @ np.r_[v.mean(0), 1])[:3]) for g, t in zip(got, true)]
    assert np.median(d) < 0.5 and np.max(d) < 2.0


def test_flip_is_found_from_shape():
    v, f = _wedge()
    import trimesh

    p = trimesh.sample.sample_surface(trimesh.Trimesh(v, f, process=False), 6000, seed=1)[0]
    T = _move([170, 10, 30], [30, -20, 5])
    q = (p - T[:3, 3]) @ T[:3, :3]
    e, G = match_flip(p, q, spin_deg=30.0, n=2500)[0]
    assert np.abs(q @ G[:3, :3].T + G[:3, 3] - p).max() < 1.5


def test_photo_is_placed_by_its_dots():
    rng = np.random.default_rng(4)
    a = rng.uniform(0, 2 * np.pi, 16)
    r = rng.uniform(60, 130, 16)
    X = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(16)], 1)

    def rvt(M):
        R = M[:3, :3].T
        return Rotation.from_matrix(R).as_rotvec(), -R @ M[:3, 3]

    M = _camera(133, 41)
    uv, front = project(X, *rvt(M), LENS, (W, H))
    uv = uv[front & (uv > 0).all(1) & (uv < (W, H)).all(1)] + rng.normal(0, 0.15, (0 + int((front & (uv > 0).all(1) & (uv < (W, H)).all(1)).sum()), 2))
    got = resect(X, uv, [rvt(_camera(0, 44))], np.array([0, 0, 1.0]), X.mean(0) * [1, 1, 0], LENS, (W, H))
    assert got is not None
    C = camera_to_world(np.r_[got["rv"], got["t"]])
    assert np.linalg.norm(C[:3, 3] - M[:3, 3]) < 4.0


def test_main_axes_right_handed():
    A = main_axes(np.random.default_rng(0).normal(size=(500, 3)) * [9, 3, 1])
    assert np.linalg.det(A) == pytest.approx(1.0) and abs(A[0, 0]) > 0.98


def test_thin_part_comes_back_but_not_a_contact_shadow():
    from core.mask_thin_parts import thin_dark_parts

    rgb = np.full((400, 600, 3), 215, np.uint8)
    truth = np.zeros((400, 600), bool)
    truth[180:230, 150:400] = True  # body
    plate = np.zeros_like(truth)
    for i in range(70):  # 6 px wide, sticks out obliquely
        plate[180 - i, 380 + i // 2 : 386 + i // 2] = True
    rgb[truth | plate] = 60
    rgb[230:236, 150:400] = 95  # shadow along the lower edge
    add = thin_dark_parts(rgb, truth)
    assert add[plate & ~truth].mean() > 0.9
    assert not add[232:].any()


def test_slack_keeps_the_hull_from_shrinking():
    v, f = _wedge()
    vs = _views(v, f, [np.eye(4)] * 36)
    rng = np.random.default_rng(2)
    for w in vs:  # every photo a little off
        w.M = w.M.copy()
        w.M[:3, 3] += rng.normal(0, 0.7, 3)
    box = np.array([v.min(0) - 8, v.max(0) + 8])
    tight = np.ptp(hull_mesh(vs, box, np.eye(3), 1.0, tolerate=0)[0], axis=0)
    for w in vs:
        w.slack = 1.0
    slack = np.ptp(hull_mesh(vs, box, np.eye(3), 1.0, tolerate=0)[0], axis=0)
    true = np.ptp(v, axis=0)
    assert np.abs(slack - true)[:2].max() < np.abs(tight - true)[:2].max()


def test_slid_photo_is_repaired_from_its_neighbours():
    from core.object_motion import repair_photos

    v, f = _wedge()
    vs = _views(v, f, [np.eye(4)] * 24)
    rc = MeshRaycaster()
    rc.add_mesh(v, f)
    T = [np.eye(4) for _ in vs]
    T[7] = _move([0, 0, 25], [30, 10, 0])
    blank = vs[15]  # a photo that fits nothing is left out
    blank.sd = np.roll(blank.sd, (150, 220), (0, 1))
    got, ov, use = repair_photos(rc, vs, T, v.mean(0), 40.0)
    assert ov[7] > 0.95 and use[7]
    assert np.linalg.norm(got[7][:3, :3] @ v.mean(0) + got[7][:3, 3] - v.mean(0)) < 1.0
    assert use.sum() >= 23


def test_missing_dots_are_found_on_the_table():
    from core.dot_resection import grow_layout

    rng = np.random.default_rng(5)
    X = np.zeros((16, 3))
    X[:, :2] = rng.uniform(-120, 120, (16, 2))
    cams, uv = {}, {}
    for i in range(24):
        M = _camera(i * 15, 35 + i % 3 * 15)
        R = M[:3, :3].T
        q = np.r_[Rotation.from_matrix(R).as_rotvec(), -R @ M[:3, 3]]
        p, front = project(X, q[:3], q[3:], LENS, (W, H))
        p = p[front & (p > 0).all(1) & (p < (W, H)).all(1)] + 0.0
        noise = rng.uniform(0, 1, (2, 2)) * (W, H)  # specks that are no dots
        cams[f"c{i}"], uv[f"c{i}"] = q, np.vstack([p + rng.normal(0, 0.1, p.shape), noise])
    g = {n: 0 for n in cams}
    Y = grow_layout(X[:7], uv, cams, g, {0: LENS}, {n: (W, H) for n in cams})
    assert len(Y) == 16
    assert max(np.linalg.norm(X - y, axis=1).min() for y in Y) < 1.0
