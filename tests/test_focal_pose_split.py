import json
from pathlib import Path

from core.multiface_orchestrator import joint_alignment_quality, prepare_joint_rigid_pose, split_by_focal_runs


def _pose_dir(root: Path, pid: str, stems: list[str], with_masks: bool = True) -> dict:
    p = root / pid / "jpg"
    m = root / pid / "mask"
    p.mkdir(parents=True)
    m.mkdir(parents=True)
    for s in stems:
        (p / f"{s}.JPG").write_bytes(b"x")
        if with_masks:
            (m / f"{s}_mask.png").write_bytes(b"m")
    return {"pose_id": pid, "photos_dir": p, "masks_dir": m if with_masks else None}


def test_joint_pose_links_all_photos_and_judges_connectivity(tmp_path):
    a = _pose_dir(tmp_path, "pose_1", [f"A{i}" for i in range(5)])
    b = _pose_dir(tmp_path, "pose_2", [f"B{i}" for i in range(4)] + ["A0"])  # name clash
    spec = prepare_joint_rigid_pose([a, b], tmp_path / "work")
    assert spec is not None and spec["joint"]
    assert len(list(spec["photos_dir"].iterdir())) == 10
    assert len(list(spec["masks_dir"].iterdir())) == 10
    assert spec["members"]["pose_2_A0"] == "pose_2"

    def _cams(aligned_stems):
        cams = [{"label": s, "aligned": s in aligned_stems, "transform_c2w": [1] * 16 if s in aligned_stems else None}
                for s in spec["members"]]
        path = tmp_path / "cameras.json"
        path.write_text(json.dumps({"cameras": cams}))
        return path

    good = {"silhouette_audit": {"median_iou": 0.83}}
    ok, _ = joint_alignment_quality(spec, _cams(set(spec["members"])), good)
    assert ok
    only_a = {s for s, pid in spec["members"].items() if pid == "pose_1"}
    ok, why = joint_alignment_quality(spec, _cams(only_a), good)
    assert not ok and "pose_2" in why
    ok, why = joint_alignment_quality(spec, _cams(set(spec["members"])), {"silhouette_audit": {"median_iou": 0.4}})
    assert not ok and "IoU" in why


def test_blurry_photos_switched_off_do_not_reject_a_pose(tmp_path):
    """Tin box 6787: 403/403 used photos aligned, yet pose_3 was rejected because 92 of its 162 were off as blurry."""
    spec = {"members": {**{f"A{i}": "pose_1" for i in range(10)}, **{f"B{i}": "pose_2" for i in range(10)}}}
    path = tmp_path / "cameras.json"

    def _judge(b_aligned, b_off):
        cams = [{"label": s, "enabled": s not in b_off, "aligned": s[0] == "A" or s in b_aligned,
                 "transform_c2w": [1] * 16} for s in spec["members"]]
        path.write_text(json.dumps({"cameras": cams}))
        return joint_alignment_quality(spec, path, {}, min_pose_aligned_ratio=0.5, min_median_iou=0.0)

    off = {f"B{i}" for i in range(4, 10)}
    assert _judge({f"B{i}" for i in range(4)}, off)[0]
    ok, why = _judge({"B0"}, off)  # sharp photos that did not connect still count
    assert not ok and "pose_2" in why
    assert not _judge(set(), {f"B{i}" for i in range(10)})[0]  # nothing left of the pose


def test_joint_pose_needs_masks_for_every_pose(tmp_path):
    a = _pose_dir(tmp_path, "pose_1", [f"A{i}" for i in range(5)])
    b = _pose_dir(tmp_path, "pose_2", [f"B{i}" for i in range(5)], with_masks=False)
    assert prepare_joint_rigid_pose([a, b], tmp_path / "work") is None


def _shoot(spec):
    """spec: list of (focal_mm, count, gap_before_sec, step_sec)."""
    ordered, ts, focals = [], [], []
    t = 0.0
    n = 0
    for focal, count, gap_before, step in spec:
        t += gap_before
        for k in range(count):
            if k:
                t += step
            ordered.append(Path(f"IMG{n:04d}.JPG"))
            ts.append(t)
            focals.append(focal)
            n += 1
    return ordered, ts, focals


def test_zoom_shoot_splits_per_focal_and_drops_reference_shots():
    # standing 49mm, beauty shots 34mm (bursts 25 s apart), side 34mm, back 59mm,
    # 2 beauty shots 34mm, other side 61mm, 1 final beauty shot 34mm
    spec = [
        (49.0, 40, 0, 3),
        (34.0, 2, 70, 3),
        (34.0, 2, 25, 3),
        (34.0, 1, 25, 3),
        (34.0, 24, 110, 3),
        (59.0, 22, 70, 3),
        (34.0, 2, 30, 3),
        (61.0, 45, 95, 3),
        (34.0, 1, 30, 3),
    ]
    ordered, ts, focals = _shoot(spec)
    res = split_by_focal_runs(ordered, ts, focals, min_group_size=12)
    assert res is not None
    groups, strays = res
    assert [len(g) for g in groups] == [40, 24, 22, 45]
    assert len(strays) == 8
    assert all(focals[ordered.index(p)] == 34.0 for p in strays)


def test_single_focal_or_missing_exif_falls_back():
    ordered, ts, focals = _shoot([(50.0, 60, 0, 3)])
    assert split_by_focal_runs(ordered, ts, focals) is None
    ordered, ts, focals = _shoot([(50.0, 30, 0, 3), (35.0, 30, 200, 3)])
    focals[3] = None
    assert split_by_focal_runs(ordered, ts, focals) is None


def test_mid_run_pause_keeps_pose_together():
    # turntable pause in the middle of one pose must not split it nor drop photos
    ordered, ts, focals = _shoot([(49.0, 20, 0, 3), (49.0, 20, 70, 3), (61.0, 30, 100, 3)])
    groups, strays = split_by_focal_runs(ordered, ts, focals, min_group_size=12)
    assert [len(g) for g in groups] == [40, 30]
    assert strays == []
