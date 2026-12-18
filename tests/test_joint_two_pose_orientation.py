from core.registration import choose_joint_two_pose_orientation


def _reg(chosen_iou, cands):
    return {
        "global_silhouette_iou": chosen_iou,
        "global_candidates": [{"name": n, "iou": i, "cam_dir": d} for n, i, d in cands],
    }


UP, DOWN = [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]


def test_flips_both_poses_when_pose1_upside_down():
    # Handbag 241D61: Pose 1 picked "cams below" (0.8385) over "cams above" (0.8198);
    # Pose 2 was then forced above (0.8596) although "below" scores 0.9456 alone.
    p1 = _reg(0.8385, [("flip", 0.8385, DOWN), ("up", 0.8198, UP)])
    p2 = _reg(0.8596, [("bad", 0.8596, UP), ("good", 0.9456, DOWN)])
    j = choose_joint_two_pose_orientation(p1, p2)
    assert j is not None
    assert j["pose1_candidate"] == "up" and j["pose2_candidate"] == "good"
    assert j["pose2_cam_dir"] == DOWN
    assert j["score_joint"] > j["score_current"]


def test_keeps_current_when_pose2_already_free_winner():
    p1 = _reg(0.90, [("a", 0.90, UP), ("b", 0.80, DOWN)])
    p2 = _reg(0.95, [("c", 0.95, DOWN), ("d", 0.85, UP)])
    assert choose_joint_two_pose_orientation(p1, p2) is None


def test_keeps_current_when_gain_too_small():
    p1 = _reg(0.90, [("a", 0.90, DOWN), ("b", 0.80, UP)])
    p2 = _reg(0.86, [("c", 0.86, UP), ("d", 0.87, DOWN)])
    # alt = 0.80 + 0.87 = 1.67 < cur 1.76
    assert choose_joint_two_pose_orientation(p1, p2) is None


def test_missing_candidates_returns_none():
    assert choose_joint_two_pose_orientation({}, {}) is None
    assert choose_joint_two_pose_orientation(_reg(0.9, []), _reg(0.9, [("x", 0.95, UP)])) is None
