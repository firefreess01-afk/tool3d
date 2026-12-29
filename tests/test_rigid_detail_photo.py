"""Detail of one side from a single photo: letters come back, glare lines and the table do not."""
import json

import numpy as np
from PIL import Image

from core.rigid_detail_photo import paint_detail, remove_streak

W, H, F_PX = 400, 200, 1000.0


def _scene(tmp_path):
    """A 40 x 10 mm plate at z = 0 seen from 100 mm above (10 px/mm), texture flat grey."""
    (tmp_path / "x.obj").write_text(
        "mtllib x.mtl\nv -20 -5 0\nv 20 -5 0\nv 20 5 0\nv -20 5 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
        "usemtl m\nf 1/1 2/2 3/3\nf 1/1 3/3 4/4\n", encoding="utf-8")
    (tmp_path / "x.mtl").write_text("newmtl m\nmap_Kd x.png\n", encoding="utf-8")
    Image.fromarray(np.full((100, 400, 3), 120, np.uint8)).save(tmp_path / "x.png")
    ph = np.full((H, W, 3), 160, np.uint8)
    ph[80:120:1, 198:202] = 60  # a dark letter stroke across the plate
    mask = np.zeros((H, W), np.uint8)
    mask[52:148, 2:398] = 255
    ph[mask == 0] = 0  # ink next to the object
    Image.fromarray(ph).save(tmp_path / "A.png")
    Image.fromarray(mask).save(tmp_path / "A_mask.png")
    M = np.eye(4)
    M[:3, :3] = np.diag([1.0, -1.0, -1.0])
    M[2, 3] = 100.0
    (tmp_path / "cameras.json").write_text(json.dumps({
        "sensors": {"0": {"f": F_PX, "cx": 0, "cy": 0, "width": W, "height": H}},
        "cameras": [{"label": "A", "enabled": True, "aligned": True, "sensor_key": 0, "transform_c2w": M.ravel().tolist(),
                     "photo_path": str(tmp_path / "A.png"), "mask_path": str(tmp_path / "A_mask.png")}]}), encoding="utf-8")
    np.save(tmp_path / "T.npy", np.eye(4))
    return [{"cameras_json": tmp_path / "cameras.json", "T_ms_to_stl_path": tmp_path / "T.npy"}]


def test_letter_is_copied_colour_and_border_stay(tmp_path):
    poses = _scene(tmp_path)
    rep = paint_detail(tmp_path / "x.obj", poses, ["A.JPG"])
    t = np.asarray(Image.open(tmp_path / "x.png")).astype(int)[..., 0]
    assert rep["changed"] and t[50, 200] < 85  # the stroke, at the right place
    assert abs(t[50, 100] - 120) <= 2 and abs(t[1:-1, 5:-5][:, :150] - 120).max() <= 3  # base colour, no ink at the rim


def test_unknown_photo_changes_nothing(tmp_path):
    poses = _scene(tmp_path)
    before = (tmp_path / "x.png").read_bytes()
    rep = paint_detail(tmp_path / "x.obj", poses, ["nope"])
    assert not rep["changed"] and rep["not_aligned"] == ["nope"] and (tmp_path / "x.png").read_bytes() == before


def test_streak_along_the_rod_goes_short_mark_stays():
    m = np.ones((60, 300), bool)
    d = np.zeros((60, 300, 3), np.float32)
    d[30:32] = 40.0
    d[10:20, 150:153] = 40.0
    out = remove_streak(d, m, 0.0, 30.0)
    assert out[30:32, 40:140].max() < 8 and out[10:20, 150:153].min() > 35
