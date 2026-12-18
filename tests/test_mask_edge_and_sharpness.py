from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from core import mask_edge
from core.multipose_consistency import mask_sd
from core.photo_sharpness import masked_sharpness, soft_cameras


def _disk_scene(tmp_path: Path, name: str, mask_shrink_px: float, blur: float = 0.0, seed: int = 0):
    """Bright textured disk (r=300) on dark background; the mask is the disk shrunk by `mask_shrink_px`."""
    h, w = 1000, 1400
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - 700.0, yy - 500.0)
    rng = np.random.default_rng(seed)
    tex = ndimage.gaussian_filter(rng.random((h, w)), 1.0)
    img = np.where(r < 300.0, 150 + 80 * (tex - tex.mean()) / tex.std() * 0.3, 20.0)
    if blur:
        img = ndimage.gaussian_filter(img, blur)
    photo = tmp_path / f"{name}.jpg"
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGB").save(photo, quality=97)
    mask = tmp_path / f"{name}_mask.png"
    Image.fromarray(((r < 300.0 - mask_shrink_px) * 255).astype(np.uint8)).save(mask)
    return photo, mask


@pytest.mark.parametrize("shrink", [0.0, 2.0, -3.0])
def test_mask_edge_offset_recovers_known_shrink(tmp_path, shrink):
    photo, mask = _disk_scene(tmp_path, "a", shrink)
    r = mask_edge.estimate_mask_edge_offset(photo, mask)
    assert r["offset_px"] == pytest.approx(shrink, abs=0.6)


def test_calibration_moves_mask_sd_boundary(tmp_path):
    photo, mask = _disk_scene(tmp_path, "b", 2.0)
    sensor = {"width": 1400, "height": 1000}
    mask_edge.reset()
    raw = mask_sd(mask, sensor, 1.0)
    info = mask_edge.calibrate_views([SimpleNamespace(label="b", photo_path=photo, mask_path=mask)])
    cal = mask_sd(mask, sensor, 1.0)
    mask_edge.reset()
    assert info["applied"] and info["median_offset_px"] == pytest.approx(2.0, abs=0.6)
    # a point on the true edge (r = 300): raw says ~2 px outside, calibrated says ~on the boundary
    assert raw[500, 1000] == pytest.approx(-2.0, abs=0.8)
    assert abs(cal[500, 1000]) < 0.8


def test_masked_sharpness_ranks_blur(tmp_path):
    sharp = masked_sharpness(*_disk_scene(tmp_path, "s", 0.0))
    soft = masked_sharpness(*_disk_scene(tmp_path, "t", 0.0, blur=2.0))
    assert soft < 0.5 * sharp


def test_soft_cameras_capped():
    scores = {f"c{i}": 100.0 for i in range(20)} | {"b1": 10.0, "b2": 20.0, "b3": 60.0}
    soft, info = soft_cameras(scores, ratio=0.5, max_fraction=0.2)
    assert soft == ["b1", "b2"] and info["flagged"] == 2
    many = {f"c{i}": 100.0 for i in range(10)} | {f"b{i}": 1.0 + i for i in range(10)}
    soft, info = soft_cameras(many, ratio=0.5, max_fraction=0.2)
    assert len(soft) == 4 and info["capped"] and soft[0] == "b0"
