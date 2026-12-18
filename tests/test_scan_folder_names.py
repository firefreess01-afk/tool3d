"""Scanner: mask folders named mask* and Vietnamese 'khăn' / MatA-MatB -> photo-only-thin."""
from pathlib import Path

from PIL import Image

from core.batch_manager import scan_artifact_folder


def _img(p: Path, color: int = 128) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (32, 24), color).save(p)


def _make(root: Path, poses=("MatA", "MatB"), mask_dir="masks_den_trang") -> Path:
    for pose in poses:
        for i in range(2):
            _img(root / "jpg" / pose / f"IMG{i}.jpg")
            _img(root / mask_dir / pose / f"IMG{i}_mask.png", 255)
    return root


def test_mask_prefixed_folder_detected(tmp_path):
    res = scan_artifact_folder(_make(tmp_path / "1823D-628 (khăn tay)"))
    assert res.has_masks
    assert all(p.masks_dir and p.masks_dir.endswith(p.name) for p in res.poses)
    assert all("masks_den_trang" in p.masks_dir for p in res.poses)


def test_khan_with_diacritics_is_thin(tmp_path):
    res = scan_artifact_folder(_make(tmp_path / "Khăn tay 1", poses=("pose_1", "pose_2"), mask_dir="mask"))
    assert res.recommended_mode == "photo-only-thin"


def test_mata_matb_without_stl_is_thin(tmp_path):
    res = scan_artifact_folder(_make(tmp_path / "X123", mask_dir="mask"))
    assert res.recommended_mode == "photo-only-thin"


def test_generic_two_poses_stays_soft(tmp_path):
    res = scan_artifact_folder(_make(tmp_path / "X124", poses=("pose_1", "pose_2"), mask_dir="mask"))
    assert res.recommended_mode == "photo-only-soft"


def test_exact_mask_folder_preferred(tmp_path):
    root = _make(tmp_path / "X125", mask_dir="mask")
    _make(root, mask_dir="masks_old")
    res = scan_artifact_folder(root)
    assert all(Path(p.masks_dir).parent.name == "mask" for p in res.poses)
