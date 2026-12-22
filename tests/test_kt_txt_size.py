from pathlib import Path
from PIL import Image

from core.batch_manager import read_size_mm_from_kt_txt, scan_artifact_folder


def test_read_kt_txt_cm_comma_and_int(tmp_path: Path) -> None:
    (tmp_path / "kt.txt").write_text("chiều dài 17,5cm\nchiều rộng 13cm\n", encoding="utf-8")
    mm, name = read_size_mm_from_kt_txt(tmp_path)
    assert mm == 175.0
    assert name == "kt.txt"


def test_read_kt_txt_mm(tmp_path: Path) -> None:
    (tmp_path / "KT.txt").write_text("Dai: 410 mm\nRong: 290 mm\n", encoding="utf-8")
    mm, name = read_size_mm_from_kt_txt(tmp_path)
    assert mm == 410.0
    assert name.lower() == "kt.txt"


def test_read_kt_txt_missing(tmp_path: Path) -> None:
    mm, name = read_size_mm_from_kt_txt(tmp_path)
    assert mm is None
    assert name is None


def test_scan_artifact_prefills_size_from_kt_txt(tmp_path: Path) -> None:
    art = tmp_path / "8778d1945"
    for side in ("matA", "matB"):
        pdir = art / "jpg" / side
        mdir = art / "mask" / side
        pdir.mkdir(parents=True)
        mdir.mkdir(parents=True)
        for i in range(4):
            Image.new("RGB", (64, 64), (200, 200, 200)).save(pdir / f"IMG_{i}.jpg")
            Image.new("L", (64, 64), 255).save(mdir / f"IMG_{i}_mask.png")
    (art / "kt.txt").write_text("chiều dài 41cm\nchiều rộng 29cm\n", encoding="utf-8")
    res = scan_artifact_folder(art)
    assert res.valid is True
    assert res.recommended_mode == "photo-only-thin"
    assert res.last_target_size_mm == 410.0
    assert res.last_settings_from == "kt.txt"
