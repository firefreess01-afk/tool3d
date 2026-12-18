"""Scanner option: run photo-only even though the folder contains an STL scan."""
import struct
from pathlib import Path

from PIL import Image

from core.batch_manager import build_cli_command, scan_artifact_folder, scan_batch_root


def _img(p: Path, color: int = 128) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (32, 24), color).save(p)


def _stl(p: Path, size=(210.0, 200.0, 3.0)) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    x, y, z = size
    tris = [((0, 0, 0), (x, 0, 0), (0, y, z)), ((x, y, z), (x, 0, 0), (0, y, z))]
    with p.open("wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris:
            f.write(struct.pack("<3f", 0, 0, 1))
            for v in t:
                f.write(struct.pack("<3f", *v))
            f.write(b"\0\0")


def _make(root: Path, poses=("mat-tren", "mat-duoi")) -> Path:
    for pose in poses:
        for i in range(2):
            _img(root / "jpg" / pose / f"IMG{i}.jpg")
            _img(root / "mask" / pose / f"IMG{i}_mask.png", 255)
    _stl(root / "scan3d" / "art.stl")
    return root


def test_ignore_stl_switches_to_photo_only_and_keeps_size_hint(tmp_path):
    root = _make(tmp_path / "khan 9351")
    with_stl = scan_artifact_folder(root)
    assert with_stl.stl_path and with_stl.recommended_mode == "thin-2sided"

    res = scan_artifact_folder(root, ignore_stl=True)
    assert res.stl_path is None
    assert res.ignored_stl_path and res.ignored_stl_path.endswith("art.stl")
    assert max(res.ignored_stl_size_mm) > 200
    assert res.recommended_mode == "photo-only-thin"
    assert res.valid and not any("Missing .stl" in s for s in res.issues)
    assert "Bỏ qua STL" in res.classification_reason

    cmd = build_cli_command(res, Path("python"), tmp_path, tmp_path / "out", target_size_mm=210.0)
    assert "--stl" not in cmd and "--target-size-mm" in cmd


def test_scan_reuses_size_and_hanger_of_newest_successful_run(tmp_path):
    import json
    import os

    root = _make(tmp_path / "in" / "tui1")
    outs = tmp_path / "outs"
    runs = [  # (name, status, mode, size, hanger, mtime)
        ("output_tui1_r1", "SUCCESS", "photo-only-soft", 250.0, False, 1000),
        ("output_tui1_r2", "SUCCESS", "photo-only-soft", 290.0, True, 2000),
        ("output_tui1_r3", "FAILED", "photo-only-soft", 999.0, False, 3000),
        ("output_tui1_r4", "SUCCESS", "thin-2sided", 111.0, False, 4000),  # other mode
    ]
    for name, status, mode, size, hanger, mt in runs:
        d = outs / name
        d.mkdir(parents=True)
        rep = d / "report.json"
        rep.write_text(json.dumps({"status": status, "artifact_type": mode,
                                   "inputs": {"target_size_mm": size}}), encoding="utf-8")
        (d / "ui_run_config.yaml").write_text(
            f"multiface:\n  remove_top_hanger: {str(hanger).lower()}\n", encoding="utf-8")
        os.utime(rep, (mt, mt))

    res = scan_artifact_folder(root, outputs_root=outs, ignore_stl=True)
    assert res.recommended_mode == "photo-only-soft"
    assert res.last_target_size_mm == 290.0
    assert res.last_remove_hanger is True
    assert res.last_settings_from == "output_tui1_r2"

    fresh = scan_artifact_folder(_make(tmp_path / "in" / "khac"), outputs_root=outs, ignore_stl=True)
    assert fresh.last_target_size_mm is None and fresh.last_remove_hanger is None


def test_ignore_stl_single_pose_is_invalid_with_reason(tmp_path):
    root = tmp_path / "ga 8305"
    for i in range(3):
        _img(root / "jpg" / f"IMG{i}.jpg")
        _img(root / "mask" / f"IMG{i}_mask.png", 255)
    _stl(root / "ga.stl", (60, 160, 120))
    res = scan_artifact_folder(root, ignore_stl=True)
    assert not res.valid
    assert any("2 tư thế" in s for s in res.issues)
    # the artifact folder stays one item instead of being split into jpg/ mask/ "artifacts"
    items = scan_batch_root(root, ignore_stl=True)
    assert len(items) == 1 and items[0].artifact_id == "ga 8305"
