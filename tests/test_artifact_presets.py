"""Panel artifact categories: every category maps to real pipelines, with and without an STL."""
import re
from pathlib import Path

import pytest
import yaml
from PIL import Image

import app_ui
import main as cli
from core.artifact_presets import PRESETS, apply_preset_config, public_presets, resolve_preset_mode

CLI_MODES = set(next(a for a in cli.build_parser()._actions if a.dest == "artifact_type").choices)
UI = (Path(__file__).resolve().parents[1] / "ui" / "index.html").read_text(encoding="utf-8")


def test_every_preset_uses_existing_modes_and_known_fields():
    ids = [p["id"] for p in PRESETS]
    assert len(ids) == len(set(ids))
    for p in PRESETS:
        assert p["stl_mode"] in CLI_MODES, p["id"]
        assert p["nostl_mode"] is None or p["nostl_mode"] in CLI_MODES, p["id"]
        assert p["status"] in {"ready", "interim"}
        assert 0 <= int(p["erode_px"]) <= 32
        if p["nostl_mode"] is None:
            assert p["status"] == "interim" and p["note"]
    assert {q["id"] for q in public_presets()} == set(ids)


def test_user_categories_are_all_covered():
    labels = " ".join(p["label"] + " " + p["examples"] for p in PRESETS).lower()
    for word in ("manocanh", "áo dài", "nhẫn", "kiếm", "thước", "gùi", "võng", "thiệp", "chảo",
                 "cốc thủy tinh", "đèn dầu", "áo đen", "thúng", "lược", "túi xách", "gối", "khăn"):
        assert word in labels, word


def test_resolve_mode_with_and_without_stl():
    assert resolve_preset_mode("mannequin", has_stl=False) == "photo-only-rigid"
    assert resolve_preset_mode("mannequin", has_stl=True) == "rigid"
    assert resolve_preset_mode("bag-strap", has_stl=False) == "photo-only-soft"
    assert resolve_preset_mode("flat-2side", has_stl=False) == "photo-only-thin"
    with pytest.raises(ValueError, match="chưa chạy được"):
        resolve_preset_mode("cloth-1side", has_stl=False)
    with pytest.raises(ValueError):
        resolve_preset_mode("nope", has_stl=True)


def test_preset_config_is_merged_and_panel_fields_still_win(tmp_path, monkeypatch):
    cfg = apply_preset_config({"multiface": {"keep": 1, "photo_only_rigid_fill_hole_mm": 60}}, "fine-detail")
    assert cfg["multiface"]["keep"] == 1 and cfg["multiface"]["photo_only_rigid_fill_hole_mm"] == 0

    path = app_ui._write_override_config(tmp_path, {"preset": "small", "mask_erode_px": 5})
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["artifact_preset"] == "small"
    assert data["multiface"]["photo_only_rigid_depth_downscale"] == 1
    assert data["metashape"]["mask_erode_px"] == 5  # explicit Panel value beats the preset


def test_mode_from_preset_follows_the_folder(tmp_path):
    root = tmp_path / "ao 9165"
    for i in range(3):
        p = root / "jpg" / f"IMG{i}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (32, 24), 128).save(p)
    assert app_ui._mode_from_preset(root, "mannequin", use_stl=True) == "photo-only-rigid"  # no STL in folder


def test_panel_has_preset_controls():
    assert 'id="singlePreset"' in UI and "loadPresets()" in UI
    assert re.search(r'id="bpreset-\$\{i\}"', UI)
    assert "preset: preset ? preset.id : null" in UI
