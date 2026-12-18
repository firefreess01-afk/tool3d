import yaml

import app_ui


def test_override_config_carries_hanger_and_soft_defaults(tmp_path):
    p = app_ui._write_override_config(tmp_path, {"remove_hanger": True})
    mf = yaml.safe_load(p.read_text(encoding="utf-8"))["multiface"]
    assert mf["remove_top_hanger"] is True
    assert mf["photo_only_merge"] == "joint"
    assert mf["surface_snap"] is True
    p2 = app_ui._write_override_config(tmp_path / "b", {})
    assert yaml.safe_load(p2.read_text(encoding="utf-8"))["multiface"]["remove_top_hanger"] is False


def test_panel_has_hanger_checkboxes():
    html = (app_ui.HARNESS_ROOT / "ui" / "index.html").read_text(encoding="utf-8")
    for el_id in ("singleHanger", "singleHangerWrap", "batchHanger"):
        assert f'id="{el_id}"' in html
    assert "remove_hanger" in html
