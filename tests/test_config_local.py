from pathlib import Path

from core import state


def _write(p: Path, text: str) -> Path:
    p.write_text(text, encoding="utf-8")
    return p


def test_local_override_merges_into_main_config(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "HARNESS_ROOT", tmp_path)
    main = _write(tmp_path / "config.yaml", "auto_mask:\n  enabled: true\n  tool_dir: ''\n  model: birefnet-general\nblender:\n  executable: a\n")
    _write(tmp_path / "config.local.yaml", 'auto_mask:\n  tool_dir: "D:\\\\mask"\n')
    cfg = state.load_config(main)
    assert cfg["auto_mask"] == {"enabled": True, "tool_dir": "D:\\mask", "model": "birefnet-general"}
    assert cfg["blender"]["executable"] == "a"


def test_no_local_file_loads_as_is(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "HARNESS_ROOT", tmp_path)
    main = _write(tmp_path / "config.yaml", "a:\n  b: 1\n")
    assert state.load_config(main) == {"a": {"b": 1}}


def test_run_snapshot_ignores_local_override(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "HARNESS_ROOT", tmp_path)
    _write(tmp_path / "config.yaml", "a: 1\n")
    _write(tmp_path / "config.local.yaml", "a: 2\n")
    out = tmp_path / "output_x"
    out.mkdir()
    _write(out / "config.local.yaml", "a: 3\n")
    snap = _write(out / "ui_run_config.yaml", "a: 1\n")
    assert state.load_config(snap) == {"a": 1}
