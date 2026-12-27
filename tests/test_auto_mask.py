import json
import subprocess
from pathlib import Path

import pytest

import main as cli
from core import auto_mask as am


def _touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return p


def _fake_tool(tmp_path: Path) -> Path:
    tool = tmp_path / "tool"
    _touch(tool / "core" / "processor.py")
    _touch(tool / ".venv" / "Scripts" / "python.exe")
    return tool


def _cfg(tool: Path, **kw) -> dict:
    return {"auto_mask": {"enabled": True, "tool_dir": str(tool), **kw}}


def _fake_runner(calls: list):
    """Stands in for the tool: writes <stem>_mask.png for every photo, like the real runner."""

    def run(cmd):
        calls.append(cmd)
        a = dict(zip(cmd[3::2], cmd[4::2]))  # after python, -I, runner.py
        out = Path(a["--output"]) / a["--mask-dirname"]
        out.mkdir(parents=True, exist_ok=True)
        photos = am.list_photos(Path(a["--input"]))
        for p in photos:
            (out / f"{p.stem}_mask.png").write_bytes(b"m")
        return subprocess.CompletedProcess(cmd, 0, stdout=f'{{"done": {len(photos)}, "total": {len(photos)}, "errors": 0}}\n')

    return run


@pytest.mark.parametrize(
    "rel, expected",
    [
        ("X/jpg", "X/mask"),
        ("X/jpg/mat-tren", "X/mask/mat-tren"),
        ("X/pose_1", "X/mask/pose_1"),
    ],
)
def test_beside_photos_layout_matches_tool_and_never_inside_photos(tmp_path, rel, expected):
    photos = tmp_path / rel
    md = am.beside_photos_mask_dir(photos)
    assert md == (tmp_path / expected).resolve()
    assert photos.resolve() not in md.parents  # Metashape align scans the photo folder recursively


def test_coverage_uses_harness_matching_rule(tmp_path):
    for s in ("A", "B", "C"):
        _touch(tmp_path / "jpg" / f"{s}.JPG")
    _touch(tmp_path / "mask" / "A_mask.png")
    _touch(tmp_path / "mask" / "b-mask.png")
    assert am.mask_coverage(tmp_path / "jpg", tmp_path / "mask") == (2, 3)
    assert am.mask_coverage(tmp_path / "jpg", None) == (0, 3)


def test_generates_missing_masks_beside_photos(tmp_path):
    tool = _fake_tool(tmp_path)
    for s in ("A", "B"):
        _touch(tmp_path / "obj" / "jpg" / "mat-tren" / f"{s}.jpg")
    calls: list = []
    md = am.ensure_masks_for_dir(
        tmp_path / "obj" / "jpg" / "mat-tren", None, _cfg(tool), tmp_path / "work", runner=_fake_runner(calls)
    )
    assert md == (tmp_path / "obj" / "mask" / "mat-tren").resolve()
    assert am.mask_coverage(tmp_path / "obj" / "jpg" / "mat-tren", md) == (2, 2)
    assert len(calls) == 1 and "-I" in calls[0]
    assert calls[0][calls[0].index("--model") + 1] == "birefnet-general"

    # second run reuses them without calling the tool
    md2 = am.ensure_masks_for_dir(
        tmp_path / "obj" / "jpg" / "mat-tren", None, _cfg(tool), tmp_path / "work", runner=_fake_runner(calls)
    )
    assert md2 == md and len(calls) == 1


@pytest.mark.parametrize("mask_rel", ["obj/mask", "obj/jpg/mat-tren/mask"])
def test_reuses_complete_masks_in_shared_or_tool_gui_folder(tmp_path, mask_rel):
    """Masks the user already has (all poses in one X/mask, or the tool GUI layout) -> no new run."""
    tool = _fake_tool(tmp_path)
    for s in ("A", "B"):
        _touch(tmp_path / "obj" / "jpg" / "mat-tren" / f"{s}.jpg")
        _touch(tmp_path / mask_rel / f"{s}_mask.png")
    _touch(tmp_path / mask_rel / "Z_mask.png")  # other pose's masks in the same folder are fine
    calls: list = []
    md = am.ensure_masks_for_dir(
        tmp_path / "obj" / "jpg" / "mat-tren", None, _cfg(tool), tmp_path / "work", runner=_fake_runner(calls)
    )
    assert md == (tmp_path / mask_rel).resolve() and calls == []


def test_incomplete_shared_masks_are_not_reused(tmp_path):
    tool = _fake_tool(tmp_path)
    for s in ("A", "B"):
        _touch(tmp_path / "obj" / "jpg" / "mat-tren" / f"{s}.jpg")
    _touch(tmp_path / "obj" / "mask" / "A_mask.png")  # B missing
    calls: list = []
    md = am.ensure_masks_for_dir(
        tmp_path / "obj" / "jpg" / "mat-tren", None, _cfg(tool), tmp_path / "work", runner=_fake_runner(calls)
    )
    assert md == (tmp_path / "obj" / "mask" / "mat-tren").resolve() and len(calls) == 1
    assert sorted(p.name for p in (tmp_path / "obj" / "mask").iterdir() if p.is_file()) == ["A_mask.png"]


def test_user_mask_dir_is_never_written(tmp_path):
    tool = _fake_tool(tmp_path)
    _touch(tmp_path / "jpg" / "A.jpg")
    _touch(tmp_path / "jpg" / "B.jpg")
    _touch(tmp_path / "my_masks" / "A_mask.png")
    calls: list = []
    md = am.ensure_masks_for_dir(tmp_path / "jpg", tmp_path / "my_masks", _cfg(tool), tmp_path / "w", runner=_fake_runner(calls))
    assert md == tmp_path / "my_masks" and calls == []
    assert sorted(p.name for p in (tmp_path / "my_masks").iterdir()) == ["A_mask.png"]


def test_disabled_or_missing_tool_keeps_old_behaviour(tmp_path, monkeypatch):
    # machines with the tool bundled in tools/ would otherwise fall back to it
    monkeypatch.setattr(am, "BUNDLED_TOOL_DIR", tmp_path / "no_bundled_tool")
    _touch(tmp_path / "jpg" / "A.jpg")
    calls: list = []
    off = am.ensure_masks_for_dir(tmp_path / "jpg", None, _cfg(_fake_tool(tmp_path), enabled=False), tmp_path / "w",
                                  runner=_fake_runner(calls))
    missing = am.ensure_masks_for_dir(tmp_path / "jpg", None, _cfg(tmp_path / "nope"), tmp_path / "w",
                                      runner=_fake_runner(calls))
    assert off is None and missing is None and calls == []


def test_tool_failure_returns_none(tmp_path):
    tool = _fake_tool(tmp_path)
    _touch(tmp_path / "jpg" / "A.jpg")

    def failing(cmd):
        return subprocess.CompletedProcess(cmd, 1, stdout="[auto-mask] boom\n")

    assert am.ensure_masks_for_dir(tmp_path / "jpg", None, _cfg(tool), tmp_path / "w", runner=failing) is None


def test_work_location(tmp_path):
    tool = _fake_tool(tmp_path)
    _touch(tmp_path / "jpg" / "A.jpg")
    md = am.ensure_masks_for_dir(tmp_path / "jpg", None, _cfg(tool, location="work"), tmp_path / "w",
                                 label="pose_1", runner=_fake_runner([]))
    assert md == (tmp_path / "w" / "auto_masks" / "pose_1").resolve()


def test_fill_missing_pose_masks_only_touches_poses_without_masks(tmp_path):
    tool = _fake_tool(tmp_path)
    _touch(tmp_path / "obj" / "jpg" / "pose_1" / "A.jpg")
    _touch(tmp_path / "obj" / "jpg" / "pose_2" / "B.jpg")
    given = tmp_path / "given_mask"
    spec = [
        {"pose_id": "pose_1", "photos_dir": tmp_path / "obj" / "jpg" / "pose_1", "masks_dir": given},
        {"pose_id": "pose_2", "photos_dir": tmp_path / "obj" / "jpg" / "pose_2", "masks_dir": None},
    ]
    calls: list = []
    am.fill_missing_pose_masks(spec, _cfg(tool), tmp_path / "w", runner=_fake_runner(calls))
    assert spec[0]["masks_dir"] == given
    assert spec[1]["masks_dir"] == (tmp_path / "obj" / "mask" / "pose_2").resolve()
    assert len(calls) == 1


def test_cli_flags_toggle_config():
    p = cli.build_parser()
    assert p.parse_args(["--out", "o", "--no-auto-mask"]).no_auto_mask
    assert p.parse_args(["--out", "o", "--auto-mask"]).auto_mask
    with pytest.raises(SystemExit):
        p.parse_args(["--out", "o", "--auto-mask", "--no-auto-mask"])


def test_cli_rigid_gets_auto_masks(tmp_path, monkeypatch):
    for s in ("A", "B"):
        _touch(tmp_path / "obj" / "jpg" / f"{s}.jpg")
    seen = {}
    monkeypatch.setattr(cli, "run_pipeline", lambda **kw: seen.update(kw))
    monkeypatch.setattr(
        cli, "ensure_masks_for_dir",
        lambda photos, masks, config, work, label="": am.ensure_masks_for_dir(
            photos, masks, {"auto_mask": {"enabled": True, "tool_dir": str(_fake_tool(tmp_path))}}, work, label,
            runner=_fake_runner([])),
    )
    rc = cli.main(["--stl", str(_touch(tmp_path / "a.stl")), "--photos", str(tmp_path / "obj" / "jpg"),
                   "--out", str(tmp_path / "out"), "--no-hitl"])
    assert rc == 0
    assert seen["masks_dir"] == (tmp_path / "obj" / "mask").resolve()


def test_tool_with_its_own_command_file_is_called_through_it(tmp_path):
    tool = _fake_tool(tmp_path)
    assert am.tool_command(tool / "py.exe", tool)[2:] == [str(am.RUNNER), "--tool-dir", str(tool)]
    _touch(tool / "mask_cli.py")
    assert am.tool_command(tool / "py.exe", tool)[2:] == [str(tool / "mask_cli.py")]
    _touch(tmp_path / "jpg" / "A.jpg")
    calls: list = []
    assert am.ensure_masks_for_dir(tmp_path / "jpg", None, _cfg(tool), tmp_path / "w", runner=_fake_runner(calls))
    assert calls[0][2] == str(tool / "mask_cli.py") and "--tool-dir" not in calls[0]


def test_wrong_configured_path_never_falls_back_to_the_bundled_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(am, "BUNDLED_TOOL_DIR", _fake_tool(tmp_path))
    py, _, why = am.tool_python({"tool_dir": str(tmp_path / "gone")})
    assert py is None and "gone" in why
    assert am.tool_python({"tool_dir": ""})[0] is not None


@pytest.mark.parametrize("preset, level, want", [
    ("flat-2side", 10, "birefnet-table"), ("flat-2side", 230, "birefnet-general"),
    ("pillow", 10, "birefnet-general"), (None, 10, "birefnet-general"),
])
def test_auto_model_follows_category_and_table(tmp_path, preset, level, want):
    from PIL import Image

    (tmp_path / "jpg").mkdir()
    for i in range(4):
        Image.new("RGB", (300, 200), (level,) * 3).save(tmp_path / "jpg" / f"{i}.jpg")
    calls: list = []
    cfg = {**_cfg(_fake_tool(tmp_path), model="auto"), "artifact_preset": preset}
    am.ensure_masks_for_dir(tmp_path / "jpg", None, cfg, tmp_path / "w", runner=_fake_runner(calls))
    assert calls[0][calls[0].index("--model") + 1] == want


def _sam2_runner(calls, models, seeds=True):
    """Fake tool: answers --info, and reports no_seed for sam2-auto when `seeds` is False."""
    fake = _fake_runner(calls)

    def run(cmd):
        if "--info" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"api": 1, "models": models}) + "\n")
        if "sam2-auto" in cmd and not seeds:
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 1, stdout='{"done": 0, "total": 1, "errors": 1, "reason": "no_seed"}\n')
        return fake(cmd)
    return run


@pytest.mark.parametrize("models, seeds, want", [
    (["birefnet-general", "sam2-auto"], True, ["sam2-auto"]),
    (["birefnet-general"], True, ["birefnet-general"]),
    (["birefnet-general", "sam2-auto"], False, ["sam2-auto", "birefnet-general"]),
])
def test_thin_objects_use_sam2_and_say_so_when_they_cannot(tmp_path, models, seeds, want):
    tool = _fake_tool(tmp_path)
    _touch(tool / "mask_cli.py")
    (tmp_path / "jpg").mkdir()
    from PIL import Image

    Image.new("RGB", (300, 200), (230,) * 3).save(tmp_path / "jpg" / "A.jpg")
    calls: list = []
    logs: list[str] = []
    cfg = {**_cfg(tool, model="auto"), "artifact_preset": "thin-long"}
    md = am.ensure_masks_for_dir(tmp_path / "jpg", None, cfg, tmp_path / "w", log=logs.append,
                                 runner=_sam2_runner(calls, models, seeds))
    assert md is not None
    assert [c[c.index("--model") + 1] for c in calls] == want
    assert any("xem lại mask" in x for x in logs) == (want != ["sam2-auto"])
