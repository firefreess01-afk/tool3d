import json
import os
import zipfile

from core.source_pack import pack, plan_pack, restore


def _make_output(root):
    out = root / "output_X_v1"
    (out / "jpg").mkdir(parents=True)
    (out / "work" / "joint_input" / "jpg").mkdir(parents=True)
    (out / "work" / "backup_before_polish").mkdir(parents=True)
    photo = out / "jpg" / "DSC1.JPG"
    photo.write_bytes(b"photo" * 1000)
    os.link(photo, out / "work" / "joint_input" / "jpg" / "DSC1.JPG")
    (out / "X_textured.obj").write_text("v 0 0 0\n")
    (out / "X_textured.png.pre_detail_bak").write_bytes(b"bak")
    (out / "work" / "backup_before_polish" / "a.png").write_bytes(b"old")
    (out / "X_polish.blend1").write_bytes(b"auto")
    (out / "X_reexport_after_polish.bat").write_text(f'cd "{out}"\n', encoding="utf-8")
    return out


def test_pack_stores_hardlinked_photo_once_and_restores(tmp_path):
    out = _make_output(tmp_path / "src")
    plan = plan_pack(out)
    assert "jpg/DSC1.JPG" in plan["stored"]
    assert plan["links"] == [["work/joint_input/jpg/DSC1.JPG", "jpg/DSC1.JPG"]]
    assert "X_polish.blend1" in plan["excluded"]
    assert "X_textured.png.pre_detail_bak" in plan["stored"]

    info = pack(out, tmp_path / "packs", logger=lambda *_: None)
    with zipfile.ZipFile(info["zip"]) as zf:
        names = zf.namelist()
        assert sum(n.endswith("DSC1.JPG") for n in names) == 1
        assert json.loads(zf.read("output_X_v1/_source_pack.json"))["name"] == "output_X_v1"

    dest = restore(info["zip"], tmp_path / "restored", logger=lambda *_: None)
    dup = dest / "work" / "joint_input" / "jpg" / "DSC1.JPG"
    assert dup.read_bytes() == b"photo" * 1000
    assert os.stat(dup).st_nlink == 2
    assert str(dest) in (dest / "X_reexport_after_polish.bat").read_text(encoding="utf-8")


def test_slim_drops_backups(tmp_path):
    out = _make_output(tmp_path)
    plan = plan_pack(out, slim=True)
    assert "X_textured.png.pre_detail_bak" in plan["excluded"]
    assert "work/backup_before_polish/a.png" in plan["excluded"]
    assert "X_textured.obj" in plan["stored"]
