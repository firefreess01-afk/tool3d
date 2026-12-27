"""Một thư mục cho mỗi hiện vật: jpg/ mask/ STL dùng chung, mỗi bản dựng trong project/<bản>."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from core import artifact_folder as af
from core.agisoft_export import discover_export_sources
from core.blender_polish import discover_artifact_bundle, edit_canvas, texture_pages


def _put(p: Path, data: bytes = b"x") -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _artifact(ws: Path) -> tuple[Path, Path]:
    src = ws / "goc" / "A-1"
    for pose, n in (("mat-tren", 1), ("mat-duoi", 2)):
        _put(src / "jpg" / pose / f"IMG_{n}.JPG", b"photo%d" % n)
        _put(src / "mask" / pose / f"IMG_{n}_mask.png", b"mask%d" % n)
        _put(src / "tach_nen" / pose / f"IMG_{n}.png")
    _put(src / "A1.stl", b"scan")
    _put(src / "jpg.zip")
    out = ws / "tool" / "output_A-1_metashape_r2_20261222"
    (out / "jpg").mkdir(parents=True)
    for pose, n in (("mat-tren", 1), ("mat-duoi", 2)):
        os.link(src / "jpg" / pose / f"IMG_{n}.JPG", out / "jpg" / f"IMG_{n}.JPG")
    _put(out / "A1_textured.obj", b"mtllib A1_textured.mtl\n")
    _put(out / "A1_textured.mtl", b"newmtl a\nmap_Kd A1_textured.png\nnewmtl b\nmap_Kd A1_textured1.png\n")
    for name in ("A1_textured.png", "A1_textured1.png", "A1_textured.glb", "A1_textured_view.obj"):
        _put(out / name, name.encode())
    _put(out / "input" / "A1.stl", b"scan")
    _put(out / "work" / "polish" / "A1_edit_8k.png")
    _put(out / "work" / "pose_1" / "photos_harmonized" / "IMG_1.JPG")
    _put(out / "work" / "nguon" / "r1" / "A1_textured.png")
    old = "C:\\cu\\tool\\" + out.name
    (out / "report.json").write_text(json.dumps({
        "artifact_type": "rigid", "outputs": {"final_obj": old + "\\A1_textured.obj"},
        "inputs": {"photos_dir": "D:\\anh\\A-1\\jpg\\mat-tren"}}), encoding="utf-8")
    return src, out


def test_arrange_shares_sources_and_leaves_the_old_output_alone(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    src, out = _artifact(tmp_path)
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    res = af.arrange(out, src, tmp_path / "moi", "r2_scan", "bản chính", ("work/nguon/*",), logger=lambda *_: None)
    art, ver = Path(res["artifact"]), Path(res["version"])
    assert ver == tmp_path / "moi" / "A-1" / "project" / "r2_scan"
    have = {p.relative_to(art).as_posix() for p in art.rglob("*") if p.is_file()}
    assert {"jpg/mat-tren/IMG_1.JPG", "mask/mat-duoi/IMG_2_mask.png", "A1.stl", "THONG_TIN.txt"} <= have
    assert {"project/r2_scan/model/A1_textured.obj", "project/r2_scan/work/polish/A1_edit_8k.png"} <= have
    assert not [h for h in have if "tach_nen" in h or h.endswith(".zip") or "photos_harmonized" in h or "nguon" in h]
    assert not (ver / "jpg").exists() and not (ver / "input").exists()
    # exporting again overwrites deliverables: they must not be links into the old output
    (ver / "model" / "A1_textured.png").write_bytes(b"painted")
    assert {p: p.read_bytes() for p in before} == before
    rep = json.loads((ver / "report.json").read_text(encoding="utf-8"))
    assert rep["outputs"]["final_obj"] == "model/A1_textured.obj"
    assert rep["inputs"]["photos_dir"] == "../../jpg/mat-tren"
    assert "bản chính" in (art / "THONG_TIN.txt").read_text(encoding="utf-8-sig")
    with pytest.raises(FileExistsError):
        af.arrange(out, src, tmp_path / "moi", "r2_scan", logger=lambda *_: None)


def test_tool_reads_both_layouts(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    src, out = _artifact(tmp_path)
    _put(out / "model" / "A1_textured.obj")  # copy of the deliverables in an old output is not the layout
    assert af.deliver_dir(out) == out and af.version_dir(out / "model") == out / "model" and af.source_root(out) is None
    ver = Path(af.arrange(out, src, tmp_path / "moi", logger=lambda *_: None)["version"])
    assert ver.name == "r2" and af.deliver_dir(ver) == ver / "model" and af.version_dir(ver / "model") == ver
    b = discover_artifact_bundle(ver)
    assert b["output_dir"] == ver.resolve() and b["final_glb"].parent.name == "model"
    assert [p.name for _, p in b["pages"]] == ["A1_textured.png", "A1_textured1.png"]
    assert edit_canvas(ver, "A1", 1).name == "A1_edit_8k_trang2.png"
    found = discover_export_sources(ver, json.loads((ver / "report.json").read_text(encoding="utf-8")))
    assert "thiếu file nguồn" in found["reason"]  # the OBJ was found, only the Metashape source is missing here

    cams = _put(tmp_path / "cameras.json", json.dumps({"cameras": [
        {"photo_path": "Z:/cu/A-1/jpg/mat-duoi/IMG_2.JPG"}, {"photo_path": "Z:/cu/khac/IMG_9.JPG"}]}).encode())
    path_map, stats = af.map_source_photos([{"cameras_json": str(cams)}], af.source_root(ver))
    assert stats == {"shared": 1, "missing": 1}
    assert Path(next(iter(path_map.values()))) == (tmp_path / "moi/A-1/jpg/mat-duoi/IMG_2.JPG").resolve()


def test_single_page_master_has_one_page(tmp_path: Path):
    obj = _put(tmp_path / "B_textured.obj")
    png = _put(tmp_path / "B_textured.png")
    _put(tmp_path / "B_textured.mtl", b"newmtl a\nmap_Kd B_textured.png\n")
    assert texture_pages(obj, png) == [("", png)]
