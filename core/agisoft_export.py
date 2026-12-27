"""Export an editable Agisoft Metashape project next to the deliverables.

After a run the operator gets the same kind of project they would build by hand
(`<ID>.psx` + `<ID>.files/` + `jpg/` next to the OBJ/GLB) so the artifact can be fixed later
in Metashape:

  - the aligned chunk(s) copied from `work/` with their tie points, lens calibration and masks;
  - the chunk transform set to the registration result, so chunk coordinates are the STL's mm
    (cameras and tie points sit exactly on the STL; nothing is re-projected or re-aligned);
  - every camera kept; cameras the pipeline rejected (silhouette / consensus) are only disabled;
  - the final textured OBJ (the delivered geometry + final texture) imported as the active model;
  - photos hard-linked into `<out>/jpg/` (no extra disk space on the same drive) and referenced by
    relative paths, so the whole output folder can be moved;
  - several per-pose chunks (per-pose alignment) are kept and also merged into one chunk.

Depth maps / point cloud are optional (`agisoft_project.build_dense`): with an STL they are not
needed for re-texturing and can be built later in Metashape from the exported alignment.

Metashape work happens in `metashape_scripts/ms_export_project.py`; this module only finds the
sources in an output folder, links the photos and writes the manifest. CLI:

    python -m core.agisoft_export <output_dir> [--dense] [--config cfg.yaml]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from core.artifact_folder import map_source_photos, source_root

SUPPORTED_TYPES = ("rigid", "rigid-multiface", "thin-2sided", "soft-deformable", "photo-only-rigid")
UNSUPPORTED_REASON = {
    "photo-only-soft": "photo-only-soft: lưới cuối được ghép/uốn từ 2 tư thế, chưa có phép biến đổi cứng cho camera",
    "photo-only-thin": "photo-only-thin: tấm vải dựng từ ảnh trực giao, chưa có phép biến đổi cứng cho camera",
}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPORT_SCRIPT = PROJECT_ROOT / "metashape_scripts" / "ms_export_project.py"


def artifact_type_of(report: dict[str, Any]) -> str | None:
    """Artifact type of a finished run (single-pose `rigid` reports carry no explicit type)."""
    at = report.get("artifact_type")
    if at:
        return str(at)
    if "stage3_registration" in report:
        return "rigid"
    return None


def project_name_for(final_obj: Path) -> str:
    """`<ID>_textured.obj` -> `<ID>` (project file name next to the deliverables)."""
    stem = Path(final_obj).stem
    for suffix in ("_textured", "_Textured"):
        if stem.endswith(suffix) and len(stem) > len(suffix):
            return stem[: -len(suffix)]
    return stem


def _bad_cameras(camera_iou_json: Path) -> list[str]:
    if not camera_iou_json.is_file():
        return []
    try:
        data = json.loads(camera_iou_json.read_text(encoding="utf-8"))
    except Exception:
        return []
    bad = sorted({str(x) for x in (data.get("bad_cameras") or [])})
    audited = int(data.get("audited_cameras") or 0)
    if audited > 0 and len(bad) > 0.5 * audited and not data.get("allow_bulk_disable"):
        return []  # same guard as the texture step: an over-flagged audit must not empty a chunk
    return bad


def relocate(path: str | Path, outputs_root: Path) -> Path:
    """Path recorded by an older run -> where the file is now. Outputs store absolute paths; after the
    harness folder is moved, the part from `output_...` on still holds under the new root."""
    p = Path(path)
    if p.is_file():
        return p
    for i, part in enumerate(p.parts):
        if part.lower().startswith("output_"):
            moved = Path(outputs_root).joinpath(*p.parts[i:])
            return moved if moved.is_file() else p
    return p


def _source(label: str, pose_id: str, pose_dir: Path, t_path: Path, cam_iou: Path) -> dict[str, Any]:
    psx = pose_dir / "project.psx"
    cams = pose_dir / "cameras.json"
    missing = [str(p) for p in (psx, cams, t_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError("thiếu file nguồn: " + ", ".join(missing))
    T = np.load(str(t_path)).astype(np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"{t_path} không phải ma trận 4x4")
    return {
        "label": label,
        "pose_id": pose_id,
        "project_psx": str(psx),
        "cameras_json": str(cams),
        "T_ms_to_stl": T.tolist(),
        "bad_cameras": sorted(set(_bad_cameras(cam_iou)) | set(_texture_excluded(pose_dir, pose_id))),
    }


def _texture_excluded(pose_dir: Path, pose_id: str) -> list[str]:
    """Cameras the texture step actually left out (poses_manifest.json: IoU audit + drifted after
    P1a + soft/out-of-focus), so texturing again by hand in Metashape uses the same cameras."""
    for mp in (pose_dir / "poses_manifest.json", pose_dir.parent / "poses_manifest.json"):
        if not mp.is_file():
            continue
        try:
            poses = json.loads(mp.read_text(encoding="utf-8")).get("poses", [])
        except Exception:
            return []
        for p in poses:
            if str(p.get("pose_id")) == str(pose_id):
                return [str(x) for x in (p.get("bad_cameras") or [])]
    return []


def discover_export_sources(out_dir: Path, report: dict[str, Any]) -> dict[str, Any]:
    """Find the aligned Metashape chunk(s) + transforms of a finished output folder.

    Returns {"supported": bool, "reason": str, "artifact_type", "sources": [...], "final_obj",
    "expected_bbox_min", "expected_bbox_max"}.
    """
    out_dir = Path(out_dir)
    work = out_dir / "work"
    at = artifact_type_of(report)
    res: dict[str, Any] = {"supported": False, "artifact_type": at, "sources": []}
    engine = str(report.get("photogrammetry_engine", "metashape")).lower()
    if engine != "metashape":
        res["reason"] = f"engine {engine}: chỉ xuất project Agisoft khi chạy bằng Metashape"
        return res
    if at not in SUPPORTED_TYPES:
        res["reason"] = UNSUPPORTED_REASON.get(str(at), f"chế độ {at} chưa hỗ trợ xuất project Agisoft")
        return res

    final_obj = relocate(str((report.get("outputs") or {}).get("final_obj") or ""), out_dir.parent)
    if not final_obj.is_absolute():  # per-artifact folder: paths in report.json are relative to the version
        final_obj = out_dir / final_obj
    if not final_obj.is_file():
        res["reason"] = f"không thấy OBJ thành phẩm: {final_obj}"
        return res
    ref = report.get("stage1_stl_reference") or {}

    sources: list[dict[str, Any]] = []
    try:
        if at == "rigid":
            sources.append(_source("Hiện vật", "pose_1", work, work / "T_ms_to_stl.npy", work / "camera_iou.json"))
        elif at == "photo-only-rigid":
            pose_dir = next((d for d in (work / "pose_joint", work / "pose_merged", work / "pose_dots") if (d / "project.psx").is_file()), None)
            if pose_dir is None:
                raise FileNotFoundError("thiếu work/pose_joint/project.psx (hoặc pose_merged, pose_dots)")
            sources.append(
                _source("Tất cả tư thế", pose_dir.name, pose_dir, work / "T_ms_to_stl.npy", work / "camera_iou.json")
            )
        else:
            entries = report.get("poses_alignment_and_registration") or []
            pose_ids = [str(e.get("pose_id")) for e in entries if e.get("pose_id")]
            if not pose_ids:
                raise FileNotFoundError("report.json không có poses_alignment_and_registration")
            for k, pid in enumerate(pose_ids, start=1):
                pdir = work / pid
                label = "Tất cả tư thế" if pid == "pose_joint" else f"Tư thế {k} ({pid})"
                sources.append(_source(label, pid, pdir, pdir / "T_ms_to_stl.npy", pdir / "camera_iou.json"))
    except (FileNotFoundError, ValueError) as exc:
        res["reason"] = str(exc)
        return res

    res.update(
        {
            "supported": True,
            "reason": "",
            "sources": sources,
            "final_obj": str(final_obj),
            "expected_bbox_min": ref.get("orig_bbox_min"),
            "expected_bbox_max": ref.get("orig_bbox_max"),
        }
    )
    return res


def _norm(p: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


def _same_file(a: Path, b: Path) -> bool:
    try:
        if os.path.samefile(a, b):
            return True
        return a.stat().st_size == b.stat().st_size and int(a.stat().st_mtime) == int(b.stat().st_mtime)
    except OSError:
        return False


def link_photos(sources: list[dict[str, Any]], jpg_dir: Path) -> tuple[dict[str, str], dict[str, int]]:
    """Hard-link (or copy across drives) every camera photo into `jpg_dir`.

    Names collide only between poses shot with the same file names; those get a `<pose_id>_`
    prefix. Returns ({normalized source path: new path}, stats).
    """
    jpg_dir = Path(jpg_dir)
    jpg_dir.mkdir(parents=True, exist_ok=True)
    path_map: dict[str, str] = {}
    taken: dict[str, str] = {}  # lower-case name in jpg_dir -> normalized source
    stats = {"linked": 0, "copied": 0, "reused": 0, "missing": 0}
    for src in sources:
        cams = json.loads(Path(src["cameras_json"]).read_text(encoding="utf-8")).get("cameras", [])
        for cam in cams:
            ph = cam.get("photo_path")
            if not ph:
                continue
            key = _norm(ph)
            if key in path_map:
                continue
            sp = relocate(ph, jpg_dir.parent.parent)
            have_source = sp.is_file()
            name = sp.name
            if name.lower() in taken and taken[name.lower()] != key:
                name = f"{src['pose_id']}_{sp.name}"
                n = 2
                while name.lower() in taken and taken[name.lower()] != key:
                    name = f"{src['pose_id']}_{n}_{sp.name}"
                    n += 1
            dst = jpg_dir / name
            if not have_source:  # moved to another machine: the photo is already in jpg/, the original is not here
                if not dst.is_file():
                    stats["missing"] += 1
                    continue
                stats["reused"] += 1
            elif dst.exists():
                if _same_file(sp, dst):
                    stats["reused"] += 1
                else:
                    dst.unlink()
            if not dst.exists():
                try:
                    os.link(sp, dst)
                    stats["linked"] += 1
                except OSError:
                    shutil.copy2(sp, dst)
                    stats["copied"] += 1
            taken[name.lower()] = key
            path_map[key] = str(dst.resolve())
    return path_map, stats


STAMP_NAME = "agisoft_export_stamp.json"


def _project_mtime(out_psx: Path) -> float:
    """Latest modification time of `<ID>.psx` and its `.files` tree (Metashape saves into both)."""
    latest = out_psx.stat().st_mtime if out_psx.exists() else 0.0
    files_dir = out_psx.with_suffix(".files")
    if files_dir.is_dir():
        for p in files_dir.rglob("*"):
            try:
                latest = max(latest, p.stat().st_mtime)
            except OSError:
                pass
    return latest


def write_export_stamp(out_psx: Path, work_dir: Path) -> None:
    (Path(work_dir) / STAMP_NAME).write_text(
        json.dumps({"project_psx": str(out_psx), "mtime": _project_mtime(out_psx)}), encoding="utf-8"
    )


def _is_untouched_export(out_psx: Path, work_dir: Path) -> bool:
    stamp_p = Path(work_dir) / STAMP_NAME
    if not stamp_p.is_file():
        return False
    try:
        stamp = json.loads(stamp_p.read_text(encoding="utf-8"))
    except Exception:
        return False
    return _norm(stamp.get("project_psx", "")) == _norm(out_psx) and abs(
        float(stamp.get("mtime", -1)) - _project_mtime(out_psx)
    ) < 1e-3


def backup_existing_project(out_psx: Path, work_dir: Path | None = None) -> Path | None:
    """Make room for a new export without ever losing manual edits.

    A project the tool exported and nobody saved since is simply replaced; anything else (edited
    by the operator, or of unknown origin) is moved to `_agisoft_backup/<time>/`.
    """
    files_dir = out_psx.with_suffix(".files")
    if not out_psx.exists() and not files_dir.exists():
        return None
    if work_dir is not None and _is_untouched_export(out_psx, work_dir):
        if out_psx.exists():
            out_psx.unlink()
        shutil.rmtree(files_dir, ignore_errors=True)
        return None
    bak = out_psx.parent / "_agisoft_backup" / time.strftime("%Y%m%d_%H%M%S")
    bak.mkdir(parents=True, exist_ok=True)
    for p in (out_psx, files_dir):
        if p.exists():
            shutil.move(str(p), str(bak / p.name))
    return bak


def build_manifest(
    out_dir: Path, found: dict[str, Any], path_map: dict[str, str], cfg: dict[str, Any]
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    name = project_name_for(Path(found["final_obj"]))
    return {
        "out_psx": str((out_dir / f"{name}.psx").resolve()),
        "jpg_dir": str((out_dir / "jpg").resolve()),
        "photo_map": path_map,
        "chunks": [
            {k: s[k] for k in ("label", "pose_id", "project_psx", "T_ms_to_stl", "bad_cameras")}
            for s in found["sources"]
        ],
        "merge_chunks": len(found["sources"]) > 1,
        "final_model": {
            "obj": str(Path(found["final_obj"]).resolve()),
            "label": "Thành phẩm (texture cuối)",
            "expected_bbox_min": found.get("expected_bbox_min"),
            "expected_bbox_max": found.get("expected_bbox_max"),
        },
        "build_dense": bool(cfg.get("build_dense", False)),
        "depth_downscale": int(cfg.get("depth_downscale", 2)),
        "artifact_type": found.get("artifact_type"),
    }


def export_agisoft_project(
    out_dir: Path,
    config: dict[str, Any],
    report: dict[str, Any] | None = None,
    metashape_exe: Path | None = None,
    logger: logging.Logger | None = None,
    build_dense: bool | None = None,
) -> dict[str, Any]:
    """Export `<ID>.psx` next to the deliverables of `out_dir`. Never raises; returns a summary."""
    log = logger or logging.getLogger("stl_tex_harness")
    out_dir = Path(out_dir).resolve()
    cfg = dict(config.get("agisoft_project") or {})
    if build_dense is not None:
        cfg["build_dense"] = bool(build_dense)
    if not bool(cfg.get("export", True)):
        return {"exported": False, "reason": "tắt (agisoft_project.export: false)"}
    t0 = time.perf_counter()
    try:
        if report is None:
            report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        found = discover_export_sources(out_dir, report)
        if not found["supported"]:
            log.info("[agisoft-export] Bỏ qua: %s", found["reason"])
            return {"exported": False, "reason": found["reason"]}

        if metashape_exe is None:
            from core.system_info import find_metashape_info

            metashape_exe, _ = find_metashape_info(config)
        if metashape_exe is None or not Path(metashape_exe).is_file():
            return {"exported": False, "reason": "không tìm thấy Metashape"}

        shared = source_root(out_dir)
        if shared is not None:  # per-artifact folder: every version reads <artifact>/jpg
            path_map, link_stats = map_source_photos(found["sources"], shared)
        else:
            path_map, link_stats = link_photos(found["sources"], out_dir / "jpg")
        manifest = build_manifest(out_dir, found, path_map, cfg)
        if shared is not None:
            manifest["jpg_dir"] = str((shared / "jpg").resolve())
        work = out_dir / "work"
        work.mkdir(parents=True, exist_ok=True)
        backup = backup_existing_project(Path(manifest["out_psx"]), work)
        if backup is not None:
            log.info("[agisoft-export] Project cũ (có thể đã sửa tay) được giữ lại tại %s", backup)

        manifest_path = work / "agisoft_export_manifest.json"
        metrics_path = work / "agisoft_export_metrics.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        if metrics_path.exists():
            metrics_path.unlink()

        from core.orchestrator import _run_metashape_script

        log.info(
            "[agisoft-export] %d chunk, %d ảnh (%s) -> %s",
            len(manifest["chunks"]),
            len(path_map),
            ", ".join(f"{k}={v}" for k, v in link_stats.items() if v),
            manifest["out_psx"],
        )
        _run_metashape_script(
            metashape_exe=Path(metashape_exe),
            script_path=EXPORT_SCRIPT,
            script_args=["--manifest", str(manifest_path), "--metrics-out", str(metrics_path)],
            timeout_seconds=int(cfg.get("timeout_seconds", config.get("metashape", {}).get("timeout_seconds", 7200))),
            logger=log,
        )
        ms_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        write_export_stamp(Path(manifest["out_psx"]), work)
        summary = {
            "exported": True,
            "project_psx": manifest["out_psx"],
            "jpg_dir": manifest["jpg_dir"],
            "photos": link_stats,
            "backup_of_previous": str(backup) if backup else None,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            **{k: v for k, v in ms_metrics.items() if k not in {"manifest"}},
        }
        log.info("[agisoft-export] Xong: %s (%.0f s)", manifest["out_psx"], summary["elapsed_sec"])
        return summary
    except Exception as exc:  # export must never fail the pipeline
        log.warning("[agisoft-export] Lỗi, bỏ qua xuất project Agisoft: %s", exc)
        return {"exported": False, "error": str(exc), "elapsed_sec": round(time.perf_counter() - t0, 1)}


def _cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Xuất project Agisoft (<ID>.psx) cho một thư mục output đã chạy xong")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--config", type=Path, default=None, help="mặc định: <out_dir>/ui_run_config.yaml hoặc config.yaml")
    ap.add_argument("--dense", action="store_true", help="dựng thêm depth maps + point cloud")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from core.state import load_config

    cfg_path = args.config
    if cfg_path is None:
        cand = args.out_dir / "ui_run_config.yaml"
        cfg_path = cand if cand.is_file() else PROJECT_ROOT / "config.yaml"
    config = load_config(cfg_path)
    config.setdefault("agisoft_project", {})["export"] = True
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    res = export_agisoft_project(args.out_dir, config, build_dense=True if args.dense else None)

    rep_p = args.out_dir / "report.json"
    if res.get("exported") and rep_p.is_file():
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        rep["agisoft_project"] = res
        rep_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("exported") else 1


if __name__ == "__main__":
    raise SystemExit(_cli())
