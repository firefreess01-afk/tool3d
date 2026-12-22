"""Batch-ready Blender Texture Paint Polish Workspace & 1-Click Re-Export module.

Designed for soft/ruffled 2-sided artifacts (pillows, embroidered textiles, bags) where
automated photogrammetry + hemisphere blending reaches ~85-95% perfection and an artist
wants to polish the narrow ruffle/equator seam in 2-5 minutes inside Blender using
`Clone from Paint Slot` (`Pose 1 Top` / `Pose 2 Bottom`) with ZERO manual setup!

Workflow (Single or Batch):
  1. `build_polish_workspace(out_dir, config)` -> creates:
       - `<out_dir>/<ID>_polish.blend` (250k smooth mesh, 100% exact Master 8K UV,
         pre-loaded `01_Blended_Edit` + `02_Pose1_Top` + `03_Pose2_Bottom` slots,
         Flat Unlit Texture Paint viewport, Clone brush ready!)
       - `<out_dir>/work/polish/<ID>_edit_8k.png` (editable 8K canvas)
       - `<out_dir>/<ID>_reexport_after_polish.bat` (1-click re-export script)
  2. Artist double-clicks `<ID>_polish.blend`, paints seams with Clone, hits `Alt + S`, closes.
  3. `reexport_from_polish(out_dir, config)` (via `.bat`, Control Panel button, or batch CLI):
       - Safely backs up pre-polish outputs to `work/backup_before_polish/` (once).
       - Promotes edited 8K PNG -> `<ID>_textured.png` (exact same Master STL UV -> 0.000 mm drift!).
       - Re-exports zero-blur 8K Web PBR `<ID>_textured.glb` (reuses edited 8K Diffuse + Normal + AO)
         + patches double-sided + exports 360-deg `<ID>_textured_view.obj/.mtl/.jpg`.
       - Re-renders fresh 6-view QA gallery `qa_6view_<ID>.png` & updates `report.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from core.obj_view_export import (
    export_viewer_obj_from_glb,
    patch_glb_double_sided,
    stand_thin_glb_upright,
    thin_upright_opts,
    thin_upright_wanted,
)
from core.engine_shared import export_web_pbr_glb_universal
from core.state import load_config
from core.system_info import find_blender_info

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BLENDER_POLISH_SCRIPT = PROJECT_ROOT / "blender_scripts" / "blender_build_polish_workspace.py"


def discover_artifact_bundle(output_dir: Path) -> dict[str, Any]:
    """Locate Master OBJ, Master PNG, GLB, and per-pose 8K textures inside an output directory."""
    output_dir = Path(output_dir).resolve()
    master_objs = [
        p
        for p in sorted(output_dir.glob("*_textured.obj"))
        if not p.name.endswith("_view.obj")
    ]
    if not master_objs:
        raise FileNotFoundError(f"No Master `*_textured.obj` found in {output_dir}")
    master_obj = master_objs[0]
    stem = master_obj.stem  # e.g. "3D3_textured"
    artifact_id = stem[: -len("_textured")] if stem.endswith("_textured") else stem

    master_png = output_dir / f"{stem}.png"
    if not master_png.is_file():
        cands = [
            p
            for p in sorted(output_dir.glob(f"{stem}*"))
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
            and not p.stem.endswith("_view")
        ]
        if not cands:
            raise FileNotFoundError(f"No Master texture found for {master_obj.name} in {output_dir}")
        master_png = cands[0]

    # Discover per-pose 8K textures inside work/pose_*/
    pose_textures: list[tuple[str, Path]] = []
    work_dir = output_dir / "work"
    if work_dir.is_dir():
        pose_dirs = sorted([d for d in work_dir.iterdir() if d.is_dir() and d.name.startswith("pose_")])
        friendly = {1: "Top", 2: "Bottom", 3: "SideA", 4: "SideB"}
        for idx, pdir in enumerate(pose_dirs, start=1):
            tex_cands: list[Path] = []
            for pat in (
                f"tex_{pdir.name}.png",
                f"tex_{pdir.name}_0.png",
                f"tex_{pdir.name}.jpg",
                "tex_pose_*.png",
                "rs_tex*/tex_*.png",
                "rs_tex*/*.png",
            ):
                found = sorted(pdir.glob(pat))
                if found:
                    tex_cands.extend(found)
                    break
            if tex_cands:
                # Pick largest image file (page 0 of 8K projection)
                best_tex = max(tex_cands, key=lambda x: x.stat().st_size)
                suffix = friendly.get(idx, f"Pose{idx}")
                slot_name = f"0{idx + 1}_Pose{idx}_{suffix}"
                pose_textures.append((slot_name, best_tex))

    return {
        "output_dir": output_dir,
        "artifact_id": artifact_id,
        "stem": stem,
        "master_obj": master_obj,
        "master_png": master_png,
        "final_glb": output_dir / f"{stem}.glb",
        "pose_textures": pose_textures,
    }


def render_portable_reexport_bat(artifact_id: str) -> str:
    """Return a machine-independent 1-click re-export `.bat` using relative `%~dp0` paths."""
    return (
        "@echo off\n"
        "setlocal\n"
        "chcp 65001 >nul\n"
        'set "OUT_DIR=%~dp0"\n'
        'if "%OUT_DIR:~-1%"=="\\" set "OUT_DIR=%OUT_DIR:~0,-1%"\n'
        'for %%I in ("%OUT_DIR%\\..") do set "HARNESS_ROOT=%%~fI"\n'
        'set "PY_EXE=%HARNESS_ROOT%\\.venv\\Scripts\\python.exe"\n'
        'if not exist "%PY_EXE%" (\n'
        '  echo [LOI] Khong tim thay .venv tai "%HARNESS_ROOT%".\n'
        '  echo Hay dat thu muc output nay ngay ben trong stl-tex-harness\\ hoac chay 0.cai_dat_may_moi.bat.\n'
        "  pause\n"
        "  exit /b 1\n"
        ")\n"
        f"echo ============================================================\n"
        f"echo  Xuat lai 8K Master PNG + Web GLB + Viewer OBJ cho {artifact_id}\n"
        f"echo ============================================================\n"
        'cd /d "%HARNESS_ROOT%"\n'
        '"%PY_EXE%" -m core.blender_polish reexport "%OUT_DIR%"\n'
        "echo.\n"
        "if %ERRORLEVEL% NEQ 0 (\n"
        "  echo [LOI] Xuat lai that bai! Kiem tra log phia tren.\n"
        ") else (\n"
        "  echo [HOAN TAT] Da cap nhat 8K PNG, GLB, View OBJ va anh QA 6 goc!\n"
        ")\n"
        "pause\n"
    )


def _write_reexport_bat(output_dir: Path, artifact_id: str) -> Path:
    bat_path = output_dir / f"{artifact_id}_reexport_after_polish.bat"
    bat_path.write_text(render_portable_reexport_bat(artifact_id), encoding="utf-8")
    return bat_path


def build_polish_workspace(
    output_dir: Path,
    config: dict[str, Any] | None = None,
    target_faces: int = 250000,
    overwrite_edit_canvas: bool = False,
    preview_render: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Generate `<ID>_polish.blend` + editable 8K canvas + 1-click re-export `.bat`."""
    cfg = config or load_config(
        Path(output_dir) / "ui_run_config.yaml"
        if (Path(output_dir) / "ui_run_config.yaml").is_file()
        else PROJECT_ROOT / "config.yaml"
    )
    blender_exe, _ = find_blender_info(cfg)
    if blender_exe is None or not blender_exe.is_file():
        raise RuntimeError("Blender 4.x/5.x executable not found. Configure `blender.executable` in config.yaml.")

    bundle = discover_artifact_bundle(output_dir)
    out_dir = bundle["output_dir"]
    art_id = bundle["artifact_id"]

    polish_dir = out_dir / "work" / "polish"
    polish_dir.mkdir(parents=True, exist_ok=True)
    edit_tex_path = polish_dir / f"{art_id}_edit_8k.png"
    if overwrite_edit_canvas or not edit_tex_path.is_file():
        shutil.copy2(bundle["master_png"], edit_tex_path)

    out_blend = out_dir / f"{art_id}_polish.blend"
    metrics_path = polish_dir / "polish_workspace_metrics.json"

    cmd = [
        str(blender_exe),
        "--background",
        "--python",
        str(BLENDER_POLISH_SCRIPT),
        "--",
        "--master-obj",
        str(bundle["master_obj"]),
        "--edit-tex",
        str(edit_tex_path),
        "--out-blend",
        str(out_blend),
        "--target-faces",
        str(int(target_faces)),
        "--metrics-out",
        str(metrics_path),
    ]
    for slot_name, p_tex in bundle["pose_textures"]:
        cmd.extend(["--pose-tex", f"{slot_name}={p_tex}"])
    if preview_render is not None:
        cmd.extend(["--preview-render", str(preview_render)])

    if logger:
        logger.info(
            "[Polish] Building Blender Texture Paint workspace for %s (%d pose clone slots)...",
            art_id,
            len(bundle["pose_textures"]),
        )
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for raw_ln in proc.stdout:
        ln = raw_ln.rstrip("\r\n")
        if ln.strip() and ("[BLENDER POLISH]" in ln or "Error" in ln or "Traceback" in ln):
            if logger:
                logger.info("%s", ln)
    rc = proc.wait(timeout=int(cfg.get("blender", {}).get("timeout_seconds", 900)))
    if rc != 0 or not out_blend.is_file():
        raise RuntimeError(f"Blender polish workspace build failed (rc={rc}) for {out_dir}")

    bat_path = _write_reexport_bat(out_dir, art_id)

    info = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    info.update(
        {
            "artifact_id": art_id,
            "blend_path": str(out_blend),
            "edit_tex_path": str(edit_tex_path),
            "reexport_bat_path": str(bat_path),
            "pose_clone_slots": [name for name, _ in bundle["pose_textures"]],
        }
    )

    # Record in report.json if present
    rep_path = out_dir / "report.json"
    if rep_path.is_file():
        try:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            rep.setdefault("outputs", {})["polish_blend"] = str(out_blend)
            rep["outputs"]["polish_reexport_bat"] = str(bat_path)
            rep["blender_polish_workspace"] = info
            rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    if logger:
        logger.info("[Polish] Ready: %s (1-click re-export: %s)", out_blend.name, bat_path.name)
    return info


def _render_quick_6view_qa(obj_path: Path, out_png: Path, logger: logging.Logger | None = None) -> Path | None:
    try:
        import numpy as np
        import open3d as o3d
        from PIL import Image, ImageDraw

        m = o3d.io.read_triangle_mesh(str(obj_path), enable_post_processing=True)
        m.compute_vertex_normals()
        c = m.get_center()
        views = [
            ("Top +Z", [0, 0, 1], [0, 1, 0]),
            ("Bottom -Z", [0, 0, -1], [0, 1, 0]),
            ("Front -Y", [0, -1, 0], [0, 0, 1]),
            ("Back +Y", [0, 1, 0], [0, 0, 1]),
            ("Iso 1", [0.6, -0.7, 0.55], [0, 0, 1]),
            ("Iso 2", [-0.6, 0.7, -0.55], [0, 0, -1]),
        ]
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=640, height=540, visible=False)
        vis.add_geometry(m)
        opt = vis.get_render_option()
        opt.background_color = np.array([0.14, 0.15, 0.18])
        opt.mesh_show_back_face = True
        opt.light_on = False
        vc = vis.get_view_control()
        tiles = []
        for lbl, front, up in views:
            vc.set_lookat(c)
            vc.set_front(front)
            vc.set_up(up)
            vc.set_zoom(0.72)
            vis.poll_events()
            vis.update_renderer()
            vis.poll_events()
            vis.update_renderer()
            im = Image.fromarray((np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8))
            d = ImageDraw.Draw(im)
            d.rectangle([8, 8, 170, 36], fill=(15, 20, 28))
            d.text((16, 14), lbl, fill=(245, 248, 255))
            tiles.append(im)
        vis.destroy_window()
        grid = Image.new("RGB", (640 * 3, 540 * 2), (24, 26, 32))
        for i, im in enumerate(tiles):
            grid.paste(im, ((i % 3) * 640, (i // 3) * 540))
        grid.save(out_png)
        if logger:
            logger.info("[Polish] Refreshed 6-view QA gallery: %s", out_png.name)
        return out_png
    except Exception as exc:
        if logger:
            logger.warning("[Polish] 6-view QA render skipped: %s", exc)
        return None


def reexport_from_polish(
    output_dir: Path,
    config: dict[str, Any] | None = None,
    target_faces: int | None = None,
    tex_size: int | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Promote edited 8K canvas from Blender polish -> Master PNG + zero-blur Web GLB + View OBJ + QA."""
    out_dir = Path(output_dir).resolve()
    cfg = config or load_config(
        out_dir / "ui_run_config.yaml"
        if (out_dir / "ui_run_config.yaml").is_file()
        else PROJECT_ROOT / "config.yaml"
    )
    bundle = discover_artifact_bundle(out_dir)
    art_id = bundle["artifact_id"]
    stem = bundle["stem"]

    edit_tex_path = out_dir / "work" / "polish" / f"{art_id}_edit_8k.png"
    if not edit_tex_path.is_file():
        raise FileNotFoundError(
            f"Edited polish canvas not found: {edit_tex_path}. Build the polish workspace first."
        )

    # 1. Safe non-destructive backup (once, before first polish promotion)
    backup_dir = out_dir / "work" / "backup_before_polish"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for fname in [
        bundle["master_png"].name,
        f"{stem}.glb",
        f"{stem}_view.obj",
        f"{stem}_view.mtl",
        f"{stem}_view.jpg",
    ]:
        src = out_dir / fname
        dst = backup_dir / fname
        if src.is_file() and not dst.is_file():
            shutil.copy2(src, dst)
            if logger:
                logger.info("[Polish] Backed up original %s -> backup_before_polish/", fname)

    # 2. Promote edited 8K PNG directly onto Master texture (exact same Master STL UV -> 0.000 mm drift!)
    shutil.copy2(edit_tex_path, bundle["master_png"])
    if logger:
        logger.info("[Polish] Updated Master 8K texture: %s", bundle["master_png"].name)

    # 3. Export zero-blur 8K Web PBR GLB (reuses edited 8K Diffuse directly + Normal + AO)
    ms_cfg = cfg.get("metashape", {})
    t_faces = int(target_faces or ms_cfg.get("web_glb_target_faces", 250000))
    t_size = int(tex_size or ms_cfg.get("web_glb_texture_size", 8192))
    bake_ao = bool(ms_cfg.get("web_glb_bake_ao", True))

    web_glb_info = export_web_pbr_glb_universal(
        master_obj_path=bundle["master_obj"],
        out_glb_path=bundle["final_glb"],
        config=cfg,
        target_faces=t_faces,
        tex_size=t_size,
        bake_ao=bake_ao,
        logger=logger,
    )
    # Thin sheets: re-apply the weave / stitch relief normal map built by the pipeline
    from core.thin_detail_normal import THIN_DETAIL_NORMAL_NAME, apply_detail_normal_to_glb

    detail_png = out_dir / "work" / THIN_DETAIL_NORMAL_NAME
    if detail_png.is_file() and isinstance(web_glb_info, dict):
        web_glb_info["detail_normal"] = apply_detail_normal_to_glb(bundle["final_glb"], detail_png, logger=logger)
    patch_glb_double_sided(bundle["final_glb"])
    try:
        a_type = json.loads((out_dir / "report.json").read_text(encoding="utf-8")).get("artifact_type")
    except Exception:
        a_type = None
    if thin_upright_wanted(cfg, a_type):
        stand_thin_glb_upright(bundle["final_glb"], logger=logger, **thin_upright_opts(cfg))
    view_info = export_viewer_obj_from_glb(bundle["final_glb"], logger=logger)

    # 4. Refresh 6-view QA gallery (reuse existing qa_6view_*.png filename if present)
    existing_qas = sorted(out_dir.glob("qa_6view_*.png"))
    qa_out = existing_qas[0] if existing_qas else (out_dir / f"qa_6view_{art_id.lower()}.png")
    _render_quick_6view_qa(bundle["master_obj"], qa_out, logger=logger)

    # 5. Update report.json
    rep_path = out_dir / "report.json"
    if rep_path.is_file():
        try:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            rep.setdefault("stage4_texture_projection", {})["web_glb_info"] = web_glb_info
            rep["stage4_texture_projection"]["view_obj_info"] = view_info
            rep["blender_polish_applied"] = True
            rep_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    return {
        "artifact_id": art_id,
        "master_png": str(bundle["master_png"]),
        "final_glb": str(bundle["final_glb"]),
        "web_glb_info": web_glb_info,
        "view_obj_info": view_info,
        "qa_6view": str(qa_out) if qa_out.is_file() else None,
    }


def reexport_batch(root_dir: Path, only_modified: bool = True, logger: logging.Logger | None = None) -> list[dict[str, Any]]:
    """Batch re-export every output folder under `root_dir` that has an edited polish canvas."""
    root = Path(root_dir).resolve()
    results: list[dict[str, Any]] = []
    for edit_png in sorted(root.rglob("work/polish/*_edit_8k.png")):
        out_dir = edit_png.parent.parent.parent
        try:
            bundle = discover_artifact_bundle(out_dir)
            if only_modified and bundle["master_png"].is_file():
                if edit_png.stat().st_mtime <= bundle["master_png"].stat().st_mtime + 1.0:
                    if logger:
                        logger.info("[Batch Polish] Skipping unmodified %s", out_dir.name)
                    continue
            res = reexport_from_polish(out_dir, logger=logger)
            results.append({"output_dir": str(out_dir), "status": "OK", **res})
        except Exception as exc:
            if logger:
                logger.error("[Batch Polish] Failed %s: %s", out_dir.name, exc)
            results.append({"output_dir": str(out_dir), "status": "ERROR", "error": str(exc)})
    return results


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    logger = logging.getLogger("blender_polish")
    parser = argparse.ArgumentParser(description="Blender Texture Paint Polish Workspace CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Create <ID>_polish.blend in an output folder")
    p_build.add_argument("output_dir", type=Path)
    p_build.add_argument("--target-faces", type=int, default=250000)
    p_build.add_argument("--overwrite", action="store_true")

    p_re = sub.add_parser("reexport", help="Re-export Master PNG + GLB + View OBJ + QA after Blender polish")
    p_re.add_argument("output_dir", type=Path)

    p_batch = sub.add_parser("reexport-batch", help="Batch re-export all edited polish workspaces under a folder")
    p_batch.add_argument("root_dir", type=Path)
    p_batch.add_argument("--all", action="store_true", help="Re-export even if edit canvas mtime <= master PNG")

    args = parser.parse_args(argv)
    if args.cmd == "build":
        res = build_polish_workspace(
            args.output_dir,
            target_faces=args.target_faces,
            overwrite_edit_canvas=args.overwrite,
            logger=logger,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "reexport":
        res = reexport_from_polish(args.output_dir, logger=logger)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "reexport-batch":
        res = reexport_batch(args.root_dir, only_modified=not args.all, logger=logger)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
