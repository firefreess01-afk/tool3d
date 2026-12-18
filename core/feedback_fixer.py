"""Stage 6: Post-Build Blender AI Feedback Fixer (Prompt -> Blender 5.x + UV Inpaint -> Before/After).

Runs AFTER Stages 1-5 have finished so the standard STL stays 100% synced with photos
during photogrammetry, and then performs surgical, localized post-build refinements:
  - Smoothing fishing-line / strap indentation creases (`smooth_crease`)
  - Removing auxiliary pins / clips / supports + hole filling (`remove_pin`)
  - Cleaning localized color stains / crease shadows on UV textures (`inpaint_texture_only`)
  - Exporting updated Master `.obj` (exact mm) + Draco+WebP Web `.glb` (meters)
  - Rendering a zoomed-in Before vs. After comparison PNG for operator approval.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import requests
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

from core.renderer import _safe_render_rgb
from core.state import setup_logger, utc_now_iso
from core.system_info import find_blender_info
from core.texture_delight import delight_uv_texture
from core.texture_inpaint import inpaint_obj_textures_from_uv_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BLENDER_SCRIPTS_DIR = PROJECT_ROOT / "blender_scripts"

DEFAULT_BLENDER_PATHS = [
    Path(r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 4.4\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe"),
    Path(r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"),
]


def find_blender(config: dict[str, Any] | None = None) -> Path | None:
    exe, _ = find_blender_info(config)
    if exe is not None:
        return exe
    for cand in DEFAULT_BLENDER_PATHS:
        if cand.exists():
            return cand
    return None


def _extract_radius_mm(prompt: str, default_mm: float) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*mm", prompt.lower())
    if m:
        return max(0.5, min(100.0, float(m.group(1))))
    return default_mm


def is_delight_prompt(prompt: str) -> bool:
    """Detect whole-model shadow/black-tabletop color-cast delighting prompts."""
    p_norm = prompt.lower().replace("xoá", "xóa")
    return any(
        k in p_norm
        for k in (
            "ám màu đen",
            "ám đen",
            "khử bóng",
            "xóa bóng",
            "bóng tối",
            "chụp tối",
            "phông đen",
            "bàn đen",
            "delight",
            "remove shadow",
            "table bounce",
            "làm sáng vùng tối",
        )
    )


def parse_feedback_prompt(
    prompt: str,
    points_3d: list[list[float]],
    stroke_mode: bool | None = None,
    radius_override_mm: float | None = None,
    use_llm: bool = False,
    config: dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Translate Vietnamese/English feedback prompt + 3D target points into a Blender repair plan."""
    if is_delight_prompt(prompt) and not points_3d:
        return {
            "prompt": prompt,
            "action": "delight_shadow",
            "operations": [{"action": "delight_shadow"}],
        }
    if not points_3d:
        raise ValueError("At least one 3D target point is required to localize the feedback edit.")

    p_low = prompt.lower()

    # Optional LLM intent extraction for complex multi-clause prompts
    llm_action = None
    llm_radius = None
    llm_inpaint = None
    if use_llm and config:
        llm_parsed = _try_llm_parse_prompt(prompt, config, logger=logger)
        if llm_parsed:
            llm_action = llm_parsed.get("action")
            llm_radius = llm_parsed.get("radius_mm")
            llm_inpaint = llm_parsed.get("inpaint_texture")

    # Deterministic Vietnamese/English intent classifier (works 100% offline!)
    # Normalize old/new Vietnamese tone placement ("xoá" -> "xóa")
    p_norm = p_low.replace("xoá", "xóa")
    if llm_action in {"remove_pin", "smooth_crease", "inpaint_texture_only"}:
        action = llm_action
    elif any(k in p_norm for k in ("chỉ xóa màu", "chỉ vá màu", "giữ nguyên lưới", "texture only", "chỉ sửa màu", "chỉ inpaint")):
        action = "inpaint_texture_only"
    elif any(k in p_norm for k in ("xóa kim", "kim ghim", "ghim", "vật liệu phụ", "giá đỡ", "remove pin", "delete pin", "xóa vật")):
        action = "remove_pin"
    elif any(k in p_norm for k in ("làm mềm", "vết hằn", "dây cước", "lõm", "nhăn", "smooth", "crease", "indent", "làm phẳng")):
        action = "smooth_crease"
    elif any(k in p_norm for k in ("xóa", "delete", "remove")):
        action = "remove_pin"
    else:
        action = "smooth_crease"

    default_r = 5.0 if action == "remove_pin" else 8.0
    if radius_override_mm is not None:
        radius_mm = float(radius_override_mm)
    elif llm_radius is not None:
        radius_mm = float(llm_radius)
    else:
        radius_mm = _extract_radius_mm(prompt, default_mm=default_r)

    if any(k in p_low for k in ("nhẹ", "subtle", "gentle", "light")):
        strength, iterations = 0.35, 8
    elif any(k in p_low for k in ("mạnh", "strong", "heavy", "sâu")):
        strength, iterations = 0.72, 18
    else:
        strength, iterations = 0.55, 12

    if llm_inpaint is not None:
        inpaint_tex = bool(llm_inpaint)
    elif any(k in p_low for k in ("không sửa màu", "giữ nguyên màu", "no inpaint")):
        inpaint_tex = False
    else:
        inpaint_tex = True

    # Auto-detect stroke (capsule) vs discrete points (pins)
    if stroke_mode is None:
        use_stroke = (action == "smooth_crease") and (len(points_3d) >= 2)
    else:
        use_stroke = bool(stroke_mode) and (len(points_3d) >= 2)

    operations: list[dict[str, Any]] = []
    if use_stroke:
        operations.append(
            {
                "action": action,
                "stroke": [[float(x) for x in pt] for pt in points_3d],
                "radius_mm": radius_mm,
                "strength": strength,
                "iterations": iterations,
                "inpaint_texture": inpaint_tex,
            }
        )
    else:
        for pt in points_3d:
            operations.append(
                {
                    "action": action,
                    "point": [float(x) for x in pt],
                    "radius_mm": radius_mm,
                    "strength": strength,
                    "iterations": iterations,
                    "inpaint_texture": inpaint_tex,
                }
            )

    plan = {
        "prompt": prompt,
        "parsed_action": action,
        "stroke_mode": use_stroke,
        "operations": operations,
    }
    if logger:
        logger.info(
            "Parsed feedback plan | action=%s | ops=%d | radius=%.2f mm | stroke=%s | inpaint=%s",
            action,
            len(operations),
            radius_mm,
            use_stroke,
            inpaint_tex,
        )
    return plan


def _try_llm_parse_prompt(
    prompt: str, config: dict[str, Any], logger: logging.Logger | None = None
) -> dict[str, Any] | None:
    load_dotenv()
    qa_cfg = config.get("qa", {})
    provider = str(qa_cfg.get("vlm_provider", "gemini")).lower()
    sys_msg = (
        "Parse this 3D museum artifact post-processing feedback into JSON with keys: "
        "action ('smooth_crease' | 'remove_pin' | 'inpaint_texture_only'), "
        "radius_mm (number or null), inpaint_texture (boolean). Return ONLY valid JSON."
    )
    try:
        if provider == "gemini":
            key = os.getenv("GEMINI_API_KEY", "").strip()
            if not key or key.startswith("your_"):
                return None
            model = str(qa_cfg.get("gemini_model", "gemini-2.5-flash"))
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
            resp = requests.post(
                url,
                json={
                    "contents": [{"parts": [{"text": f"{sys_msg}\nPrompt: {prompt}"}]}],
                    "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
                },
                timeout=20,
            )
            resp.raise_for_status()
            return json.loads(resp.json()["candidates"][0]["content"]["parts"][0]["text"])
        if provider == "openai":
            key = os.getenv("OPENAI_API_KEY", "").strip()
            if not key or key.startswith("your_"):
                return None
            model = str(qa_cfg.get("openai_model", "gpt-4o"))
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": prompt},
                    ],
                },
                timeout=20,
            )
            resp.raise_for_status()
            return json.loads(resp.json()["choices"][0]["message"]["content"])
    except Exception as exc:
        if logger:
            logger.warning("LLM feedback parser fallback to deterministic rules: %s", exc)
    return None


def pick_feedback_points_3d(obj_path: Path, prompt: str) -> list[list[float]]:
    """Open interactive Open3D window so the user Shift+LeftClicks the exact pin(s) or crease points."""
    print(
        "\n======================================================================\n"
        "  BLENDER FEEDBACK 3D REGION PICKER\n"
        f"  Prompt: {prompt}\n"
        "  - Hold SHIFT + Left-Click on the pin head(s) or start/end of the crease.\n"
        "  - SHIFT + Right-Click undoes the last point.\n"
        "  - Press Q when finished to run Blender repair automatically.\n"
        "======================================================================\n",
        flush=True,
    )
    mesh = o3d.io.read_triangle_mesh(str(obj_path))
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    pcd = mesh.sample_points_uniformly(number_of_points=min(180000, max(40000, len(mesh.vertices))))
    pcd.estimate_normals()

    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(window_name="Shift+Click defect point(s), then press Q", width=1280, height=800)
    vis.add_geometry(pcd)
    vis.run()
    vis.destroy_window()

    picked = vis.get_picked_points()
    if not picked:
        raise RuntimeError("No target points were picked; feedback repair cancelled.")
    pts = np.asarray(pcd.points, dtype=np.float64)[picked]
    return [[float(x) for x in p] for p in pts]


def render_before_after_closeup(
    before_obj: Path,
    after_obj: Path,
    target_points: list[list[float]],
    out_png: Path,
    width: int = 640,
    height: int = 480,
) -> Path:
    """Render a side-by-side close-up of the target edit region BEFORE vs AFTER repair."""
    pts = np.asarray(target_points, dtype=np.float64)
    focus = pts.mean(axis=0)

    def _render_one(obj_path: Path) -> Image.Image:
        r = o3d.visualization.rendering.OffscreenRenderer(width, height)
        r.scene.set_background([0.14, 0.15, 0.18, 1.0])
        r.scene.scene.set_sun_light([0.5, 0.5, -1.0], [1.0, 1.0, 1.0], 70000.0)
        r.scene.scene.enable_sun_light(True)
        r.scene.scene.enable_indirect_light(True)

        loaded = False
        try:
            model = o3d.io.read_triangle_model(str(obj_path))
            if model is not None and len(model.meshes) > 0:
                r.scene.add_model("m", model)
                bbox = r.scene.bounding_box
                loaded = True
        except Exception:
            loaded = False
        if not loaded:
            mesh = o3d.io.read_triangle_mesh(str(obj_path))
            if not mesh.has_vertex_normals():
                mesh.compute_vertex_normals()
            mat = o3d.visualization.rendering.MaterialRecord()
            mat.shader = "defaultLit"
            r.scene.add_geometry("m", mesh, mat)
            bbox = mesh.get_axis_aligned_bounding_box()

        b_min = np.asarray(bbox.get_min_bound(), dtype=np.float64)
        b_max = np.asarray(bbox.get_max_bound(), dtype=np.float64)
        obj_center = 0.5 * (b_min + b_max)
        obj_radius = max(1.0, 0.5 * float(np.linalg.norm(b_max - b_min)))

        # Position camera along outward vector from object center through the defect focus point
        out_dir = focus - obj_center
        if np.linalg.norm(out_dir) < 1e-4:
            out_dir = np.array([0.0, -1.0, 0.5])
        out_dir /= np.linalg.norm(out_dir)
        eye = focus + out_dir * (obj_radius * 1.15)
        up = [0.0, 0.0, 1.0] if abs(out_dir[2]) < 0.9 else [0.0, 1.0, 0.0]

        r.scene.camera.set_projection(
            45.0,
            float(width) / float(height),
            max(obj_radius * 0.02, 1e-3),
            max(obj_radius * 10.0, 10.0),
            o3d.visualization.rendering.Camera.FovType.Vertical,
        )
        r.scene.camera.look_at(focus.tolist(), eye.tolist(), up)
        _ = r.render_to_image()
        return Image.fromarray(_safe_render_rgb(r))

    im_before = _render_one(before_obj)
    im_after = _render_one(after_obj)

    pad = 10
    hdr = 34
    canvas = Image.new("RGB", (2 * width + 3 * pad, height + hdr + 2 * pad), (24, 26, 32))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((pad, 10), "BEFORE REPAIR (Original Build)", fill=(240, 180, 160), font=font)
    draw.text((2 * pad + width, 10), "AFTER BLENDER + INPAINT REPAIR", fill=(160, 240, 180), font=font)
    canvas.paste(im_before, (pad, hdr + pad))
    canvas.paste(im_after, (2 * pad + width, hdr + pad))

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def _run_blender_subprocess(
    blender_exe: Path, script_path: Path, script_args: list[str], timeout: int, logger: logging.Logger
) -> None:
    cmd = [
        str(blender_exe),
        "--background",
        "--factory-startup",
        "--python",
        str(script_path),
        "--",
        *script_args,
    ]
    logger.info("Running Blender headless: %s", blender_exe.name)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if proc.stdout:
        for line in proc.stdout.splitlines():
            if line.strip().startswith("[BLENDER"):
                logger.info("%s", line.strip())
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "")[-1200:]
        raise RuntimeError(f"Blender exited with code {proc.returncode}:\n{err_tail}")


def run_feedback_fix(
    input_obj: Path,
    prompt: str,
    out_dir: Path,
    config: dict[str, Any],
    points_3d: list[list[float]] | None = None,
    stroke_mode: bool | None = None,
    radius_override_mm: float | None = None,
    use_llm: bool = False,
    export_glb: bool = True,
    draco_glb: bool = True,
    render_preview: bool = True,
) -> dict[str, Any]:
    """Execute full Stage 6 post-build Blender + UV Inpainting repair."""
    input_obj = Path(input_obj).resolve()
    out_dir = Path(out_dir).resolve()
    work_dir = out_dir / "work_fix"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(work_dir, name="stl_tex_feedback")

    # Fast-path: 3D-aware whole-model Shadow Delighting & Black-Table Color-Cast Removal
    # (does not modify 3D STL geometry — preserves 0.000000 mm accuracy!)
    if is_delight_prompt(prompt) and not points_3d:
        fixed_obj = out_dir / f"{input_obj.stem}_fixed.obj"
        fixed_mtl = out_dir / f"{input_obj.stem}_fixed.mtl"
        shutil.copy2(input_obj, fixed_obj)
        src_mtl = input_obj.with_suffix(".mtl")
        delight_reports: list[dict[str, Any]] = []
        if src_mtl.exists():
            mtl_lines = src_mtl.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            new_mtl_lines: list[str] = []
            for line in mtl_lines:
                if line.strip().lower().startswith("map_kd "):
                    tex_rel = line.strip()[len("map_kd ") :].strip()
                    src_tex = (input_obj.parent / tex_rel).resolve()
                    dst_tex = out_dir / f"{src_tex.stem}_delit{src_tex.suffix}"
                    if src_tex.exists():
                        dm = delight_uv_texture(
                            obj_path=input_obj,
                            in_tex_path=src_tex,
                            out_tex_path=dst_tex,
                            logger=logger,
                        )
                        delight_reports.append(dm)
                        new_mtl_lines.append(f"map_Kd {dst_tex.name}\n")
                        continue
                new_mtl_lines.append(line)
            fixed_mtl.write_text("".join(new_mtl_lines), encoding="utf-8")
            # Point copied OBJ to fixed MTL
            obj_txt = fixed_obj.read_text(encoding="utf-8", errors="replace")
            obj_txt = re.sub(r"(?m)^mtllib\s+.*$", f"mtllib {fixed_mtl.name}", obj_txt, count=1)
            fixed_obj.write_text(obj_txt, encoding="utf-8")

        report = {
            "completed_at": utc_now_iso(),
            "status": "SUCCESS",
            "action": "delight_shadow",
            "prompt": prompt,
            "outputs": {"fixed_obj": str(fixed_obj), "fixed_mtl": str(fixed_mtl)},
            "delight_reports": delight_reports,
        }
        (out_dir / "feedback_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return report

    blender_exe = find_blender(config)
    if blender_exe is None:
        raise FileNotFoundError(
            "Blender executable not found. Set `blender.executable` in config.yaml."
        )

    if not points_3d:
        points_3d = pick_feedback_points_3d(input_obj, prompt)

    plan = parse_feedback_prompt(
        prompt=prompt,
        points_3d=points_3d,
        stroke_mode=stroke_mode,
        radius_override_mm=radius_override_mm,
        use_llm=use_llm,
        config=config,
        logger=logger,
    )
    plan_path = work_dir / "feedback_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

    fixed_obj = out_dir / f"{input_obj.stem}_fixed.obj"
    fixed_glb = out_dir / f"{input_obj.stem}_fixed.glb"
    uv_mask_json = work_dir / "uv_edit_triangles.json"
    blender_metrics_path = work_dir / "blender_metrics.json"
    timeout_s = int(config.get("blender", {}).get("timeout_seconds", 600))

    # Pass 1: Blender 5.x localized 3D mesh repair -> fixed.obj + uv_edit_triangles.json
    script_path = BLENDER_SCRIPTS_DIR / "blender_feedback_fix.py"
    _run_blender_subprocess(
        blender_exe=blender_exe,
        script_path=script_path,
        script_args=[
            "--input", str(input_obj),
            "--plan", str(plan_path),
            "--out-obj", str(fixed_obj),
            "--uv-mask-json", str(uv_mask_json),
            "--metrics-out", str(blender_metrics_path),
        ],
        timeout=timeout_s,
        logger=logger,
    )
    blender_metrics = json.loads(blender_metrics_path.read_text(encoding="utf-8"))

    # Pass 2: Detail-preserving UV Texture Inpainting on repaired OBJ's PNG textures
    inpaint_dilate = int(config.get("blender", {}).get("inpaint_dilate_px", 4))
    inpaint_metrics = inpaint_obj_textures_from_uv_json(
        obj_path=fixed_obj,
        uv_mask_json_path=uv_mask_json,
        dilate_px=inpaint_dilate,
        save_debug_mask=True,
        logger=logger,
    )

    # Pass 3: Export Draco + WebP Web GLB embedding the ALREADY-INPAINTED crisp textures!
    glb_out_str = None
    if export_glb:
        empty_plan_path = work_dir / "export_only_plan.json"
        empty_plan_path.write_text(json.dumps({"operations": []}), encoding="utf-8")
        glb_args = [
            "--input", str(fixed_obj),
            "--plan", str(empty_plan_path),
            "--out-obj", str(work_dir / "_tmp_export.obj"),
            "--out-glb", str(fixed_glb),
        ]
        if draco_glb:
            glb_args.append("--draco-glb")
        _run_blender_subprocess(
            blender_exe=blender_exe,
            script_path=script_path,
            script_args=glb_args,
            timeout=timeout_s,
            logger=logger,
        )
        glb_out_str = str(fixed_glb) if fixed_glb.exists() else None

    # Pass 4: Close-up Before vs After visual comparison PNG
    comparison_png = work_dir / "before_vs_after.png"
    comp_str = None
    if render_preview:
        try:
            render_before_after_closeup(
                before_obj=input_obj,
                after_obj=fixed_obj,
                target_points=points_3d,
                out_png=comparison_png,
            )
            comp_str = str(comparison_png)
            logger.info("Saved Before/After comparison: %s", comparison_png)
        except Exception as exc:
            logger.warning("Before/After preview render failed (non-fatal): %s", exc)

    report = {
        "completed_at": utc_now_iso(),
        "status": "SUCCESS",
        "prompt": prompt,
        "plan": plan,
        "outputs": {
            "fixed_obj": str(fixed_obj),
            "fixed_glb": glb_out_str,
            "before_vs_after_png": comp_str,
        },
        "blender_metrics": blender_metrics,
        "inpaint_metrics": inpaint_metrics,
    }
    report_path = out_dir / "feedback_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Feedback fix COMPLETED! Output: %s", fixed_obj)
    return report
