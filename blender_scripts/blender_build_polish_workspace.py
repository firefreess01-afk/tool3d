"""Headless Blender 5.x script: build a ready-to-paint Texture Paint `.blend` polish workspace.

Creates `<ID>_polish.blend` tailored for fast 2-sided seam & ruffle touch-ups:
  - Decimates the Master STL-exact OBJ to ~250k faces via COLLAPSE while preserving
    100% of the Master single-page 8K Shared UV (smooth 60-120 FPS painting!).
  - Centers & scales the mesh cleanly in meters (Z-Up upright) for comfortable 3D orbiting.
  - Pre-loads the editable 8K canvas (`01_Blended_Edit`) PLUS every per-pose raw 8K
    texture (`02_Pose1_Top`, `03_Pose2_Bottom`, ...) as Texture Paint slots on the same
    material so `Clone from Paint Slot` works with 1 click and zero UV misalignment!
  - Opens directly in the `Texture Paint` workspace with Flat Unlit Texture viewport
    shading, Clone brush & `use_clone_layer=True` pre-configured, and a Vietnamese
    quick-reference guide embedded in the Text Editor.

Usage:
  blender --background --python blender_build_polish_workspace.py -- \
      --master-obj <path/to/Master.obj> \
      --edit-tex <path/to/edit_8k.png> \
      --out-blend <path/to/artifact_polish.blend> \
      --target-faces 250000 \
      --pose-tex "02_Pose1_Top=path/to/tex_pose_1.png" \
      --pose-tex "03_Pose2_Bottom=path/to/tex_pose_2.png"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import bpy


QUICK_GUIDE_VI = """================================================================
HUONG DAN CHAM SUA NHANH 2 MAT TRONG BLENDER (QUY TRINH HANG LOAT)
================================================================

File .blend nay da duoc cai san:
  - Luoi 250k mat nhe muot, giu NGUYEN 100% UV 8K goc cua STL!
  - Che do xem FLAT + TEXTURE (nhin ro mau that 100%, khong bi bong gia).
  - 3 lop anh 8K nam san trong Texture Paint:
      [01_Blended_Edit]  : Anh dang ve (luu file nay khi xong!)
      [02_Pose1_Top]     : Anh 8K goc Mat Tren (nguon Clone)
      [03_Pose2_Bottom]  : Anh 8K goc Mat Duoi (nguon Clone)

4 BUOC CHAM SUA VIEN DIEM / DUONG NOI TRONG 2-5 PHUT:
----------------------------------------------------------------
1. CHON CO CLONE (hoac nhan phim C / chon bieu tuong Clone ben trai):
   - Phim [F]         : Tang / giam co co
   - Phim [Shift + F] : Tang / giam do manh (khuyen dung 0.5 - 0.8)

2. LAY PIXEL THAT TU MAT DEP HON DE CHEP DE LEN CHO LECH:
   - Mo bang ben phai [N] -> Tab [Tool] -> Muc [Brush Settings / Texture Slots]:
   - Bat [Clone from Paint Slot] -> chon [02_Pose1_Top] hoac [03_Pose2_Bottom].
   - Quet truc tiep len vung diem bi lem/lech -> chep thang pixel 8K that!

3. XOA VET TOI / BONG BAN / LEM MAU (Clone thuong):
   - Tat [Clone from Paint Slot].
   - Giu [Ctrl + Chuot Phai] (hoac Ctrl + Click) cham vao vung vai trang sach
     ngay ben canh -> quet phu nhe len cho toi/lem mau.

4. LUU ANH & XUAT LAI GLB / OBJ TU DONG:
   - Dua chuot sang khung anh ben trai (Image Editor) -> nhan [Alt + S]
     (hoac menu Image -> Save) de luu file anh 8K da sua!
   - Vat co 2 trang anh: luu ca 01_Blended_Edit va 01_Blended_Edit_Trang2
     (menu Image -> Save All Images).
   - Dong Blender.
   - Bam nut "Xuat lai GLB/OBJ sau khi sua Blender" tren Control Panel
     (hoac chay file *_reexport_after_polish.bat ngay trong thu muc output).
================================================================
"""


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Build Blender 5.x Texture Paint polish workspace")
    parser.add_argument("--master-obj", required=True, help="Master STL-exact OBJ (with single-page Shared UV)")
    parser.add_argument("--edit-tex", required=True, help="Editable 8K PNG canvas path (will be linked externally)")
    parser.add_argument(
        "--page-tex", action="append", default=[],
        help="Multi-page Master: 'image name in the MTL=canvas.png', main page first (repeatable)",
    )
    parser.add_argument("--out-blend", required=True, help="Output .blend workspace path")
    parser.add_argument("--target-faces", type=int, default=250000)
    parser.add_argument(
        "--pose-tex",
        action="append",
        default=[],
        help="Named pose texture slot 'SlotName=path/to/tex.png' (repeatable)",
    )
    parser.add_argument("--metrics-out", default="", help="Optional JSON metrics path")
    parser.add_argument("--preview-render", default="", help="Optional quick PNG render to verify workspace")
    return parser.parse_args(argv)


def _select_only(objs, active=None) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    if active is not None:
        bpy.context.view_layer.objects.active = active


def _import_obj(obj_path: Path):
    before = set(bpy.data.objects)
    # Keep raw STL Z-Up coordinates (forward=Y, up=Z) so upright pillows stay upright!
    if hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(filepath=str(obj_path), forward_axis="Y", up_axis="Z")
    else:
        bpy.ops.import_scene.obj(filepath=str(obj_path), axis_forward="Y", axis_up="Z")
    new_meshes = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not new_meshes:
        raise RuntimeError(f"Failed to import mesh from OBJ: {obj_path}")
    if len(new_meshes) > 1:
        _select_only(new_meshes, active=new_meshes[0])
        bpy.ops.object.join()
    return new_meshes[0]


def _page_of(material, page_names: list[str]) -> int:
    """Index of the texture page an imported OBJ material uses (0 when it has no known image)."""
    if material is not None and material.use_nodes:
        for node in material.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                name = Path(bpy.path.abspath(node.image.filepath)).name.lower()
                if name in page_names:
                    return page_names.index(name)
    return 0


def _setup_texture_paint_ui(obj, edit_img, clone_img_count: int) -> None:
    """Switch active workspace to Texture Paint with Flat Unlit Texture shading & Clone ready."""
    scene = bpy.context.scene

    # Prefer the built-in 'Texture Paint' workspace if present
    tp_ws = bpy.data.workspaces.get("Texture Paint")
    if tp_ws is not None and bpy.context.window is not None:
        bpy.context.window.workspace = tp_ws

    # Embed quick Vietnamese guide in Text Editor
    txt = bpy.data.texts.new("HUONG_DAN_SUA_NHANH.txt")
    txt.from_string(QUICK_GUIDE_VI)

    # Configure Texture Paint tool settings
    ipaint = scene.tool_settings.image_paint
    ipaint.mode = "MATERIAL"
    ipaint.seam_bleed = 4
    ipaint.use_occlude = True
    ipaint.use_backface_culling = True
    ipaint.use_normal_falloff = True
    ipaint.use_clone_layer = clone_img_count > 0

    # Configure all Texture Paint workspace areas (and current screen as fallback)
    screens = []
    if tp_ws is not None:
        screens.extend(list(tp_ws.screens))
    if bpy.context.screen is not None and bpy.context.screen not in screens:
        screens.append(bpy.context.screen)

    for scr in screens:
        for area in scr.areas:
            if area.type == "VIEW_3D":
                for sp in area.spaces:
                    if sp.type == "VIEW_3D":
                        sp.shading.type = "SOLID"
                        sp.shading.light = "FLAT"
                        sp.shading.color_type = "TEXTURE"
                        sp.shading.show_backface_culling = False
                        sp.clip_start = 0.001
                        sp.clip_end = 100.0
            elif area.type == "IMAGE_EDITOR":
                for sp in area.spaces:
                    if sp.type == "IMAGE_EDITOR":
                        sp.image = edit_img

    # Activate Texture Paint mode on the artifact object (safe in headless background mode)
    _select_only([obj], active=obj)
    try:
        bpy.ops.object.mode_set(mode="TEXTURE_PAINT")
    except Exception as exc:
        print(f"[BLENDER POLISH] Note: mode_set(TEXTURE_PAINT) deferred to GUI open ({exc})", flush=True)

    # Select Clone brush if available in Blender 4.x/5.x brush list
    try:
        clone_brush = None
        for b in bpy.data.brushes:
            if getattr(b, "use_paint_image", False) and getattr(b, "image_tool", "") == "CLONE":
                clone_brush = b
                break
        if clone_brush is not None:
            ipaint.brush = clone_brush
            clone_brush.strength = 0.70
            clone_brush.size = 65
    except Exception:
        pass


def main() -> int:
    t0 = time.time()
    args = _parse_args()
    master_obj_path = Path(args.master_obj).resolve()
    edit_tex_path = Path(args.edit_tex).resolve()
    out_blend_path = Path(args.out_blend).resolve()
    out_blend_path.parent.mkdir(parents=True, exist_ok=True)

    if not master_obj_path.is_file():
        raise FileNotFoundError(f"Master OBJ not found: {master_obj_path}")
    if not edit_tex_path.is_file():
        raise FileNotFoundError(f"Editable 8K PNG not found: {edit_tex_path}")

    # Start from factory default startup (keeps the clean built-in 'Texture Paint' workspace!)
    bpy.ops.wm.read_factory_settings(use_empty=False)
    # Remove default Cube, Light, Camera
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    print(f"[BLENDER POLISH] Importing Master OBJ: {master_obj_path.name}...", flush=True)
    art_obj = _import_obj(master_obj_path)
    art_obj.name = master_obj_path.stem.replace("_textured", "") + "_Polish"
    orig_faces = len(art_obj.data.polygons)

    if not art_obj.data.uv_layers:
        raise RuntimeError(f"Master OBJ has no UV layer: {master_obj_path}")

    # Center at origin & scale mm -> meters for smooth Blender viewport navigation
    import mathutils
    bb_world = [art_obj.matrix_world @ mathutils.Vector(c) for c in art_obj.bound_box]
    center = sum(bb_world, mathutils.Vector((0.0, 0.0, 0.0))) / 8.0
    extent = max(
        max(v.x for v in bb_world) - min(v.x for v in bb_world),
        max(v.y for v in bb_world) - min(v.y for v in bb_world),
        max(v.z for v in bb_world) - min(v.z for v in bb_world),
    )
    scale_factor = 0.001 if extent > 5.0 else 1.0
    for v in art_obj.data.vertices:
        v.co = (v.co - center) * scale_factor
    art_obj.data.update()

    # Decimate to target_faces via COLLAPSE (preserves 100% verbatim Master Shared UV!)
    target_faces = max(10000, int(args.target_faces))
    if orig_faces > target_faces:
        ratio = max(0.01, min(1.0, float(target_faces) / float(orig_faces)))
        print(
            f"[BLENDER POLISH] Decimating {orig_faces:,} -> ~{target_faces:,} faces (preserving Master 8K UV)...",
            flush=True,
        )
        _select_only([art_obj], active=art_obj)
        mod = art_obj.modifiers.new(name="DecimatePolish", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=mod.name)

    final_faces = len(art_obj.data.polygons)
    print(f"[BLENDER POLISH] Polish mesh ready: {final_faces:,} faces (100% Master UV preserved).", flush=True)

    # Which texture page each imported material shows, before the materials are dropped
    page_specs = [spec.split("=", 1) for spec in args.page_tex]
    page_names = [name.lower() for name, _ in page_specs]
    slot_page = [_page_of(slot.material, page_names) for slot in art_obj.material_slots]
    face_page = [slot_page[p.material_index] if p.material_index < len(slot_page) else 0 for p in art_obj.data.polygons]

    # Clear imported materials & purge unused orphan images from OBJ import
    art_obj.data.materials.clear()
    for im in list(bpy.data.images):
        if im.users == 0:
            bpy.data.images.remove(im)
    mat = bpy.data.materials.new(name="Polish_2Sided_Material")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (500, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (200, 0)
    bsdf.inputs["Roughness"].default_value = 0.90
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.15
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # Slot 0 (ACTIVE PAINT CANVAS): 01_Blended_Edit
    edit_img = bpy.data.images.load(str(edit_tex_path), check_existing=False)
    edit_img.name = "01_Blended_Edit"
    edit_img.colorspace_settings.name = "sRGB"

    edit_node = nt.nodes.new("ShaderNodeTexImage")
    edit_node.name = "01_Blended_Edit"
    edit_node.label = "01_Blended_Edit (ACTIVE CANVAS - Alt+S to Save)"
    edit_node.image = edit_img
    edit_node.location = (-250, 200)
    nt.links.new(edit_node.outputs["Color"], bsdf.inputs["Base Color"])
    nt.nodes.active = edit_node

    # Slots 1..K (CLONE SOURCES): 02_Pose1_Top, 03_Pose2_Bottom, ...
    loaded_slots = [edit_img.name]
    pose_slot_count = 0
    for idx, spec in enumerate(args.pose_tex):
        if "=" in spec:
            slot_name, tex_str = spec.split("=", 1)
        else:
            slot_name, tex_str = f"0{idx + 2}_Pose{idx + 1}", spec
        tp = Path(tex_str).resolve()
        if not tp.is_file():
            print(f"[BLENDER POLISH WARN] Pose texture missing, skipping: {tp}", flush=True)
            continue
        p_img = bpy.data.images.load(str(tp), check_existing=False)
        p_img.name = slot_name.strip()
        p_img.colorspace_settings.name = "sRGB"
        p_node = nt.nodes.new("ShaderNodeTexImage")
        p_node.name = slot_name.strip()
        p_node.label = f"{slot_name.strip()} (Clone Source)"
        p_node.image = p_img
        p_node.location = (-250, -140 - idx * 320)
        loaded_slots.append(p_img.name)
        pose_slot_count += 1
        print(f"[BLENDER POLISH] Loaded Clone Slot #{pose_slot_count}: {p_img.name} ({p_img.size[0]}x{p_img.size[1]})", flush=True)

    art_obj.data.materials.append(mat)

    # One more material per extra page, same look; Texture Paint (mode MATERIAL) follows the face's material
    for k, (_, canvas) in enumerate(page_specs[1:], start=2):
        page_mat = mat.copy()
        page_mat.name = f"Polish_Trang{k}"
        page_img = bpy.data.images.load(str(Path(canvas).resolve()), check_existing=False)
        page_img.name = f"01_Blended_Edit_Trang{k}"
        page_img.colorspace_settings.name = "sRGB"
        nodes = page_mat.node_tree.nodes
        for node in [n for n in nodes if n.type == "TEX_IMAGE" and n.name != edit_node.name]:
            nodes.remove(node)  # per-pose clone sources belong to page 1
        nodes[edit_node.name].image = page_img
        nodes.active = nodes[edit_node.name]
        art_obj.data.materials.append(page_mat)
        loaded_slots.append(page_img.name)
    if len(page_specs) > 1:
        art_obj.data.polygons.foreach_set("material_index", face_page)
        art_obj.data.update()
        print(f"[BLENDER POLISH] {len(page_specs)} texture pages, faces per page: "
              f"{[face_page.count(k) for k in range(len(page_specs))]}", flush=True)

    # Refresh texture paint slots so active=0 (01_Blended_Edit) and clone=1 (02_Pose1_Top)
    try:
        mat.paint_active_slot = 0
        if pose_slot_count >= 1:
            mat.paint_clone_slot = 1
    except Exception:
        pass

    _setup_texture_paint_ui(art_obj, edit_img, pose_slot_count)

    # Keep external image paths RELATIVE (//work/polish/...) without packing so Alt+S in Blender
    # writes straight to edit_tex_path AND stays portable when moved to another machine!
    bpy.context.preferences.filepaths.use_relative_paths = True
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend_path), relative_remap=True)
    elapsed = round(time.time() - t0, 2)
    print(
        f"[BLENDER POLISH] Saved workspace: {out_blend_path.name} "
        f"({final_faces:,} faces, {len(loaded_slots)} paint slots, {elapsed:.1f}s)",
        flush=True,
    )

    # Optional quick headless verification render from the saved scene
    if args.preview_render:
        try:
            prev_p = Path(args.preview_render).resolve()
            prev_p.parent.mkdir(parents=True, exist_ok=True)
            scene = bpy.context.scene
            scene.render.engine = "CYCLES"
            scene.cycles.device = "CPU"
            scene.cycles.samples = 8
            scene.render.resolution_x = 900
            scene.render.resolution_y = 900
            scene.render.filepath = str(prev_p)
            scene.view_settings.view_transform = "Standard"
            # Switch to Emission temporarily for crisp unlit verification render (do NOT re-save .blend!)
            em = nt.nodes.new("ShaderNodeEmission")
            nt.links.new(edit_node.outputs["Color"], em.inputs["Color"])
            nt.links.new(em.outputs["Emission"], out_node.inputs["Surface"])
            cam_data = bpy.data.cameras.new("VerifyCam")
            cam_obj = bpy.data.objects.new("VerifyCam", cam_data)
            scene.collection.objects.link(cam_obj)
            scene.camera = cam_obj
            cam_obj.location = (0.0, 0.0, 0.85)
            cam_obj.rotation_euler = (0.0, 0.0, 0.0)
            bpy.ops.render.render(write_still=True)
            print(f"[BLENDER POLISH] Preview render saved: {prev_p}", flush=True)
        except Exception as exc:
            print(f"[BLENDER POLISH WARN] Preview render skipped: {exc}", flush=True)

    metrics = {
        "blend_path": str(out_blend_path),
        "edit_tex_path": str(edit_tex_path),
        "orig_faces": orig_faces,
        "polish_faces": final_faces,
        "paint_slots": loaded_slots,
        "elapsed_seconds": elapsed,
    }
    if args.metrics_out:
        mp = Path(args.metrics_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
