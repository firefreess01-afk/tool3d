"""Blender 5.x Headless Web PBR GLB Baker (Decimate + Diffuse + Normal + AO -> Meters Y-Up GLB).

Drop-in replacement for Metashape's Web PBR GLB export when using RealityScan (or standalone).
Takes a full-resolution Master Archival OBJ (mm, Z-Up) + 8K textures and outputs a lightweight
glTF 2.0 `.glb` in meters (Y-Up, identical coordinate convention to Metashape `gltf_y_up=True`):
  1. Preserves Master OBJ untouched; duplicates and decimates a web copy to `--target-faces`.
  2. Unwraps a clean single-page UV atlas (`--texture-size`, e.g. 4096 or 8192).
  3. Uses Cycles (auto-enabling CUDA/OPTIX GPU when available, else CPU) to bake:
       - Diffuse Color transferred from full-resolution Master OBJ
       - Tangent-Space Normal Map baked from full-resolution Master geometry
       - Ambient Occlusion (AO) map baked from full-resolution Master geometry (optional)
  4. Wires glTF 2.0 compliant Principled BSDF + `glTF Material Output` Occlusion node.
  5. Exports meters-scaled (`0.001`), Y-Up `.glb` with JPEG-compressed textures.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bake lightweight Web PBR GLB from Master OBJ in Blender 5.x")
    p.add_argument("--in-obj", type=str, required=True, help="Master archival textured .obj (mm, Z-Up)")
    p.add_argument("--out-glb", type=str, required=True, help="Output Web PBR .glb (meters, Y-Up)")
    p.add_argument("--target-faces", type=int, default=200000, help="Target triangle count for web GLB")
    p.add_argument("--texture-size", type=int, default=4096, help="Baked PBR texture size (px)")
    p.add_argument("--no-ao", action="store_true", help="Skip Ambient Occlusion map baking")
    p.add_argument("--normal-size", type=int, default=0, help="Normal map size in px (0 = --texture-size)")
    p.add_argument("--no-normal", action="store_true",
                   help="Skip the Normal map (flat plates: the bake ray-casts a saw-tooth onto thin edge walls)")
    p.add_argument("--metallic", type=float, default=0.0, help="Principled BSDF Metallic (bare metal plates ~0.5)")
    p.add_argument("--metal-mask", action="store_true",
                   help="Metal only where the photo colour is bright and grey; dark or coloured parts (cord, paint) stay matte")
    p.add_argument("--roughness", type=float, default=0.90, help="Principled BSDF Roughness (0.95+ for matte cloth)")
    p.add_argument("--specular-ior", type=float, default=0.12, help="Principled BSDF Specular IOR Level (0.03-0.05 for matte cloth)")
    p.add_argument("--metrics-out", type=str, default="", help="Optional output metrics JSON path")
    return p.parse_args(argv)


def _configure_cycles_device(scene) -> str:
    """Enable GPU (OPTIX/CUDA) for Cycles baking when available, falling back cleanly to CPU."""
    scene.render.engine = "CYCLES"
    scene.cycles.use_denoising = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if d.type == dev_type]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = d.type == dev_type
                    scene.cycles.device = "GPU"
                    print(f"[BLENDER] Cycles GPU baking enabled ({dev_type}: {gpu_devs[0].name})", flush=True)
                    return dev_type
            except Exception:
                continue
    except Exception:
        pass
    scene.cycles.device = "CPU"
    print("[BLENDER] Cycles CPU baking enabled.", flush=True)
    return "CPU"


def _ensure_gltf_ao_node_group():
    """Create the standard `glTF Material Output` node group recognized by Blender's glTF exporter."""
    grp_name = "glTF Material Output"
    grp = bpy.data.node_groups.get(grp_name)
    if grp is None:
        grp = bpy.data.node_groups.new(grp_name, "ShaderNodeTree")
        if hasattr(grp, "interface"):
            grp.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
        else:
            grp.inputs.new("NodeSocketFloat", "Occlusion")
    return grp


def _bake_openness(nt, scene, web_obj, size: int = 1024):
    """Occlusion over the whole object size (the exported AO map only looks 10 mm away, so the inside of a
    cup counts as open there). Only steers the metal mask; not exported."""
    img = bpy.data.images.new("WebOpenness", width=size, height=size, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    node = nt.nodes.new("ShaderNodeTexImage")
    node.image = img
    nt.nodes.active = node
    if scene.world is None:
        scene.world = bpy.data.worlds.new("WebWorld")
    light, bake = scene.world.light_settings, scene.render.bake
    old = light.distance, bake.use_selected_to_active
    light.distance, bake.use_selected_to_active = 2.0 * max(web_obj.dimensions), False
    scene.cycles.samples = 32
    hidden = [o for o in scene.objects if o is not web_obj and not o.hide_render]
    for o in hidden:  # the master lies on the same surface and would shade every point
        o.hide_render = True
    try:
        _select_only([web_obj], active=web_obj)
        bpy.ops.object.bake(type="AO")
    finally:
        light.distance, bake.use_selected_to_active = old
        nt.nodes.remove(node)
        for o in hidden:
            o.hide_render = False
    return img


def _metal_mask_nodes(nt, bsdf, diff_img, open_img, metallic: float, roughness: float, size: int = 2048) -> float:
    """Metallic / Roughness texture from the photo colour (glTF: G = roughness, B = metallic).

    Closed-in places (inside of a cup) fade to non-metal: a viewer has nothing for them to reflect and they
    would turn black with bright stains, while the photo colour already holds their real light."""
    import numpy as np

    def pixels(img) -> "np.ndarray":
        # Read the image itself: a copy() of a freshly baked image comes back black.
        w, h = img.size
        a = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(a)
        a = a.reshape(h, w, 4)[..., :3]
        k = min(w, h) // size
        if k > 1 and w == h == k * size:
            return a.reshape(size, k, size, k, 3).mean((1, 3))
        return a[(np.arange(size) * h // size)[:, None], (np.arange(size) * w // size)[None, :]]

    rgb = pixels(diff_img)
    hi, lo = rgb.max(-1), rgb.min(-1)
    m = np.clip((hi - 0.25) / 0.2, 0, 1) * np.clip((0.45 - (hi - lo) / np.maximum(hi, 1e-3)) / 0.25, 0, 1)
    m = m * np.clip((pixels(open_img)[..., 0] - 0.55) / 0.25, 0, 1)
    for ax in (0, 1):  # box blur: material changes over ~0.3 % of the page, not per scratch
        m = sum(np.roll(m, k, axis=ax) for k in range(-3, 4)) / 7.0
    out = np.ones((size, size, 4), dtype=np.float32)
    out[..., 1] = 0.85 - (0.85 - roughness) * m
    out[..., 2] = metallic * m
    img = bpy.data.images.new("WebMetalRough", width=size, height=size, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(out.ravel())
    img.update()
    img.pack()
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    print(f"[BLENDER] Metal mask: {100 * float(m.mean()):.0f}% of the page is bare metal.", flush=True)
    return float(m.mean())


def _select_only(objs: list, active=None) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    if active is not None:
        bpy.context.view_layer.objects.active = active
    elif objs:
        bpy.context.view_layer.objects.active = objs[0]


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    t0 = time.time()
    metal_share = None  # share of the texture page treated as bare metal; 0 with --metal-mask means it failed
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    in_obj = Path(args.in_obj).resolve()
    out_glb = Path(args.out_glb).resolve()
    if not in_obj.is_file():
        raise FileNotFoundError(f"Master OBJ not found: {in_obj}")
    out_glb.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.obj_import(filepath=str(in_obj), forward_axis="Y", up_axis="Z")
    mesh_objs = [o for o in scene.objects if o.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError(f"No mesh imported from {in_obj}")

    # Join multiple OBJ groups into a single master mesh object for unified baking
    if len(mesh_objs) > 1:
        _select_only(mesh_objs, active=mesh_objs[0])
        bpy.ops.object.join()
    master_obj = [o for o in scene.objects if o.type == "MESH"][0]
    master_obj.name = "MasterHighRes"

    orig_faces = len(master_obj.data.polygons)
    tex_size = int(args.texture_size)
    target_faces = int(args.target_faces)
    baked_maps: list[str] = ["DiffuseMap"]
    device_used = "NONE"

    # Compute bounding box diagonal for tight, ruffle-safe cage extrusion distance.
    # NOTE: Overly large cage extrusion (e.g. 1.5% of diag = 10mm on a pillow) shoots bake rays
    # straight through thin ruffled rims onto the back face! Using 0.25% (~1.5mm) captures all
    # decimation differences cleanly without cross-side bleed.
    bb = master_obj.bound_box
    xs = [p[0] for p in bb]
    ys = [p[1] for p in bb]
    zs = [p[2] for p in bb]
    diag = math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2)
    cage_extrusion = max(0.2, min(3.0, diag * 0.0025))

    # Enforce Standard sRGB view transform so AgX/Filmic never shifts baked colors
    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    except Exception:
        pass

    need_decimate = orig_faces > target_faces and target_faces > 0
    need_bake = need_decimate or (len(master_obj.data.materials) > 1) or (not args.no_ao)

    if need_bake:
        device_used = _configure_cycles_device(scene)

        # Duplicate master -> web low-poly copy
        web_obj = master_obj.copy()
        web_obj.data = master_obj.data.copy()
        web_obj.name = "WebPBR"
        scene.collection.objects.link(web_obj)

        if need_decimate:
            ratio = max(0.01, min(1.0, float(target_faces) / float(orig_faces)))
            print(f"[BLENDER] Decimating {orig_faces:,} -> ~{target_faces:,} faces (ratio={ratio:.4f})...", flush=True)
            _select_only([web_obj], active=web_obj)
            mod = web_obj.modifiers.new(name="DecimateWeb", type="DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = ratio
            mod.use_collapse_triangulate = True
            bpy.ops.object.modifier_apply(modifier=mod.name)

        # Preserve existing clean single-page UV across Collapse Decimation!
        # Blender's COLLAPSE decimate retains the Master OBJ's UV map automatically, avoiding
        # Smart UV Project's catastrophic fragmentation (which splits organic ruffles into 20,000+
        # tiny islands and wastes ~65% of the 8K texture on empty black margins!).
        has_single_clean_uv = (len(master_obj.data.materials) <= 1) and bool(web_obj.data.uv_layers)
        if not has_single_clean_uv:
            print(f"[BLENDER] Unwrapping single-page {tex_size}px UV for multi-material Web PBR copy...", flush=True)
            _select_only([web_obj], active=web_obj)
            if not web_obj.data.uv_layers:
                web_obj.data.uv_layers.new(name="UVMap")
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(
                angle_limit=math.radians(82.0),
                island_margin=0.0005,
                area_weight=1.0,
                correct_aspect=True,
            )
            try:
                bpy.ops.uv.pack_islands(margin=0.0008, rotate=True)
            except Exception:
                pass
            bpy.ops.object.mode_set(mode="OBJECT")
        else:
            print("[BLENDER] Preserving Master single-page UV map on decimated Web PBR copy (maximum texel density).", flush=True)

        # Create clean PBR material on web_obj
        web_obj.data.materials.clear()
        pbr_mat = bpy.data.materials.new(name="WebPBRMat")
        pbr_mat.use_nodes = True
        nt = pbr_mat.node_tree
        nt.nodes.clear()
        out_node = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = float(max(0.0, min(1.0, args.roughness)))
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = float(max(0.0, min(1.0, args.metallic)))
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = float(max(0.0, min(1.0, args.specular_ior)))
        nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
        web_obj.data.materials.append(pbr_mat)

        # Ensure master materials emit pure diffuse color cleanly during Cycles bake
        for m in master_obj.data.materials:
            if m and m.use_nodes:
                for n in m.node_tree.nodes:
                    if n.type == "BSDF_PRINCIPLED":
                        if "Metallic" in n.inputs:
                            n.inputs["Metallic"].default_value = 0.0

        scene.render.bake.use_selected_to_active = True
        scene.render.bake.cage_extrusion = cage_extrusion
        scene.render.bake.max_ray_distance = cage_extrusion * 3.0
        scene.render.bake.margin = max(16, tex_size // 256)
        if hasattr(scene.render.bake, "margin_type"):
            scene.render.bake.margin_type = "EXTEND"
        scene.render.bake.use_clear = True

        # 1. Diffuse Color:
        #    When single-page Master UV was preserved across Collapse Decimation AND the Master
        #    material has a direct 2D texture image, REUSE that exact Master texture directly
        #    (zero Cycles raycast re-baking -> 100% original 8K sharpness, 0% blur loss!).
        src_diff_img = None
        if has_single_clean_uv and master_obj.data.materials:
            m0 = master_obj.data.materials[0]
            if m0 and m0.use_nodes:
                for n in m0.node_tree.nodes:
                    if n.type == "TEX_IMAGE" and n.image is not None:
                        src_diff_img = n.image
                        break

        if src_diff_img is not None:
            diff_img = src_diff_img.copy()
            diff_img.name = "WebDiffuse"
            if diff_img.size[0] > tex_size or diff_img.size[1] > tex_size:
                diff_img.scale(tex_size, tex_size)
            diff_img.colorspace_settings.name = "sRGB"
            diff_node = nt.nodes.new("ShaderNodeTexImage")
            diff_node.image = diff_img
            nt.nodes.active = diff_node
            nt.links.new(diff_node.outputs["Color"], bsdf.inputs["Base Color"])
            print(
                f"[BLENDER] Reusing exact Master Diffuse directly ({diff_img.size[0]}x{diff_img.size[1]}px, zero re-bake blur!).",
                flush=True,
            )
        else:
            diff_img = bpy.data.images.new("WebDiffuse", width=tex_size, height=tex_size, alpha=False)
            diff_img.colorspace_settings.name = "sRGB"
            diff_node = nt.nodes.new("ShaderNodeTexImage")
            diff_node.image = diff_img
            nt.nodes.active = diff_node

            scene.cycles.samples = 4
            if hasattr(scene.cycles, "filter_width"):
                scene.cycles.filter_width = 0.8
            scene.render.bake.use_pass_direct = False
            scene.render.bake.use_pass_indirect = False
            scene.render.bake.use_pass_color = True
            _select_only([master_obj, web_obj], active=web_obj)
            print(f"[BLENDER] Baking {tex_size}px Diffuse map...", flush=True)
            bpy.ops.object.bake(type="DIFFUSE")
            nt.links.new(diff_node.outputs["Color"], bsdf.inputs["Base Color"])

        # 2. Bake Tangent-Space Normal Map (only meaningful when decimated from high-res)
        if need_decimate and not args.no_normal:
            try:
                norm_size = min(tex_size, args.normal_size) if args.normal_size > 0 else tex_size
                norm_img = bpy.data.images.new("WebNormal", width=norm_size, height=norm_size, alpha=False)
                norm_img.colorspace_settings.name = "Non-Color"
                norm_tex = nt.nodes.new("ShaderNodeTexImage")
                norm_tex.image = norm_img
                nt.nodes.active = norm_tex
                scene.cycles.samples = 4
                scene.render.bake.normal_space = "TANGENT"
                _select_only([master_obj, web_obj], active=web_obj)
                print(f"[BLENDER] Baking {norm_size}px Normal map...", flush=True)
                bpy.ops.object.bake(type="NORMAL")
                norm_map = nt.nodes.new("ShaderNodeNormalMap")
                nt.links.new(norm_tex.outputs["Color"], norm_map.inputs["Color"])
                nt.links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])
                baked_maps.append("NormalMap")
            except Exception as exc:
                print(f"[BLENDER WARN] NormalMap bake skipped: {exc}", flush=True)

        # 3. Bake Ambient Occlusion (AO)
        if not args.no_ao:
            try:
                ao_size = min(tex_size, 4096)
                ao_img = bpy.data.images.new("WebAO", width=ao_size, height=ao_size, alpha=False)
                ao_img.colorspace_settings.name = "Non-Color"
                ao_tex = nt.nodes.new("ShaderNodeTexImage")
                ao_tex.image = ao_img
                nt.nodes.active = ao_tex
                scene.cycles.samples = 16
                _select_only([master_obj, web_obj], active=web_obj)
                print(f"[BLENDER] Baking {ao_size}px Ambient Occlusion map...", flush=True)
                bpy.ops.object.bake(type="AO")
                gltf_grp = _ensure_gltf_ao_node_group()
                gltf_out = nt.nodes.new("ShaderNodeGroup")
                gltf_out.node_tree = gltf_grp
                nt.links.new(ao_tex.outputs["Color"], gltf_out.inputs["Occlusion"])
                baked_maps.append("OcclusionMap")
            except Exception as exc:
                print(f"[BLENDER WARN] OcclusionMap bake skipped: {exc}", flush=True)

        if args.metal_mask and args.metallic > 0:
            open_img = _bake_openness(nt, scene, web_obj)
            metal_share = _metal_mask_nodes(nt, bsdf, diff_img, open_img, float(args.metallic), float(args.roughness))
            baked_maps.append("MetalRoughMap")

        export_obj = web_obj
    else:
        export_obj = master_obj

    # Scale mm -> meters (0.001) and export Y-Up GLB matching Metashape's gltf_y_up=True!
    export_obj.scale = (0.001, 0.001, 0.001)
    bpy.context.view_layer.update()
    _select_only([export_obj], active=export_obj)

    export_kwargs = dict(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_image_format="JPEG",
        export_jpeg_quality=94,
    )
    try:
        bpy.ops.export_scene.gltf(**export_kwargs)
    except TypeError:
        export_kwargs.pop("export_jpeg_quality", None)
        bpy.ops.export_scene.gltf(**export_kwargs)

    if not out_glb.is_file():
        raise RuntimeError(f"Blender failed to export Web PBR GLB: {out_glb}")

    elapsed = round(time.time() - t0, 2)
    size_mb = round(out_glb.stat().st_size / (1024 * 1024), 2)
    metrics = {
        "out_glb_path": str(out_glb),
        "backend": f"blender_cycles_{device_used.lower()}",
        "faces": int(len(export_obj.data.polygons)),
        "vertices": int(len(export_obj.data.vertices)),
        "texture_size": tex_size,
        "texture_format": "JPEG",
        "baked_maps": baked_maps,
        "metal_share": metal_share,
        "size_mb": size_mb,
        "elapsed_seconds": elapsed,
    }
    print(
        f"[BLENDER] Web PBR GLB ready in {elapsed}s ({metrics['faces']:,} faces, {size_mb} MB, maps={baked_maps}).",
        flush=True,
    )
    if args.metrics_out:
        m_path = Path(args.metrics_out)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    try:
        sys.exit(main(argv))
    except Exception as exc:
        print(f"[BLENDER ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
