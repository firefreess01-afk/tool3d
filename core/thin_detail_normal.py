"""Surface-detail normal map for photo-only thin sheets (embroidery, cloth).

The thin-sheet master (`ortho_stitch_matcher.build_clean_heightfield_thin_sheet`) is a clean,
smoothed heightfield: right for the archive geometry, but it carries none of the fabric weave,
small creases or raised stitches, so the web GLB looks like a smooth plastic plate. Metashape's
per-pose half meshes DO carry that relief. This module:

1. moves each pose's half mesh into master space (`T_pose{1,2}_to_master.npy`),
2. measures its height above the matching master face (pose 1 -> +Z face, pose 2 -> -Z face),
3. keeps only the fine part (high-pass, `sigma_mm`): weave, stitches, small creases,
4. writes a tangent-space normal map in the master's own UV layout (`thin_detail_normal.png`),
5. merges it into the GLB's normal texture (`apply_detail_normal_to_glb`).

Geometry and the diffuse texture are not touched.
"""
from __future__ import annotations

import io
import json
import logging
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None

THIN_DETAIL_NORMAL_NAME = "thin_detail_normal.png"  # in <out>/work; re-export after polish reuses it


def _side_faces(verts: np.ndarray, f_v: np.ndarray, sign: float) -> np.ndarray:
    fn = np.cross(verts[f_v[:, 1]] - verts[f_v[:, 0]], verts[f_v[:, 2]] - verts[f_v[:, 0]])
    nz = fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
    return (nz * sign) > 0.5


def _island_affine(verts: np.ndarray, uvs: np.ndarray, f_v: np.ndarray, f_vt: np.ndarray,
                   sel: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Least-squares affine `[u, v, 1] @ C = [x, y]` of one planar UV island + its u-range."""
    pv = f_v[sel].ravel()
    pt = f_vt[sel].ravel()
    _, first = np.unique(pt, return_index=True)
    pv, pt = pv[first], pt[first]
    A = np.column_stack([uvs[pt], np.ones(len(pt))])
    C, *_ = np.linalg.lstsq(A, verts[pv, :2], rcond=None)
    return C, (float(uvs[pt, 0].min()), float(uvs[pt, 0].max()))


def _surface_z(verts: np.ndarray, f_v: np.ndarray, sel: np.ndarray):
    from scipy.interpolate import LinearNDInterpolator

    ids = np.unique(f_v[sel].ravel())
    return LinearNDInterpolator(verts[ids, :2], verts[ids, 2])


def _pose_detail_grid(
    half_mesh_path: Path,
    T_pose_to_master: np.ndarray,
    surf_z,
    sign: float,
    x0: float, y0: float, nx: int, ny: int, res: float,
    sigma_mm: float,
    clip_mm: float,
    max_gap_mm: float = 1.0,
    hole_margin_mm: float = 1.0,
    hole_fade_mm: float = 2.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """High-passed outward height (mm) of one pose's half mesh on the master XY grid."""
    import trimesh
    from scipy.interpolate import LinearNDInterpolator

    m = trimesh.load(str(half_mesh_path), force="mesh", process=False)
    V = np.asarray(m.vertices, dtype=np.float64)
    V = V @ T_pose_to_master[:3, :3].T + T_pose_to_master[:3, 3]
    mm = trimesh.Trimesh(vertices=V, faces=np.asarray(m.faces), process=False)
    vn = np.asarray(mm.vertex_normals)
    # Keep the face that looks at this pose's cameras; drop curled-under skirts and walls
    keep = np.abs(vn[:, 2]) > 0.6
    keep &= (V[:, 0] > x0 - 2) & (V[:, 0] < x0 + nx * res + 2) & (V[:, 1] > y0 - 2) & (V[:, 1] < y0 + ny * res + 2)
    P = V[keep]
    zs = surf_z(P[:, :2])
    ok = np.isfinite(zs)
    r = sign * (P[ok, 2] - zs[ok])  # outward height above the master face
    # The other face was photographed after turning the cloth over, so its folds differ from the
    # master by several mm: only reject gross outliers here, the high-pass removes the folds.
    ok2 = np.abs(r - np.median(r)) < 15.0
    pts, r = P[ok][ok2, :2], r[ok2]
    gx = x0 + (np.arange(nx) + 0.5) * res
    gy = y0 + (np.arange(ny) + 0.5) * res
    GX, GY = np.meshgrid(gx, gy)
    H = LinearNDInterpolator(pts, r)(GX, GY)
    # Only trust cells near a measured point: long interpolated triangles over holes would
    # print straight creases into the normal map.
    hit = np.zeros((ny, nx), dtype=bool)
    ci = np.clip(((pts[:, 0] - x0) / res).astype(np.int64), 0, nx - 1)
    ri = np.clip(((pts[:, 1] - y0) / res).astype(np.int64), 0, ny - 1)
    hit[ri, ci] = True
    near = ndimage.distance_transform_edt(~hit) * res
    gap = near > max_gap_mm
    # Fade in from the rim of every hole: Metashape flares the mesh at hole borders, and a hard
    # cut there prints a dark/light outline around each patch (embroidery looked like stickers).
    inside = ndimage.distance_transform_edt(~gap) * res
    trust = np.clip((inside - hole_margin_mm) / max(hole_fade_mm, 1e-6), 0.0, 1.0)
    valid = np.isfinite(H) & (trust > 0)
    H0 = np.where(valid, H, 0.0)
    s = max(sigma_mm / res, 1.0)
    w = ndimage.gaussian_filter(valid.astype(np.float64), s)
    low = ndimage.gaussian_filter(H0, s) / np.maximum(w, 1e-6)
    D = np.where(valid, H0 - low, 0.0)
    D = np.clip(D, -clip_mm, clip_mm) * trust
    D = ndimage.gaussian_filter(D, 0.6)  # soften the fade edge and facet steps (~0.06 mm)
    info = {
        "points": int(len(pts)),
        "coverage": round(float((trust > 0.5).mean()), 4),
        "detail_std_mm": round(float(D[valid].std()) if valid.any() else 0.0, 4),
    }
    return D, info


def build_thin_detail_normal_map(
    master_uv_obj: Path,
    pose_meshes: list[Path],
    pose_T_to_master: list[np.ndarray],
    out_png: Path,
    tex_size: int = 4096,
    sigma_mm: float = 2.0,
    clip_mm: float = 1.2,
    strength: float = 1.0,
    grid_res_mm: float = 0.1,
    max_slope: float = 0.5,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Write the detail normal map (tangent space, OpenGL / glTF convention) in master UV space.

    `pose_meshes[0]` textures the +Z face, `pose_meshes[1]` the -Z face (thin-sheet convention).
    """
    from core.uv_blender import parse_obj_uv_geometry

    verts, uvs, f_v, f_vt, _, _ = parse_obj_uv_geometry(Path(master_uv_obj))
    verts = np.asarray(verts, np.float64)
    uvs = np.asarray(uvs, np.float64)
    f_v = np.asarray(f_v, np.int64)
    f_vt = np.asarray(f_vt, np.int64)

    x0, y0 = float(verts[:, 0].min()) - 1.0, float(verts[:, 1].min()) - 1.0
    span = max(float(verts[:, 0].max()) - x0 + 1.0, float(verts[:, 1].max()) - y0 + 1.0)
    res = max(float(grid_res_mm), span / 4000.0)  # cap the grid at ~4000 px on the long side
    nx = int(np.ceil((float(verts[:, 0].max()) + 1.0 - x0) / res))
    ny = int(np.ceil((float(verts[:, 1].max()) + 1.0 - y0) / res))

    sides = []
    info: dict[str, Any] = {"grid_res_mm": round(res, 4), "grid": [nx, ny], "sigma_mm": sigma_mm,
                            "strength": strength, "tex_size": int(tex_size)}
    for k, sign in enumerate((1.0, -1.0)):
        sel = _side_faces(verts, f_v, sign)
        C, urange = _island_affine(verts, uvs, f_v, f_vt, sel)
        D, d_info = _pose_detail_grid(
            Path(pose_meshes[k]), np.asarray(pose_T_to_master[k], np.float64), _surface_z(verts, f_v, sel),
            sign, x0, y0, nx, ny, res, sigma_mm, clip_mm,
        )
        gy_, gx_ = np.gradient(D, res)  # d/dy (rows), d/dx (cols)
        gx_, gy_ = gx_ * strength, gy_ * strength
        # Depth noise on glossy silk gives spikes that render as black cracks under low light;
        # real weave / stitch relief stays well under this slope.
        g = np.hypot(gx_, gy_)
        k_lim = np.minimum(1.0, max_slope / np.maximum(g, 1e-9))
        sides.append({"C": C, "urange": urange, "gx": gx_ * k_lim, "gy": gy_ * k_lim})
        info["front" if sign > 0 else "back"] = d_info
        if logger:
            logger.info("[detail-normal] %s face: %s", "+Z" if sign > 0 else "-Z", d_info)

    # Split the texture between the two islands at the gap between their u ranges
    u_split = 0.5 * (min(sides[0]["urange"][1], sides[1]["urange"][1]) + max(sides[0]["urange"][0], sides[1]["urange"][0]))
    front_left = sides[0]["urange"][0] < sides[1]["urange"][0]

    N = int(tex_size)
    out = np.empty((N, N, 3), dtype=np.uint8)
    u = (np.arange(N) + 0.5) / N
    for r0 in range(0, N, 512):
        rows = np.arange(r0, min(r0 + 512, N))
        v = 1.0 - (rows + 0.5) / N
        U, Vv = np.meshgrid(u, v)
        nxv = np.zeros(U.shape)
        nyv = np.zeros(U.shape)
        for k, sd in enumerate(sides):
            in_k = (U < u_split) if (k == 0) == front_left else (U >= u_split)
            if not in_k.any():
                continue
            C = sd["C"]
            X = U[in_k] * C[0, 0] + Vv[in_k] * C[1, 0] + C[2, 0]
            Y = U[in_k] * C[0, 1] + Vv[in_k] * C[1, 1] + C[2, 1]
            ci = (X - x0) / res - 0.5
            ri = (Y - y0) / res - 0.5
            gx = ndimage.map_coordinates(sd["gx"], [ri, ci], order=1, mode="nearest")
            gy = ndimage.map_coordinates(sd["gy"], [ri, ci], order=1, mode="nearest")
            tu = C[0] / max(np.linalg.norm(C[0]), 1e-12)  # surface direction of +u (master XY)
            tv = C[1] / max(np.linalg.norm(C[1]), 1e-12)  # surface direction of +v
            nxv[in_k] = -(gx * tu[0] + gy * tu[1])
            nyv[in_k] = -(gx * tv[0] + gy * tv[1])
        n = np.stack([nxv, nyv, np.ones_like(nxv)], axis=-1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        out[rows] = np.clip((n * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, "RGB").save(out_png)
    info["out_png"] = str(out_png)
    if logger:
        logger.info("[detail-normal] Wrote %s (%dpx)", out_png.name, N)
    return info


# ---------------------------------------------------------------------------- GLB


def _read_glb(raw: bytes) -> tuple[dict[str, Any], bytes]:
    if raw[:4] != b"glTF":
        raise ValueError("not a binary glTF")
    jl, _ = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20:20 + jl].decode("utf-8"))
    off = 20 + jl
    bin_blob = b""
    if off + 8 <= len(raw):
        bl, _ = struct.unpack_from("<II", raw, off)
        bin_blob = raw[off + 8: off + 8 + bl]
    return gltf, bin_blob


def _write_glb(gltf: dict[str, Any], views: list[bytes]) -> bytes:
    """Rebuild buffer 0 from the given bufferView payloads (same order as gltf['bufferViews'])."""
    blob = bytearray()
    for bv, data in zip(gltf["bufferViews"], views):
        while len(blob) % 4:
            blob += b"\x00"
        bv["byteOffset"] = len(blob)
        bv["byteLength"] = len(data)
        bv["buffer"] = 0
        blob += data
    while len(blob) % 4:
        blob += b"\x00"
    gltf["buffers"] = [{"byteLength": len(blob)}]
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(js) % 4:
        js += b" "
    total = 12 + 8 + len(js) + 8 + len(blob)
    return (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))


def apply_detail_normal_to_glb(
    glb_path: Path,
    detail_png: Path,
    out_size: int = 4096,
    jpeg_quality: int = 92,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Merge the detail normal map into every material's normal texture (whiteout blend).

    Needs the GLB to keep the master's UV layout (the Blender web baker does for single-page
    thin sheets). Materials without a normal texture get the detail map as their normal texture.
    """
    glb_path, detail_png = Path(glb_path), Path(detail_png)
    if not (glb_path.is_file() and detail_png.is_file()):
        return {"applied": False, "reason": "missing file"}
    gltf, bin_blob = _read_glb(glb_path.read_bytes())
    views = []
    for bv in gltf.get("bufferViews", []):
        o = int(bv.get("byteOffset", 0))
        views.append(bin_blob[o:o + int(bv["byteLength"])])

    det = Image.open(detail_png).convert("RGB")
    if det.size != (out_size, out_size):
        det = det.resize((out_size, out_size), Image.Resampling.LANCZOS)
    d = np.asarray(det, dtype=np.float32) / 127.5 - 1.0

    done: dict[int, int] = {}  # old image index -> new image index
    for mat in gltf.get("materials", []):
        nt = mat.get("normalTexture")
        base = None
        if nt is not None:
            img_idx = gltf["textures"][nt["index"]]["source"]
            if img_idx in done:
                continue
            im = gltf["images"][img_idx]
            base = Image.open(io.BytesIO(views[im["bufferView"]])).convert("RGB")
            if base.size != (out_size, out_size):
                base = base.resize((out_size, out_size), Image.Resampling.LANCZOS)
            b = np.asarray(base, dtype=np.float32) / 127.5 - 1.0
            n = np.stack([b[..., 0] + d[..., 0], b[..., 1] + d[..., 1], b[..., 2] * d[..., 2]], axis=-1)
        else:
            n = d.copy()
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        rgb = np.clip((n * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgb, "RGB").save(buf, format="JPEG", quality=int(jpeg_quality), subsampling=0)
        data = buf.getvalue()
        if nt is not None:
            im = gltf["images"][img_idx]
            views[im["bufferView"]] = data
            im["mimeType"] = "image/jpeg"
            done[img_idx] = img_idx
        else:
            gltf["bufferViews"].append({"buffer": 0, "byteOffset": 0, "byteLength": len(data)})
            views.append(data)
            gltf.setdefault("images", []).append(
                {"bufferView": len(gltf["bufferViews"]) - 1, "mimeType": "image/jpeg", "name": "DetailNormal"})
            gltf.setdefault("textures", []).append({"source": len(gltf["images"]) - 1})
            mat["normalTexture"] = {"index": len(gltf["textures"]) - 1}
    glb_path.write_bytes(_write_glb(gltf, views))
    info = {"applied": True, "normal_size": int(out_size), "size_mb": round(glb_path.stat().st_size / 1e6, 2)}
    if logger:
        logger.info("[detail-normal] Merged into GLB normal map: %s", info)
    return info
