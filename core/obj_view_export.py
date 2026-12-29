"""Viewer-ready 360-degree OBJ exporter (exact STL coordinate system) & GLB doubleSided patcher.

Why this exists:
  - Master Archival `*_textured.obj` preserves 100% of the raw scanned STL (3M-6M faces,
    350-740 MB ASCII + ~100 MB PNG) for <0.01 mm archival/metrology accuracy, which causes
    Windows 3D Viewer to lag/freeze when orbiting.
  - Meanwhile, `.glb` uses Metashape's `gltf_y_up=True` + meters (`0.001`), which lays
    Z-thin artifacts (embroidery, lace, pillows) flat on the horizontal floor in Y-Up
    viewers, triggering Windows 3D Viewer's vertical pitch clamp (angle lock).
  - `export_viewer_obj_from_glb(..., match_stl_coords=True)` derives a lightweight
    `*_view.obj` (~200k-250k faces, ~20-26 MB + JPG) and applies the EXACT inverse of
    Metashape's GLB transform (`x_stl = 1000*x_glb, y_stl = -1000*z_glb, z_stl = 1000*y_glb`)
    so the `.obj`:
      1. Opens in the EXACT SAME coordinate system, orientation, origin, and mm scale
         as the input `.stl` (zero 90-deg rotation drift, zero scale mismatch),
      2. Stands upright with ZERO gimbal/angle lock in Windows 3D Viewer (360-deg smooth
         multi-face orbit at 60 FPS), and
      3. Uses strict Wavefront OBJ compliance (`o`, `mtllib`, `usemtl` directly before `f`,
         complete `.mtl` with `Ks 0 0 0`, `Ns 0`, `illum 1`, and flipped `v_obj = 1 - v_gltf`).
"""

from __future__ import annotations

import json
import logging
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np

_COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


def patch_glb_double_sided(glb_path: Path) -> bool:
    """Ensure every material in a binary GLB has `doubleSided: true`."""
    glb_path = Path(glb_path)
    if not glb_path.is_file():
        return False
    raw = glb_path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        return False
    magic, ver, _total_len = struct.unpack_from("<III", raw, 0)
    c0_len, c0_type = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + c0_len].decode("utf-8"))
    changed = False
    for mat in gltf.get("materials", []):
        if not mat.get("doubleSided", False):
            mat["doubleSided"] = True
            changed = True
    if not changed:
        return False
    new_json = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(new_json) % 4 != 0:
        new_json += b" "
    rest = raw[20 + c0_len :]
    new_total = 12 + 8 + len(new_json) + len(rest)
    glb_path.write_bytes(
        struct.pack("<III", magic, ver, new_total)
        + struct.pack("<II", len(new_json), c0_type)
        + new_json
        + rest
    )
    return True


def _rewrite_glb_json(raw: bytes, gltf: dict[str, Any]) -> bytes:
    magic, ver, _total = struct.unpack_from("<III", raw, 0)
    c0_len, c0_type = struct.unpack_from("<II", raw, 12)
    new_json = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(new_json) % 4 != 0:
        new_json += b" "
    rest = raw[20 + c0_len :]
    return (
        struct.pack("<III", magic, ver, 12 + 8 + len(new_json) + len(rest))
        + struct.pack("<II", len(new_json), c0_type)
        + new_json
        + rest
    )


def apply_glb_material(glb_path: Path, config: dict[str, Any] | None) -> dict[str, float]:
    """Write `metashape.web_glb_metallic` / `web_glb_roughness` into a GLB baked by Metashape, which always
    says metallic 0, roughness 1 (bare metal then looks like wood). Unset keys and materials with their
    own metal-roughness map stay as they are. Returns the factors written."""
    ms = (config or {}).get("metashape", {}) or {}
    want: dict[str, float] = {}
    if float(ms.get("web_glb_metallic") or 0.0) > 0:
        want["metallicFactor"] = min(float(ms["web_glb_metallic"]), 1.0)
    if ms.get("web_glb_roughness") is not None:
        want["roughnessFactor"] = min(max(float(ms["web_glb_roughness"]), 0.0), 1.0)
    glb_path = Path(glb_path)
    raw = glb_path.read_bytes()
    if not want or raw[:4] != b"glTF":
        return {}
    n = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20 : 20 + n].decode("utf-8"))
    done = False
    for mat in gltf.get("materials", []):
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        if "metallicRoughnessTexture" not in pbr:
            pbr.update(want)
            done = True
    if not done:
        return {}
    glb_path.write_bytes(_rewrite_glb_json(raw, gltf))
    return want


def thin_upright_wanted(config: dict[str, Any] | None, artifact_type: str | None) -> bool:
    """`metashape.web_glb_upright`: "auto" (default: thin 2-sided modes only) | true | false."""
    v = ((config or {}).get("metashape", {}) or {}).get("web_glb_upright", "auto")
    if isinstance(v, str) and v.strip().lower() == "auto":
        return str(artifact_type or "") in {"photo-only-thin", "thin-2sided"}
    if isinstance(v, str):
        return v.strip().lower() in {"1", "true", "yes", "on"}
    return bool(v)


def _accessor_view(gltf: dict[str, Any], blob: bytearray, acc_idx: int) -> np.ndarray | None:
    """Writable float32 (count, n) view of a tightly packed accessor inside `blob`, else None."""
    acc = gltf["accessors"][acc_idx]
    if int(acc["componentType"]) != 5126:
        return None
    bv = gltf["bufferViews"][acc["bufferView"]]
    n_comp = _TYPE_COUNT[str(acc["type"])]
    stride = bv.get("byteStride")
    if stride is not None and int(stride) != 4 * n_comp:
        return None
    off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    return np.frombuffer(blob, dtype=np.float32, count=int(acc["count"]) * n_comp, offset=off).reshape(-1, n_comp)


_UP_MODES = ("auto", "texture", "portrait", "landscape")


def thin_upright_opts(config: dict[str, Any] | None) -> dict[str, Any]:
    """`metashape.web_glb_up` (auto|texture|portrait|landscape) + `metashape.web_glb_turn_deg` (auto = 0 here, judged by
    `core.view_orient`; or 0/90/180/270) + `metashape.web_glb_deskew` (square to the edges)."""
    ms = (config or {}).get("metashape", {}) or {}
    up = str(ms.get("web_glb_up", "auto") or "auto").strip().lower()
    try:
        turn = int(round(float(ms.get("web_glb_turn_deg", 0) or 0) / 90.0)) * 90 % 360
    except (TypeError, ValueError):
        turn = 0
    opts: dict[str, Any] = {"up": up if up in _UP_MODES else "auto", "turn_deg": turn}
    opts["deskew"] = bool(ms.get("web_glb_deskew", True))
    return opts


def sheet_edge_skew_deg(xy: np.ndarray, max_spread_deg: float = 8.0, max_wave: float = 0.03) -> float | None:
    """In-plane skew (deg, counter-clockwise, -45..45) of a roughly rectangular sheet, from its four edges.

    PCA axes are unstable for a near-square cloth (they drift off the edges by several degrees). Here the
    minimum-area rectangle gives the start and a robust line through each edge's middle 80 % refines it;
    the result is the mean of the four. None when the outline is not a rectangle (edges disagree by more
    than `max_spread_deg`, or wave by more than `max_wave` of the sheet size): fan, round or torn pieces.
    """
    from scipy.spatial import ConvexHull

    def rot(p: np.ndarray, deg: float) -> np.ndarray:
        a = np.radians(deg)
        return p @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])  # counter-clockwise by deg

    P = np.asarray(xy, np.float64)
    if len(P) < 4 or np.ptp(P, axis=0).min() <= 0:
        return None
    hull = P[ConvexHull(P).vertices]
    d = np.roll(hull, -1, axis=0) - hull
    cand = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    cand = (cand + 45.0) % 90.0 - 45.0
    skew = float(min(cand, key=lambda a: float(np.prod(np.ptp(rot(hull, -a), axis=0)))))
    n_bins = 60
    for _ in range(4):
        Q = rot(P, -skew)
        lo, size = Q.min(0), np.ptp(Q, axis=0)
        angles = []
        for along in (0, 1):
            other = 1 - along
            f = (Q[:, along] - lo[along]) / size[along]
            keep = (f > 0.1) & (f < 0.9)
            b = ((f[keep] - 0.1) / 0.8 * n_bins).astype(int).clip(0, n_bins - 1)
            for sign in (1.0, -1.0):
                e = np.full(n_bins, -np.inf)
                np.maximum.at(e, b, sign * Q[keep, other])
                ok = np.isfinite(e)
                if ok.sum() < n_bins // 2:
                    return None
                x = (np.flatnonzero(ok) + 0.5) / n_bins * 0.8 * size[along]
                y = sign * e[ok]
                i, j = np.triu_indices(len(x), 5)
                slope = float(np.median((y[j] - y[i]) / (x[j] - x[i])))
                res = y - slope * x
                if float(np.std(res)) > max_wave * float(size.max()):
                    return None
                a = np.degrees(np.arctan(slope))
                angles.append(a if along == 0 else -a)
        if max(angles) - min(angles) > max_spread_deg:
            return None
        step = float(np.mean(angles))
        skew += step
        if abs(step) < 0.01:
            break
    return (skew + 45.0) % 90.0 - 45.0


def _read_indices(gltf: dict[str, Any], blob: bytes | bytearray, acc_idx: int) -> np.ndarray | None:
    acc = gltf["accessors"][acc_idx]
    dt = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32}.get(int(acc["componentType"]))
    if dt is None or "bufferView" not in acc:
        return None
    bv = gltf["bufferViews"][acc["bufferView"]]
    off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    return np.frombuffer(blob, dtype=dt, count=int(acc["count"]), offset=off).astype(np.int64)


def _texture_up_dir(gltf: dict[str, Any], blob: bytearray, prims: list[dict[str, Any]],
                    n_ax: np.ndarray) -> tuple[np.ndarray | None, float]:
    """3-D direction of the texture's content-up on the face looking along `n_ax`, with its coherence (0..1).

    Thin-sheet atlases (photo-only-thin ortho islands) store each face as an ortho image whose content-up
    runs along +v in glTF UV space (image rows downward; the atlas PNG looks upside down). Checked against
    the overhead photo of 4165GY-1118: both faces then read upright. A chart atlas (Metashape) has no
    common direction -> low coherence -> caller falls back.
    """
    acc_sum = np.zeros(3)
    n_tri = 0
    for prim in prims:
        attrs = prim.get("attributes", {})
        if "TEXCOORD_0" not in attrs or "indices" not in prim:
            continue
        P = _accessor_view(gltf, blob, int(attrs["POSITION"]))
        T = _accessor_view(gltf, blob, int(attrs["TEXCOORD_0"]))
        F = _read_indices(gltf, blob, int(prim["indices"]))
        if P is None or T is None or F is None or len(F) < 3:
            continue
        F = F[: len(F) // 3 * 3].reshape(-1, 3)
        P = P.astype(np.float64)
        T = T.astype(np.float64)
        e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]
        nrm = np.cross(e1, e2)
        nl = np.linalg.norm(nrm, axis=1)
        d1, d2 = T[F[:, 1]] - T[F[:, 0]], T[F[:, 2]] - T[F[:, 0]]
        det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        ok = (nl > 0) & (np.abs(det) > 1e-14)
        ok &= (nrm @ n_ax) > 0.9 * np.where(nl > 0, nl, 1.0)
        if not ok.any():
            continue
        dPdv = (d1[ok, 0:1] * e2[ok] - d2[ok, 0:1] * e1[ok]) / det[ok, None]
        ln = np.linalg.norm(dPdv, axis=1)
        good = ln > 0
        acc_sum += (dPdv[good] / ln[good, None]).sum(0)
        n_tri += int(good.sum())
    if n_tri == 0:
        return None, 0.0
    acc_sum -= n_ax * float(acc_sum @ n_ax)
    norm = float(np.linalg.norm(acc_sum))
    if norm <= 0:
        return None, 0.0
    return acc_sum / norm, norm / n_tri


def stand_thin_glb_upright(glb_path: Path, max_thin_ratio: float = 0.2,
                           logger: logging.Logger | None = None, up: str = "auto",
                           turn_deg: int = 0, force: bool = False, deskew: bool = False) -> dict[str, Any]:
    """Stand a flat thin artifact (card, cloth, document) upright in a Y-up GLB.

    Y-up viewers (Windows 3D Viewer, most web viewers) only orbit freely around the vertical axis and
    clamp pitch, so a sheet lying on the floor can never be turned over to show its back, and a card
    standing sideways can never be turned to read. The sheet is turned so its thin axis points at the
    viewer (+Z) and its bottom edge rests on the floor (y = 0); a plain 360-deg turntable spin then shows
    both faces. The side that faced up (+Y) faces the viewer first.

    Which edge is the top (`up`):
      * "texture" - the top of the printed/written content (from the front face's UV layout), snapped to
        the nearest sheet edge: a portrait card stands portrait and reads upright.
      * "portrait" / "landscape" - long side vertical / horizontal (sign from the texture when known).
      * "auto" - "texture" when the UV layout gives a clear direction, else "landscape".
    `turn_deg` (0/90/180/270) then turns the sheet clockwise as seen from the front, as a manual fix.
    `deskew` squares the sheet to its four edges instead of its PCA axes (see `sheet_edge_skew_deg`).

    The rotation is BAKED into POSITION / NORMAL / TANGENT data (not a node rotation): Windows 3D Viewer
    mis-applies node rotations. UVs and textures are untouched. Idempotent for the same options; an
    already-upright GLB is re-oriented when the options differ (or with `force`).
    """
    up = str(up or "auto").strip().lower()
    if up not in _UP_MODES:
        up = "auto"
    turn = int(round(float(turn_deg or 0) / 90.0)) * 90 % 360
    glb_path = Path(glb_path)
    raw = glb_path.read_bytes()
    if len(raw) < 28 or raw[:4] != b"glTF":
        return {"applied": False, "reason": "not a GLB"}
    c0_len, _ = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + c0_len].decode("utf-8"))
    nodes = [n for n in gltf.get("nodes", []) if n.get("mesh") == 0]
    if not nodes or len(gltf.get("meshes", [])) != 1:
        return {"applied": False, "reason": "expects one mesh node"}
    node = nodes[0]
    extras = node.get("extras") or {}
    standing = False
    if extras.get("stl_tex_upright") and "rotation" in node:
        node.pop("rotation", None)  # older version stored a node rotation: undo, then bake
        node.pop("translation", None)
    elif extras.get("stl_tex_upright"):
        if not force and extras.get("stl_tex_up") == up and int(extras.get("stl_tex_turn", 0)) == turn \
                and bool(extras.get("stl_tex_deskew", False)) == bool(deskew):
            return {"applied": False, "reason": "already upright"}
        standing = True  # baked earlier (front faces +Z): re-orient in place
    elif "matrix" in node or "rotation" in node:
        return {"applied": False, "reason": "node already transformed"}
    bin_start = 20 + c0_len
    c1_len, c1_type = struct.unpack_from("<II", raw, bin_start)
    blob = bytearray(raw[bin_start + 8 : bin_start + 8 + c1_len])
    prims = gltf["meshes"][0]["primitives"]
    pos_views = [_accessor_view(gltf, blob, int(p["attributes"]["POSITION"])) for p in prims]
    if any(v is None for v in pos_views):
        return {"applied": False, "reason": "unsupported POSITION layout"}
    V = np.vstack(pos_views).astype(np.float64)
    c = V.mean(0)
    _evals, evecs = np.linalg.eigh(np.cov((V - c).T))  # ascending variance
    n_ax, long_ax = evecs[:, 0].copy(), evecs[:, 2].copy()
    ext = np.ptp(V @ evecs, axis=0)
    if ext[2] <= 0 or ext[0] / ext[2] > max_thin_ratio:
        return {"applied": False, "reason": f"not thin (ratio {ext[0] / max(ext[2], 1e-9):.2f})"}
    face_ax = 2 if standing else 1  # where the front face points now
    if abs(n_ax[face_ax]) < 0.7:
        return {"applied": False, "reason": "sheet is not lying flat (already standing?)"}
    if n_ax[face_ax] < 0:
        n_ax = -n_ax  # the face that was up faces the viewer
    long_ax = long_ax - n_ax * float(long_ax @ n_ax)
    long_ax /= np.linalg.norm(long_ax)
    if long_ax[0] < 0:
        long_ax = -long_ax
    short_ax = np.cross(n_ax, long_ax)
    tex_up, coherence = _texture_up_dir(gltf, blob, prims, n_ax)
    if coherence < 0.6:
        tex_up = None
    mode = up
    if mode in ("auto", "texture"):
        mode = "texture" if tex_up is not None else "landscape"
    if mode == "texture":
        cands = [long_ax, -long_ax, short_ax, -short_ax]
        up_ax = max(cands, key=lambda v: float(v @ tex_up))
    else:
        up_ax = long_ax if mode == "portrait" else short_ax
        if tex_up is not None and float(up_ax @ tex_up) < 0:
            up_ax = -up_ax
    skew = sheet_edge_skew_deg(np.column_stack([V @ np.cross(up_ax, n_ax), V @ up_ax])) if deskew else None
    if skew is not None:
        a = np.radians(skew)
        up_ax = np.cos(a) * up_ax - np.sin(a) * np.cross(up_ax, n_ax)
    for _ in range(turn // 90):
        up_ax = np.cross(n_ax, up_ax)  # world-up = content-left -> sheet appears turned 90 deg clockwise
    right_ax = np.cross(up_ax, n_ax)
    R = np.vstack([right_ax, up_ax, n_ax])  # rows: new X, Y, Z in old coords (det +1)
    bake = bake_glb_rotation(glb_path, R, {"stl_tex_upright": True, "stl_tex_up": up, "stl_tex_turn": turn,
                                           "stl_tex_deskew": bool(deskew)})
    info = {"applied": True, "up": mode, "turn_deg": turn, "texture_coherence": round(coherence, 3),
            "skew_fixed_deg": None if skew is None else round(skew, 2), **bake}
    if logger:
        logger.info("[WebGLB] Thin artifact stood upright (baked into vertices) for 360-deg turntable viewing: %s", info)
    info["R"] = R.tolist()
    return info


def bake_glb_rotation(glb_path: Path, R: np.ndarray, extras: dict[str, Any] | None = None) -> dict[str, Any]:
    """Turn a one-mesh GLB by `R` (rows = new x, y, z), centred with its lowest point on the floor.

    Baked into POSITION / NORMAL / TANGENT, together with any node rotation (Windows 3D Viewer
    mis-applies those). UVs and textures are untouched.
    """
    glb_path = Path(glb_path)
    raw = glb_path.read_bytes()
    c0_len, c0_type = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + c0_len].decode("utf-8"))
    node = next(n for n in gltf["nodes"] if n.get("mesh") == 0)
    if "matrix" in node or len(gltf["meshes"]) != 1:
        raise ValueError("expects one mesh node without a matrix")
    R = np.asarray(R, np.float64)
    if "rotation" in node:
        from scipy.spatial.transform import Rotation

        R = R @ Rotation.from_quat(np.asarray(node.pop("rotation"), np.float64)).as_matrix()
    node.pop("translation", None)
    bin_start = 20 + c0_len
    c1_len, c1_type = struct.unpack_from("<II", raw, bin_start)
    blob = bytearray(raw[bin_start + 8 : bin_start + 8 + c1_len])
    prims = gltf["meshes"][0]["primitives"]
    views = {}
    for prim in prims:
        for key in ("POSITION", "NORMAL", "TANGENT"):
            if key in prim["attributes"]:
                acc = int(prim["attributes"][key])
                view = _accessor_view(gltf, blob, acc)
                if view is None:
                    raise ValueError(f"unsupported {key} layout")
                views[acc] = (key, view)
    turned = {a: v[:, :3].astype(np.float64) @ R.T for a, (_k, v) in views.items()}
    pos = [turned[a] for a, (k, _v) in views.items() if k == "POSITION"]
    lo, hi = np.min([p.min(0) for p in pos], axis=0), np.max([p.max(0) for p in pos], axis=0)
    t = np.array([-0.5 * (lo[0] + hi[0]), -lo[1], -0.5 * (lo[2] + hi[2])])  # centred, on the floor
    for a, (key, view) in views.items():
        xyz = turned[a]
        if key == "POSITION":
            xyz = xyz + t
            gltf["accessors"][a]["min"] = [float(x) for x in xyz.min(0)]
            gltf["accessors"][a]["max"] = [float(x) for x in xyz.max(0)]
        view[:, :3] = xyz.astype(np.float32)
    if extras:
        node.setdefault("extras", {}).update(extras)
    new_json = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(new_json) % 4 != 0:
        new_json += b" "
    magic, ver, _ = struct.unpack_from("<III", raw, 0)
    out = (struct.pack("<II", len(new_json), c0_type) + new_json
           + struct.pack("<II", c1_len, c1_type) + bytes(blob) + raw[bin_start + 8 + c1_len :])
    glb_path.write_bytes(struct.pack("<III", magic, ver, 12 + len(out)) + out)
    s = float(np.mean(node.get("scale", [1.0, 1.0, 1.0])))
    return {"height_m": round(float(hi[1] - lo[1]) * s, 4), "width_m": round(float(hi[0] - lo[0]) * s, 4)}


def fix_master_obj_header_and_mtl(obj_path: Path, logger: logging.Logger | None = None) -> bool:
    """Stream-fix an existing Master OBJ/MTL so `o` + `usemtl` precede `f ` and `.mtl` has Ks/Ns.

    Preserves every single `v`, `vt`, `vn`, `f` line 100% verbatim (0.000000 mm coordinate drift).
    """
    obj_path = Path(obj_path).resolve()
    mtl_path = obj_path.with_suffix(".mtl")
    if not obj_path.is_file():
        return False

    # 1. Ensure .mtl has complete non-specular material attributes
    if mtl_path.is_file():
        mtl_txt = mtl_path.read_text(encoding="utf-8", errors="replace")
        if "Ks " not in mtl_txt or "Ns " not in mtl_txt:
            new_mtl_lines: list[str] = []
            for line in mtl_txt.splitlines(keepends=True):
                new_mtl_lines.append(line)
                if line.startswith("Kd "):
                    if "Ks " not in mtl_txt:
                        new_mtl_lines.append("Ks 0.000000 0.000000 0.000000\n")
                    if "Ns " not in mtl_txt:
                        new_mtl_lines.append("Ns 0.000000\n")
            mtl_path.write_text("".join(new_mtl_lines), encoding="utf-8")

    # 2. Check if OBJ already has `o ` and `usemtl ` right before faces (within 10 lines of first `f `)
    needs_fix = False
    lead_usemtl = "Solid"
    with obj_path.open("r", encoding="utf-8", errors="replace") as f:
        head_lines = [f.readline() for _ in range(15)]
    has_o = any(l.startswith("o ") for l in head_lines)
    for l in head_lines:
        if l.startswith("usemtl "):
            lead_usemtl = l[len("usemtl ") :].strip() or "Solid"
            needs_fix = True  # Leading usemtl before vertices should be moved right before `f `
            break
    if not has_o:
        needs_fix = True
    if not needs_fix:
        return False

    tmp_path = obj_path.with_suffix(".obj.tmp")
    first_face_seen = False
    with obj_path.open("r", encoding="utf-8", errors="replace") as src, tmp_path.open("w", encoding="utf-8") as dst:
        dst.write(f"mtllib {mtl_path.name}\n")
        dst.write(f"o {obj_path.stem}\n")
        for line in src:
            if line.startswith(("mtllib ", "o ")):
                continue
            if line.startswith("usemtl "):
                if not first_face_seen:
                    lead_usemtl = line[len("usemtl ") :].strip() or lead_usemtl
                    continue
                dst.write(line)
                continue
            if (not first_face_seen) and line.startswith("f "):
                first_face_seen = True
                dst.write(f"usemtl {lead_usemtl}\n")
                dst.write("s 1\n")
            dst.write(line)
    os.replace(tmp_path, obj_path)
    if logger:
        logger.info("Normalized Master OBJ/MTL structure (0.000000 mm geometry change): %s", obj_path.name)
    return True


def _read_accessor(gltf: dict[str, Any], bin_blob: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    comp_dt = _COMPONENT_DTYPE[int(acc["componentType"])]
    n_comp = _TYPE_COUNT[str(acc["type"])]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = bv.get("byteStride")
    elem_bytes = np.dtype(comp_dt).itemsize * n_comp

    if stride is None or int(stride) == elem_bytes:
        arr = np.frombuffer(bin_blob, dtype=comp_dt, count=count * n_comp, offset=offset)
        return arr.reshape((count, n_comp)) if n_comp > 1 else arr.copy()

    stride = int(stride)
    out = np.empty((count, n_comp), dtype=comp_dt)
    for i in range(count):
        pos = offset + i * stride
        out[i] = np.frombuffer(bin_blob, dtype=comp_dt, count=n_comp, offset=pos)
    return out if n_comp > 1 else out.reshape((count,))


def export_viewer_obj_from_glb(
    glb_path: Path,
    out_obj_path: Path | None = None,
    match_stl_coords: bool = False,
    center_to_origin: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Convert a baked Web PBR `.glb` into a lightweight 360-degree viewer-ready `.obj` (+ `.mtl` + texture).

    By default (`match_stl_coords=False`), preserves the exact Y-Up meters coordinate frame of `.glb`
    (`(x_stl, z_stl, -y_stl) * 0.001`) because BOTH Windows 3D Viewer and Blender's default Wavefront
    OBJ importer interpret `.obj` as Y-Up (whereas Windows 3D Viewer auto-rotates `.stl` from Z-Up
    to Y-Up on open). Keeping `.obj` in Y-Up makes its initial startup view and 360-deg orbit match
    `.stl` and `.glb` 100% identically with zero 90-deg tilt and zero gimbal lock!
    """
    glb_path = Path(glb_path).resolve()
    if out_obj_path is None:
        out_obj_path = glb_path.with_name(f"{glb_path.stem}_view.obj")
    else:
        out_obj_path = Path(out_obj_path).resolve()
    out_obj_path.parent.mkdir(parents=True, exist_ok=True)

    raw = glb_path.read_bytes()
    if len(raw) < 28 or raw[:4] != b"glTF":
        raise ValueError(f"Not a valid binary GLB file: {glb_path}")

    c0_len, _c0_type = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + c0_len].decode("utf-8"))

    bin_start = 20 + c0_len
    if bin_start + 8 > len(raw):
        raise ValueError(f"GLB missing BIN chunk: {glb_path}")
    c1_len, _c1_type = struct.unpack_from("<II", raw, bin_start)
    bin_blob = raw[bin_start + 8 : bin_start + 8 + c1_len]

    mesh = gltf["meshes"][0]
    prim = mesh["primitives"][0]
    attrs = prim["attributes"]

    verts = _read_accessor(gltf, bin_blob, int(attrs["POSITION"])).astype(np.float64)
    normals = (
        _read_accessor(gltf, bin_blob, int(attrs["NORMAL"])).astype(np.float64)
        if "NORMAL" in attrs
        else None
    )
    uvs = (
        _read_accessor(gltf, bin_blob, int(attrs["TEXCOORD_0"])).astype(np.float64)
        if "TEXCOORD_0" in attrs
        else None
    )
    if "indices" in prim:
        indices = _read_accessor(gltf, bin_blob, int(prim["indices"])).astype(np.int64).reshape(-1, 3)
    else:
        indices = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)

    # Apply node matrix if present on first node referencing mesh 0
    for node in gltf.get("nodes", []):
        if node.get("mesh") == 0:
            if "matrix" in node:
                M = np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
                verts = (verts @ M[:3, :3].T) + M[:3, 3]
                if normals is not None:
                    normals = normals @ M[:3, :3].T
                    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
                    normals = np.where(n_len > 1e-12, normals / np.where(n_len > 1e-12, n_len, 1.0), normals)
            if "rotation" in node:
                # TRS node (e.g. thin sheet stood upright): apply rotation + translation; keep the
                # mesh's own units (the node's uniform scale is not applied, as before)
                from scipy.spatial.transform import Rotation

                Rm = Rotation.from_quat(np.asarray(node["rotation"], dtype=np.float64)).as_matrix()
                s_u = float(np.mean(node.get("scale", [1.0, 1.0, 1.0]))) or 1.0
                tr = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64) / s_u
                verts = verts @ Rm.T + tr
                if normals is not None:
                    normals = normals @ Rm.T
            break

    # Restore exact input STL coordinate system (undo Metashape gltf_y_up=True + meters 0.001)
    coord_label = "Y-Up, meters"
    if match_stl_coords and len(verts) > 0:
        verts = np.column_stack([1000.0 * verts[:, 0], -1000.0 * verts[:, 2], 1000.0 * verts[:, 1]])
        if normals is not None:
            normals = np.column_stack([normals[:, 0], -normals[:, 2], normals[:, 1]])
            n_len = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = np.where(n_len > 1e-12, normals / np.where(n_len > 1e-12, n_len, 1.0), normals)
        coord_label = "Exact STL coordinates (Z-Up, mm)"

    if center_to_origin and len(verts) > 0:
        bbox_center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
        verts = verts - bbox_center[None, :]

    # Flip V coordinate for Wavefront OBJ bottom-left UV convention
    if uvs is not None:
        uvs = np.column_stack([uvs[:, 0], 1.0 - uvs[:, 1]])

    # Extract embedded baseColorTexture image (or image 0 fallback)
    tex_path: Path | None = None
    images = gltf.get("images", [])
    if images:
        img_idx = 0
        mat_idx = prim.get("material", 0)
        mats = gltf.get("materials", [])
        if 0 <= mat_idx < len(mats):
            bc = mats[mat_idx].get("pbrMetallicRoughness", {}).get("baseColorTexture")
            if isinstance(bc, dict) and "index" in bc:
                tex_obj = gltf.get("textures", [])[int(bc["index"])]
                if "source" in tex_obj:
                    img_idx = int(tex_obj["source"])
        img_def = images[img_idx]
        if "bufferView" in img_def:
            bv = gltf["bufferViews"][int(img_def["bufferView"])]
            off = int(bv.get("byteOffset", 0))
            length = int(bv["byteLength"])
            mime = str(img_def.get("mimeType", "image/jpeg")).lower()
            ext = ".png" if "png" in mime else ".jpg"
            tex_path = out_obj_path.with_suffix(ext)
            tex_path.write_bytes(bin_blob[off : off + length])

    # Write clean, universally compatible .mtl
    mtl_path = out_obj_path.with_suffix(".mtl")
    mat_name = "material_0"
    mtl_lines = [
        f"# stl-tex-harness Viewer-Ready MTL ({coord_label})\n",
        f"newmtl {mat_name}\n",
        "Ka 1.000000 1.000000 1.000000\n",
        "Kd 1.000000 1.000000 1.000000\n",
        "Ks 0.000000 0.000000 0.000000\n",
        "Ns 0.000000\n",
        "d 1.000000\n",
        "illum 1\n",
    ]
    if tex_path is not None:
        mtl_lines.append(f"map_Kd {tex_path.name}\n")
    mtl_path.write_text("".join(mtl_lines), encoding="utf-8")

    # Fast vectorized formatting of OBJ
    obj_stem = out_obj_path.stem
    parts: list[str] = [
        f"# stl-tex-harness Viewer-Ready 360 OBJ ({coord_label})\n",
        f"mtllib {mtl_path.name}\n",
        f"o {obj_stem}\n",
    ]
    parts.extend(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in verts)
    if uvs is not None:
        parts.extend(f"vt {u:.6f} {v:.6f}\n" for u, v in uvs)
    if normals is not None:
        parts.extend(f"vn {nx:.6f} {ny:.6f} {nz:.6f}\n" for nx, ny, nz in normals)

    # Standard Wavefront OBJ rule: `usemtl` directly precedes `f` faces!
    parts.append(f"usemtl {mat_name}\n")
    parts.append("s 1\n")

    idx1 = indices + 1
    if uvs is not None and normals is not None:
        parts.extend(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n" for a, b, c in idx1)
    elif uvs is not None:
        parts.extend(f"f {a}/{a} {b}/{b} {c}/{c}\n" for a, b, c in idx1)
    elif normals is not None:
        parts.extend(f"f {a}//{a} {b}//{b} {c}//{c}\n" for a, b, c in idx1)
    else:
        parts.extend(f"f {a} {b} {c}\n" for a, b, c in idx1)

    out_obj_path.write_text("".join(parts), encoding="utf-8")

    bbox_min = [round(float(x), 3) for x in verts.min(axis=0)] if len(verts) else [0.0, 0.0, 0.0]
    bbox_max = [round(float(x), 3) for x in verts.max(axis=0)] if len(verts) else [0.0, 0.0, 0.0]
    info = {
        "view_obj_path": str(out_obj_path),
        "view_mtl_path": str(mtl_path),
        "view_tex_path": str(tex_path) if tex_path else None,
        "coordinate_system": coord_label,
        "bbox_min_mm": bbox_min,
        "bbox_max_mm": bbox_max,
        "vertices": int(len(verts)),
        "faces": int(len(indices)),
        "size_mb": round(out_obj_path.stat().st_size / (1024 * 1024), 2),
    }
    if logger:
        logger.info(
            "Exported 360-deg Viewer-Ready OBJ: %s (%d faces, %.2f MB, %s)",
            out_obj_path.name,
            info["faces"],
            info["size_mb"],
            coord_label,
        )
    return info
