import json
import struct

import numpy as np

from core.obj_view_export import (
    export_viewer_obj_from_glb,
    sheet_edge_skew_deg,
    stand_thin_glb_upright,
    thin_upright_opts,
    thin_upright_wanted,
)


def _write_glb(path, verts, faces, scale=0.001):
    pos = np.asarray(verts, np.float32).tobytes()
    idx = np.asarray(faces, np.uint16).ravel().tobytes()
    while len(idx) % 4:
        idx += b"\x00"
    blob = pos + idx
    gltf = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "scale": [scale] * 3}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
            {"buffer": 0, "byteOffset": len(pos), "byteLength": len(idx)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(verts), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": int(np.size(faces)), "type": "SCALAR"},
        ],
        "buffers": [{"byteLength": len(blob)}],
    }
    j = json.dumps(gltf).encode()
    while len(j) % 4:
        j += b" "
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(j) + 8 + len(blob))
        + struct.pack("<I4s", len(j), b"JSON") + j
        + struct.pack("<I4s", len(blob), b"BIN\x00") + blob
    )


def _card_mm():
    # 120 x 60 mm card lying flat in a Y-up GLB (thin along Y, front facing +Y), 0.3 mm thick
    xs, zs = np.meshgrid(np.linspace(-60, 60, 7), np.linspace(-30, 30, 4))
    top = np.column_stack([xs.ravel(), np.full(xs.size, 0.15), zs.ravel()])
    bot = top.copy()
    bot[:, 1] = -0.15
    V = np.vstack([top, bot])
    F = [[0, 1, 7], [0, 7, 28], [28, 29, 35]]
    return V, F


def test_stand_thin_glb_upright_and_view_obj(tmp_path):
    V, F = _card_mm()
    p = tmp_path / "card.glb"
    _write_glb(p, V, F)
    info = stand_thin_glb_upright(p)
    assert info["applied"] and abs(info["height_m"] - 0.060) < 1e-3 and abs(info["width_m"] - 0.120) < 1e-3
    assert stand_thin_glb_upright(p)["applied"] is False  # idempotent
    raw = p.read_bytes()
    gl = json.loads(raw[20 : 20 + struct.unpack_from("<I", raw, 12)[0]])
    # baked into the vertices: Windows 3D Viewer mis-applies node rotations
    assert "rotation" not in gl["nodes"][0] and "translation" not in gl["nodes"][0]
    assert abs(gl["accessors"][0]["min"][1]) < 1e-4 and abs(gl["accessors"][0]["max"][1] - 60.0) < 0.01
    view = export_viewer_obj_from_glb(p)
    lo, hi = np.array(view["bbox_min_mm"]), np.array(view["bbox_max_mm"])
    assert abs(lo[1]) < 1e-3 and abs(hi[1] - 60.0) < 0.01  # standing on the floor, 60 mm tall
    assert abs(hi[0] - lo[0] - 120.0) < 0.01 and hi[2] - lo[2] < 0.5  # thin axis now faces the viewer (Z)
    # the side that faced up now faces +Z: top-surface vertex (y=+0.15) maps to z=+0.15
    lines = [ln.split() for ln in open(view["view_obj_path"]) if ln.startswith("v ")]
    vz = np.array([[float(a) for a in ln[1:4]] for ln in lines])
    assert vz[0, 2] > 0 and vz[len(vz) // 2, 2] < 0  # first half = top surface, second = bottom


def test_not_applied_to_bulky_objects(tmp_path):
    rng = np.random.default_rng(0)
    V = rng.uniform(-50, 50, (30, 3))
    p = tmp_path / "box.glb"
    _write_glb(p, V, [[0, 1, 2]])
    assert stand_thin_glb_upright(p)["applied"] is False


def test_upright_wanted():
    assert thin_upright_wanted({}, "photo-only-thin") and thin_upright_wanted({}, "thin-2sided")
    assert not thin_upright_wanted({}, "photo-only-rigid")
    assert not thin_upright_wanted({"metashape": {"web_glb_upright": False}}, "photo-only-thin")
    assert thin_upright_wanted({"metashape": {"web_glb_upright": True}}, "rigid")


def _write_glb_uv(path, verts, faces, uvs, scale=0.001):
    pos = np.asarray(verts, np.float32).tobytes()
    uv = np.asarray(uvs, np.float32).tobytes()
    idx = np.asarray(faces, np.uint32).ravel().tobytes()
    blob = pos + uv + idx
    gltf = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "scale": [scale] * 3}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2}]}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
            {"buffer": 0, "byteOffset": len(pos), "byteLength": len(uv)},
            {"buffer": 0, "byteOffset": len(pos) + len(uv), "byteLength": len(idx)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(verts), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": len(verts), "type": "VEC2"},
            {"bufferView": 2, "componentType": 5125, "count": int(np.size(faces)), "type": "SCALAR"},
        ],
        "buffers": [{"byteLength": len(blob)}],
    }
    j = json.dumps(gltf).encode()
    while len(j) % 4:
        j += b" "
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(j) + 8 + len(blob))
        + struct.pack("<I4s", len(j), b"JSON") + j
        + struct.pack("<I4s", len(blob), b"BIN\x00") + blob
    )


def _portrait_card(path):
    # 120 x 60 mm card lying flat; its printed content reads with the top at x = -60 (photo-only-thin
    # atlas convention: content-up = +v in glTF UV) -> must stand PORTRAIT, x=-60 edge on top.
    V = [[-60, 0.15, -30], [-60, 0.15, 30], [60, 0.15, -30], [60, 0.15, 30],
         [-60, -0.15, -30], [-60, -0.15, 30], [60, -0.15, -30], [60, -0.15, 30]]
    UV = [[(z + 30) / 60, (60 - x) / 120] for x, _y, z in V]
    _write_glb_uv(path, V, [[0, 1, 2], [1, 3, 2]], UV)


def _positions(path):
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    gl = json.loads(raw[20 : 20 + n])
    return gl, np.frombuffer(raw[20 + n + 8 :], np.float32, 8 * 3).reshape(8, 3)


def test_upright_follows_texture_content(tmp_path):
    p = tmp_path / "card.glb"
    _portrait_card(p)
    info = stand_thin_glb_upright(p)
    assert info["applied"] and info["up"] == "texture" and info["texture_coherence"] > 0.99
    assert abs(info["height_m"] - 0.120) < 1e-3 and abs(info["width_m"] - 0.060) < 1e-3
    gl, P = _positions(p)
    assert P[0, 1] > 119.9 and P[2, 1] < 0.1  # x=-60 edge (content top) is now the top edge
    assert P[0, 2] > 0  # the face that was up faces the viewer
    assert stand_thin_glb_upright(p)["applied"] is False  # idempotent for the same options
    # re-orient an already-upright GLB: 180-deg turn puts the content top on the floor
    info = stand_thin_glb_upright(p, turn_deg=180)
    _gl, P = _positions(p)
    assert info["applied"] and P[0, 1] < 0.1 and P[2, 1] > 119.9 and P[0, 2] > 0
    info = stand_thin_glb_upright(p, up="landscape")
    assert info["applied"] and abs(info["height_m"] - 0.060) < 1e-3


def test_upright_opts():
    assert thin_upright_opts({}) == {"up": "auto", "turn_deg": 0, "deskew": True}
    assert thin_upright_opts({"metashape": {"web_glb_up": "Portrait", "web_glb_turn_deg": -90}}) == {"up": "portrait", "turn_deg": 270, "deskew": True}
    assert thin_upright_opts({"metashape": {"web_glb_up": "bogus"}})["up"] == "auto"
    assert thin_upright_opts({"metashape": {"web_glb_deskew": False, "web_glb_turn_deg": "auto"}}) == {"up": "auto", "turn_deg": 0, "deskew": False}


def _sheet_xy(deg, w=400.0, h=360.0, wave=4.0):
    # Wavy-edged cloth, denser on one corner (this is what drags PCA off the edges), turned CCW by `deg`
    u, v = np.meshgrid(np.linspace(0, 1, 161) ** 1.4, np.linspace(0, 1, 141) ** 1.3)
    x = (u.ravel() - 0.5) * (w + wave * np.sin(9 * v.ravel()))
    y = (v.ravel() - 0.5) * (h + wave * np.sin(11 * u.ravel()))
    a = np.radians(deg)
    return np.column_stack([x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)])


def test_edge_skew_measures_rectangles_only():
    for deg in (-30.0, -4.0, 0.0, 0.7, 5.0, 40.0):
        assert abs(sheet_edge_skew_deg(_sheet_xy(deg)) - deg) < 0.4
    a = np.linspace(0, 2 * np.pi, 400)
    r = np.sqrt(np.linspace(0, 1, 30))[:, None]
    disc = np.column_stack([(r * np.cos(a)).ravel(), (r * np.sin(a)).ravel()])
    assert sheet_edge_skew_deg(disc) is None


def test_deskew_squares_sheet_and_keeps_turn(tmp_path):
    xy = _sheet_xy(6.0, wave=0.0)
    V = np.column_stack([xy[:, 0], np.where(np.arange(len(xy)) % 2, 0.2, -0.2), -xy[:, 1]])
    p = tmp_path / "cloth.glb"
    _write_glb(p, V, [[0, 1, 2]])
    info = stand_thin_glb_upright(p, deskew=True)
    assert abs(info["width_m"] - 0.400) < 1e-3 and abs(info["height_m"] - 0.360) < 1e-3
    assert stand_thin_glb_upright(p, deskew=True)["applied"] is False  # idempotent
    info = stand_thin_glb_upright(p, deskew=True, turn_deg=90)
    assert abs(info["width_m"] - 0.360) < 1e-3 and abs(info["height_m"] - 0.400) < 1e-3


def test_material_from_config_is_written_and_geometry_kept(tmp_path):
    from core.obj_view_export import apply_glb_material

    p = tmp_path / "x.glb"
    _write_glb(p, [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    raw = p.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    g = json.loads(raw[20 : 20 + n])
    g["materials"] = [{"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0}},
                      {"pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 0}}}]
    js = json.dumps(g).encode()
    js += b" " * (-len(js) % 4)
    rest = raw[20 + n :]
    p.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(js) + len(rest)) + struct.pack("<I4s", len(js), b"JSON") + js + rest)
    before = p.read_bytes()
    assert apply_glb_material(p, {"metashape": {"web_glb_metallic": 0.0, "web_glb_roughness": None}}) == {}
    assert p.read_bytes() == before
    apply_glb_material(p, {"metashape": {"web_glb_metallic": 0.75, "web_glb_roughness": 0.42}})
    out = p.read_bytes()
    n = struct.unpack_from("<I", out, 12)[0]
    m = json.loads(out[20 : 20 + n])["materials"]
    assert m[0]["pbrMetallicRoughness"] == {"metallicFactor": 0.75, "roughnessFactor": 0.42}
    assert m[1]["pbrMetallicRoughness"] == {"metallicRoughnessTexture": {"index": 0}}
    assert out[20 + n :] == rest and struct.unpack_from("<I", out, 8)[0] == len(out)
