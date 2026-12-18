"""Detail normal map for photo-only thin sheets (core/thin_detail_normal.py)."""
import io
import json
import struct

import numpy as np
import trimesh
from PIL import Image

from core.ortho_stitch_matcher import _write_analytical_2island_uv_obj
from core.thin_detail_normal import (
    _read_glb,
    _write_glb,
    apply_detail_normal_to_glb,
    build_thin_detail_normal_map,
)


def _grid(xs, ys):
    X, Y = np.meshgrid(xs, ys)
    nx, ny = len(xs), len(ys)
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    F = np.vstack([np.column_stack([a, b, d]), np.column_stack([a, d, c])])  # CCW seen from +Z
    return X.ravel(), Y.ravel(), F


def test_raised_bump_tilts_normals_outward(tmp_path):
    # Master: flat 100 x 60 mm sheet, 0.5 mm thick, analytical 2-island UV
    X, Y, F = _grid(np.linspace(-50, 50, 51), np.linspace(-30, 30, 31))
    V_front = np.column_stack([X, Y, np.full(len(X), 0.25)])
    V_back = np.column_stack([X, Y, np.full(len(X), -0.25)])
    master = tmp_path / "master_with_uv.obj"
    _write_analytical_2island_uv_obj(V_front, V_back, F, np.zeros((0, 2), np.int64), master)

    # Pose 1 (front) sees a 0.4 mm bump at the centre; pose 2 (back) is flat
    X2, Y2, F2 = _grid(np.linspace(-50, 50, 401), np.linspace(-30, 30, 241))
    bump = 0.4 * np.exp(-(X2 ** 2 + Y2 ** 2) / (2 * 1.0 ** 2))
    p1, p2 = tmp_path / "p1.obj", tmp_path / "p2.obj"
    trimesh.Trimesh(np.column_stack([X2, Y2, 0.25 + bump]), F2, process=False).export(p1)
    trimesh.Trimesh(np.column_stack([X2, Y2, np.full(len(X2), -0.25)]), F2, process=False).export(p2)

    out = tmp_path / "n.png"
    info = build_thin_detail_normal_map(master, [p1, p2], [np.eye(4), np.eye(4)], out,
                                        tex_size=1024, grid_res_mm=0.1)
    assert info["front"]["detail_std_mm"] > 0.001
    assert info["back"]["detail_std_mm"] < 0.001
    n = np.asarray(Image.open(out)).astype(int)

    # Layout: long axis X -> v, short axis Y -> u; front island centred at u = 0.25
    sc = min(0.48 / 60.0, 0.96 / 100.0)

    def px(x_mm, y_mm, u0=0.25):
        u, v = u0 + y_mm * sc, 0.5 + x_mm * sc
        return n[int((1.0 - v) * 1024), int(u * 1024)]

    # +x maps to +v (up in the image): the far side of a raised bump faces +v -> green > 0.5
    assert px(1.2, 0.0)[1] > 140 and px(-1.2, 0.0)[1] < 116
    # +y maps to +u: far side faces +u -> red > 0.5
    assert px(0.0, 1.2)[0] > 140 and px(0.0, -1.2)[0] < 116
    # Flat cloth and the flat back face stay neutral
    assert abs(px(30.0, 20.0)[0] - 128) < 4 and abs(px(30.0, 20.0)[1] - 128) < 4
    assert abs(px(0.0, 0.0, u0=0.75)[0] - 128) < 4


def _tiny_glb(with_normal: bool) -> bytes:
    def jpg(color):
        b = io.BytesIO()
        Image.new("RGB", (16, 16), color).save(b, format="JPEG")
        return b.getvalue()

    views = [b"\x00" * 12, jpg((200, 100, 50))]
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 0}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 12}, {"buffer": 0, "byteOffset": 0, "byteLength": 0}],
        "images": [{"bufferView": 1, "mimeType": "image/jpeg"}],
        "textures": [{"source": 0}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
    }
    if with_normal:
        views.append(jpg((128, 128, 255)))
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": 0, "byteLength": 0})
        gltf["images"].append({"bufferView": 2, "mimeType": "image/jpeg"})
        gltf["textures"].append({"source": 1})
        gltf["materials"][0]["normalTexture"] = {"index": 1}
    return _write_glb(gltf, views)


def test_glb_normal_merge_keeps_other_buffers(tmp_path):
    det = tmp_path / "d.png"
    Image.new("RGB", (32, 32), (200, 128, 230)).save(det)  # tilted toward +u
    for with_normal in (True, False):
        glb = tmp_path / f"t{with_normal}.glb"
        glb.write_bytes(_tiny_glb(with_normal))
        assert apply_detail_normal_to_glb(glb, det, out_size=32)["applied"]
        raw = glb.read_bytes()
        assert struct.unpack_from("<I", raw, 8)[0] == len(raw)
        gltf, blob = _read_glb(raw)
        bv = gltf["bufferViews"]
        assert blob[bv[0]["byteOffset"]: bv[0]["byteOffset"] + 12] == b"\x00" * 12
        nt = gltf["textures"][gltf["materials"][0]["normalTexture"]["index"]]
        v = bv[gltf["images"][nt["source"]]["bufferView"]]
        im = Image.open(io.BytesIO(blob[v["byteOffset"]: v["byteOffset"] + v["byteLength"]]))
        assert im.size == (32, 32)
        assert np.asarray(im)[16, 16, 0] > 150  # detail tilt survived the blend
        assert json.dumps(gltf)  # still valid JSON
