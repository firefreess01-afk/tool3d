"""Render textured OBJs from real Metashape cameras, side by side with the photo.

    python tools/render_textured_view.py --cameras work/pose_joint/cameras.json --T work/pose_joint/T_ms_to_stl.npy \
        --obj A.obj [--obj-scale 1] --obj B.obj --obj-scale 1000 --labels DSC1 DSC2 --out cmp.jpg [--scale 0.35]

Each --obj may be followed by --obj-scale (multiplies its vertices into the STL mm frame the
cameras are expressed in via T). Unlit: shows the texture exactly as stored (colour, sharpness,
placement). Prints per view the mean |photo - render| inside the object (lower = closer).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.multipose_consistency import load_views  # noqa: E402
from core.raycast_camera import MeshRaycaster  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def load_textured_obj(path: Path, scale: float = 1.0):
    vs, vts, faces, ftex, fmat = [], [], [], [], []
    mats: dict[str, int] = {}
    mtl_file, cur = None, 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                vs.append(line.split()[1:4])
            elif line.startswith("vt "):
                vts.append(line.split()[1:3])
            elif line.startswith("f "):
                parts = line.split()[1:]
                vi = [int(p.split("/")[0]) for p in parts]
                ti = [int(p.split("/")[1]) if "/" in p and p.split("/")[1] else 0 for p in parts]
                for k in range(1, len(parts) - 1):
                    faces.append((vi[0], vi[k], vi[k + 1]))
                    ftex.append((ti[0], ti[k], ti[k + 1]))
                    fmat.append(cur)
            elif line.startswith("usemtl "):
                name = line.split(maxsplit=1)[1].strip()
                cur = mats.setdefault(name, len(mats))
            elif line.startswith("mtllib "):
                mtl_file = line.split(maxsplit=1)[1].strip()
    V = np.asarray(vs, dtype=np.float64) * scale
    VT = np.asarray(vts, dtype=np.float64) if vts else np.zeros((1, 2))
    F = np.asarray(faces, dtype=np.int64)
    F = np.where(F < 0, F + len(V), F - 1)
    FT = np.asarray(ftex, dtype=np.int64) - 1
    FM = np.asarray(fmat, dtype=np.int64)
    tex_by_mat: dict[int, np.ndarray] = {}
    if mtl_file:
        name = None
        for line in (path.parent / mtl_file).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("newmtl "):
                name = line.split(maxsplit=1)[1].strip()
            elif line.strip().startswith("map_Kd") and name in mats:
                tp = path.parent / line.split(maxsplit=1)[1].strip()
                with Image.open(tp) as im:
                    tex_by_mat[mats[name]] = np.asarray(im.convert("RGB"))
    return V, F, VT, FT, FM, tex_by_mat


def render(mesh, view, T, scale):
    V, F, VT, FT, FM, tex = mesh
    rc = MeshRaycaster()
    rc.add_mesh(V, F)
    R_c, c = view.in_stl(T)
    hit = rc.render_camera(R_c, c, view.sensor, scale=scale)
    h, w = hit["h"], hit["w"]
    ok = hit["geometry_ids"] >= 0
    out = np.zeros((h, w, 3), dtype=np.uint8)
    pid = hit["primitive_ids"][ok]
    b = hit["primitive_uvs"][ok]
    ft = FT[pid]
    uv = (1 - b[:, 0] - b[:, 1])[:, None] * VT[ft[:, 0]] + b[:, 0:1] * VT[ft[:, 1]] + b[:, 1:2] * VT[ft[:, 2]]
    col = np.zeros((len(pid), 3), dtype=np.uint8)
    for m, img in tex.items():
        sel = FM[pid] == m
        th, tw = img.shape[:2]
        x = np.clip((uv[sel, 0] % 1.0) * tw, 0, tw - 1).astype(np.int64)
        y = np.clip((1.0 - uv[sel, 1] % 1.0) * th, 0, th - 1).astype(np.int64)
        col[sel] = img[y, x]
    out[ok] = col
    return out, ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", required=True, type=Path, action="append",
                    help="once for all OBJs, or once per --obj (each OBJ in its own run's frame)")
    ap.add_argument("--T", required=True, type=Path, action="append")
    ap.add_argument("--obj", action="append", type=Path, required=True)
    ap.add_argument("--obj-scale", action="append", type=float, default=[])
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--scale", type=float, default=0.35)
    ap.add_argument("--crop", type=int, default=520, help="tile height in px")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    n = len(a.obj)
    cams = a.cameras if len(a.cameras) == n else [a.cameras[0]] * n
    Ts = [np.load(str(t)) for t in (a.T if len(a.T) == n else [a.T[0]] * n)]
    scales = a.obj_scale + [1.0] * (n - len(a.obj_scale))
    meshes = [load_textured_obj(p, s) for p, s in zip(a.obj, scales)]
    names = a.names or [p.parent.name for p in a.obj]
    views = [{v.label: v for v in load_views(c)} for c in cams]
    rows = []
    for lbl in a.labels:
        vs = [vd.get(lbl) for vd in views]
        if any(v is None for v in vs):
            print(f"{lbl}: not an aligned camera in every run")
            continue
        v = vs[0]
        renders = [render(m, vi, Ti, a.scale) for m, vi, Ti in zip(meshes, vs, Ts)]
        h, w = renders[0][0].shape[:2]
        with Image.open(v.photo_path) as im:
            photo = np.asarray(im.convert("RGB").resize((w, h), Image.Resampling.BOX))
        anyhit = np.any([r[1] for r in renders], axis=0)
        ys, xs = np.nonzero(anyhit)
        if len(xs) == 0:
            continue
        pad = 12
        y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad)
        tiles = [("photo " + lbl, photo)]
        for (img, ok), n in zip(renders, names):
            both = ok & anyhit
            err = float(np.abs(img[both].astype(np.float32) - photo[both].astype(np.float32)).mean()) if both.any() else float("nan")
            print(f"{lbl} {n}: mean|photo-render| = {err:.1f}  coverage={ok.sum()}/{anyhit.sum()}")
            tiles.append((f"{n}  err {err:.1f}", img))
        row = []
        for title, img in tiles:
            t = Image.fromarray(img[y0:y1, x0:x1])
            t = t.resize((max(1, int(t.width * a.crop / t.height)), a.crop), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (t.width, a.crop + 22), "white")
            canvas.paste(t, (0, 22))
            ImageDraw.Draw(canvas).text((4, 4), title, fill="black")
            row.append(canvas)
        W = sum(t.width for t in row)
        r = Image.new("RGB", (W, a.crop + 22), "white")
        x = 0
        for t in row:
            r.paste(t, (x, 0))
            x += t.width
        rows.append(r)
    if rows:
        W = max(r.width for r in rows)
        sheet = Image.new("RGB", (W, sum(r.height for r in rows)), "white")
        y = 0
        for r in rows:
            sheet.paste(r, (0, y))
            y += r.height
        a.out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(a.out, quality=90)
        print("saved", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
