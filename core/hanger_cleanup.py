"""Remove the hanging-string stub (fishing line / thread knot) on top of a suspended artifact.

Soft bags are often photographed hanging from a thin line tied around the strap apex. The
reconstruction keeps a few-mm thin stub (knot + line start) above the apex and the fabric there
is pinched. This flattens the stub onto the apex and relaxes the fabric around it, keeping the
vertex/face/UV layout untouched (only vertex positions change), so a shared-UV master stays valid.
Master frame: +Z up, millimetres.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse


def _adjacency(n: int, faces: np.ndarray) -> sparse.csr_matrix:
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    A = sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A.data[:] = 1.0
    return A


def flatten_top_hanger(
    verts: np.ndarray,
    faces: np.ndarray,
    thin_mm: float = 9.0,
    search_mm: float = 40.0,
    smooth_radius_mm: float = 30.0,
    smooth_iters: int = 30,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return new vertex positions with the thin top stub collapsed and the apex relaxed.

    The stub is found by slicing down from the highest point (1 mm steps, within `search_mm`
    horizontally): slices narrower than `thin_mm` belong to the string; the first wider slice
    is the fabric apex (`z_cut`). Stub vertices are pressed onto `z_cut`, then a Taubin smooth
    (no shrinkage) with a cosine falloff over `smooth_radius_mm` relaxes the pinched fabric.
    """
    v = np.asarray(verts, dtype=np.float64).copy()
    f = np.asarray(faces, dtype=np.int64)
    top = v[int(np.argmax(v[:, 2]))].copy()
    h = np.linalg.norm(v[:, :2] - top[:2], axis=1)
    near = h < search_mm
    z_top = float(top[2])
    z_cut = None
    for dz in np.arange(0.0, 30.0, 1.0):
        s = v[near & (v[:, 2] <= z_top - dz) & (v[:, 2] > z_top - dz - 1.0)]
        if len(s) < 3:
            continue
        if float(np.max(np.ptp(s[:, :2], axis=0))) >= thin_mm:
            z_cut = z_top - dz
            break
    info: dict[str, Any] = {"top_point": top.round(3).tolist(), "z_top": round(z_top, 3)}
    if z_cut is None or z_top - z_cut < 1.0:
        info["applied"] = False
        info["reason"] = "no thin stub above the apex"
        return v, info

    stub = near & (v[:, 2] > z_cut)
    apex = np.array([top[0], top[1], z_cut])
    # Press the stub onto the apex level, pulled toward the apex axis so it cannot leave a fin
    v[stub, 2] = z_cut
    v[stub, :2] = apex[:2] + 0.3 * (v[stub, :2] - apex[:2])

    d = np.linalg.norm(v - apex, axis=1)
    w = np.where(d < smooth_radius_mm, 0.5 + 0.5 * np.cos(np.pi * d / smooth_radius_mm), 0.0)
    w[stub] = 1.0
    region = w > 0
    A = _adjacency(len(v), f)
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    for _ in range(int(smooth_iters)):
        for lam in (0.5, -0.53):
            lap = (A @ v) / deg[:, None] - v
            v[region] += (lam * w[region])[:, None] * lap[region]

    info.update({
        "applied": True,
        "z_cut": round(float(z_cut), 3),
        "stub_height_mm": round(z_top - float(z_cut), 2),
        "stub_vertices": int(stub.sum()),
        "smoothed_vertices": int(region.sum()),
        "smooth_radius_mm": smooth_radius_mm,
    })
    return v, info


def remove_top_hanger_obj_stl(
    obj_path: Path | None,
    stl_path: Path | None,
    logger: logging.Logger | None = None,
    **kw: Any,
) -> dict[str, Any]:
    """Apply `flatten_top_hanger` in place to a shared-UV OBJ and/or the master STL.

    With both files, the STL receives the OBJ's displacement field (inverse-distance from the
    4 nearest original OBJ vertices) so both deliverables stay identical within verification
    tolerance instead of being edited independently.
    """
    out: dict[str, Any] = {}
    obj_disp: tuple[np.ndarray, np.ndarray] | None = None
    if obj_path is not None and Path(obj_path).is_file():
        from core.nonrigid_warp import (
            _parse_obj_triangle_indices,
            read_obj_vertices_and_lines,
            write_obj_with_new_vertices,
        )

        verts, v_idx, lines = read_obj_vertices_and_lines(Path(obj_path))
        tris = _parse_obj_triangle_indices(lines, len(verts))
        nv, info = flatten_top_hanger(verts, tris, **kw)
        if info.get("applied"):
            write_obj_with_new_vertices(Path(obj_path), new_verts=nv, v_line_idx=v_idx, template_lines=lines)
            obj_disp = (np.asarray(verts, dtype=np.float64), nv - verts)
        out["obj"] = info
    if stl_path is not None and Path(stl_path).is_file():
        import trimesh
        from scipy.spatial import cKDTree

        mesh = trimesh.load(str(stl_path), force="mesh", process=True)
        sv = np.asarray(mesh.vertices, dtype=np.float64)
        if obj_disp is not None:
            src, disp = obj_disp
            moved = np.linalg.norm(disp, axis=1) > 1e-9
            tree = cKDTree(src)
            reach = float(out["obj"]["smooth_radius_mm"]) * 1.2
            apex = np.asarray(out["obj"]["top_point"], dtype=np.float64)
            cand = np.where(np.linalg.norm(sv - apex, axis=1) < reach + 15.0)[0]
            d, nn = tree.query(sv[cand], k=4)
            w = 1.0 / np.maximum(d, 1e-6)
            w /= w.sum(axis=1, keepdims=True)
            nv = sv.copy()
            nv[cand] += np.einsum("nk,nkj->nj", w, disp[nn])
            info = dict(out["obj"])
            info["source"] = "obj displacement transfer"
            info["moved_vertices"] = int(moved.sum())
        else:
            nv, info = flatten_top_hanger(sv, np.asarray(mesh.faces), **kw)
        if info.get("applied"):
            mesh.vertices = nv
            mesh.export(str(stl_path))
        out["stl"] = info
    if logger:
        for k, info in out.items():
            if info.get("applied"):
                logger.info(
                    "[hanger] %s: removed %.1f mm string stub above apex (z %.1f mm), relaxed %d vertices within %.0f mm",
                    k, info["stub_height_mm"], info["z_cut"], info["smoothed_vertices"], info["smooth_radius_mm"],
                )
            else:
                logger.info("[hanger] %s: %s", k, info.get("reason"))
    return out
