"""Mesh helpers, the normalised bag frame and OBJ reading shared by the cloth-bag steps.

Normalised frame: Z up, table at z=0, X along the wide side. Lengths are scaled so that half the bag's
girth is HALF_GIRTH, whatever the real size or Metashape's arbitrary scale: every tolerance in this
package is written in these units (bag 34 cm wide when flat: 1 unit = 73 mm).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components

HALF_GIRTH = 4.65
R_STAD = 0.5


class ClothBagError(RuntimeError):
    """User-facing reason why this bag cannot be merged."""


@dataclass
class Bag:
    """Measured shape of one bag, in normalised units."""
    ax: float = 1.25             # half length of the axis segment of the perimeter coordinate
    height: float = 4.0          # top of the mouth
    mouth_low: float = 3.4       # lowest point of the mouth edge
    yc: list[float] = field(default_factory=lambda: [0.0, 0.0])  # y of the body's mid-plane, linear in z
    mm: float = 0.0              # mm per unit (known after the body is built)

    @property
    def per(self) -> float:
        return 2 * np.pi * R_STAD + 4 * self.ax

    def mid(self, z):
        return np.polyval(self.yc, z)

    def coords(self, P):
        """(s, r, outward dir): position along the perimeter and distance from the vertical axis sheet."""
        a, R = self.ax, R_STAD
        x, y = P[:, 0], P[:, 1] - self.mid(P[:, 2])
        dx = x - np.clip(x, -a, a)
        r = np.hypot(dx, y)
        th = np.arctan2(y, dx)
        s = np.where(x > a, R * (th + np.pi / 2),
                     np.where(x < -a, np.pi * R + 2 * a + R * ((th - np.pi / 2) % (2 * np.pi)),
                              np.where(y > 0, np.pi * R + (a - x), 2 * np.pi * R + 2 * a + (x + a))))
        return s, r, np.c_[dx, y] / np.maximum(r, 1e-9)[:, None]

    def save(self, work: Path) -> None:
        (work / "bag.json").write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, work: Path) -> "Bag":
        return cls(**json.loads((work / "bag.json").read_text(encoding="utf-8")))


def apply(T, P):
    return np.asarray(P) @ T[:3, :3].T + T[:3, 3]


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def fit_similarity(a, b):
    """k, R, t with b = k R a + t (least squares)."""
    ma, mb = a.mean(0), b.mean(0)
    U, s, Vt = np.linalg.svd((b - mb).T @ (a - ma))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    k = (s * np.diag(D)).sum() / ((a - ma) ** 2).sum()
    return k, R, mb - k * R @ ma


# ------------------------------------------------------------------ meshes
def edges(F):
    return np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).astype(np.int64)


def edge_key(e):
    return e[:, 0] << 32 | e[:, 1]


def adjacency(F, n):
    """Row-normalised vertex adjacency (A @ V = mean of the neighbours)."""
    e = edges(F)
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float64)
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1
    return diags(1 / deg) @ A


def compact(V, F, *attrs):
    u, i = np.unique(F, return_inverse=True)
    return (V[u], i.reshape(-1, 3)) + tuple(x[u] for x in attrs)


def largest(V, F):
    e = edges(F)
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2), directed=False)
    q = lab[F[:, 0]]
    return compact(V, F[q == np.bincount(q).argmax()])


def drop_nonmanifold(F):
    """Remove faces on edges used twice in the same direction."""
    while True:
        _, i, c = np.unique(edge_key(edges(F)), return_inverse=True, return_counts=True)
        bad = (c[i.ravel()] > 1).reshape(3, -1).any(0)
        if not bad.any():
            return F
        F = F[~bad]


def clean(V, F):
    V, F = largest(V, F)
    return largest(V, drop_nonmanifold(F))


def _split_loop(p):
    out, st, pos = [], [], {}
    for v in p:
        if v in pos:
            i = pos[v]
            sub = st[i:]
            out.append(sub)
            for x in sub:
                pos.pop(x)
            st = st[:i]
        pos[v] = len(st)
        st.append(v)
    out.append(st)
    return [q for q in out if len(q) >= 3]


def loops(F):
    """Boundary loops (vertex lists), shortest first."""
    e = edges(F)
    b = e[~np.isin(edge_key(e), edge_key(e[:, ::-1]))]
    nx: dict[int, list[int]] = {}
    for a, c in b.tolist():
        nx.setdefault(a, []).append(c)

    def step(v):
        w = nx[v].pop()
        if not nx[v]:
            del nx[v]
        return w

    L = []
    while nx:
        s = next(iter(nx))
        p = [s]
        c = step(s)
        while c != s and c in nx:
            p.append(c)
            c = step(c)
        L += _split_loop(p)
    return sorted(L, key=len)


def mouth_and_foot(V, F):
    """The two long open borders of the body: (mouth loop, foot loop)."""
    L = loops(F)[-2:]
    if len(L) < 2:
        raise ClothBagError("Thân túi không có đủ 2 mép hở (miệng và chân). Tool ghép này chỉ dùng cho túi mở miệng.")
    L.sort(key=lambda q: V[q][:, 2].mean())
    return np.array(L[1]), np.array(L[0])


def fill(V, F, max_extent, step):
    """Fan-fill every boundary loop smaller than max_extent with rings of about `step`."""
    NV, NF, nv, count = [V], [F], len(V), 0
    for q in loops(F):
        P = V[q]
        if np.ptp(P, 0).max() > max_extent:
            continue
        count += 1
        m, g, n = np.array(q), P.mean(0), len(q)
        rings = int(np.clip(np.linalg.norm(P - g, axis=1).mean() / step, 1, 60))
        prev = m
        for k in range(1, rings):
            NV.append(g + (P - g) * (1 - k / rings))
            ids = nv + np.arange(n)
            nv += n
            a, b, x, y = prev, np.roll(prev, -1), ids, np.roll(ids, -1)
            NF.append(np.vstack([np.c_[b, a, x], np.c_[b, x, y]]))
            prev = ids
        NV.append(g[None])
        NF.append(np.c_[np.roll(prev, -1), prev, np.full(n, nv)])
        nv += 1
    return np.vstack(NV), np.vstack(NF), count


def slice_mesh(V, F, f):
    """Keep the part with f > 0, cutting triangles along f = 0."""
    f = np.where(np.abs(f) < 1e-7, 1e-7, f)
    pos = f[F] > 0
    k = pos.sum(1)
    out = [F[k == 3]]
    base = len(V)
    e = np.sort(F[:, [0, 1, 1, 2, 2, 0]][(k > 0) & (k < 3)].reshape(-1, 2), 1)
    ue = np.unique(e[(f[e[:, 0]] > 0) != (f[e[:, 1]] > 0)], axis=0)
    t = f[ue[:, 0]] / (f[ue[:, 0]] - f[ue[:, 1]])
    NV = V[ue[:, 0]] * (1 - t[:, None]) + V[ue[:, 1]] * t[:, None]
    key = ue[:, 0].astype(np.int64) * (base + 1) + ue[:, 1]

    def idx(a, b):
        return base + np.searchsorted(key, np.minimum(a, b).astype(np.int64) * (base + 1) + np.maximum(a, b))

    for r in range(3):
        a, b, c = F[:, r], F[:, (r + 1) % 3], F[:, (r + 2) % 3]
        m = (k == 1) & pos[:, r]
        out.append(np.c_[a[m], idx(a[m], b[m]), idx(a[m], c[m])])
        m = (k == 2) & ~pos[:, r]
        ab, ca = idx(a[m], b[m]), idx(a[m], c[m])
        out += [np.c_[ab, b[m], c[m]], np.c_[ab, c[m], ca]]
    return compact(np.vstack([V, NV]), np.vstack(out))


def o3d_mesh(V, F):
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F.astype(np.int32)))


def read_mesh(path):
    """Largest component of a mesh file, with split vertices merged."""
    m = o3d.io.read_triangle_mesh(str(path))
    m.remove_duplicated_vertices()
    m.remove_degenerate_triangles()
    return largest(np.asarray(m.vertices), np.asarray(m.triangles).astype(np.int64))


def write_mesh(path, V, F):
    m = o3d_mesh(V, F)
    m.compute_vertex_normals()
    if not o3d.io.write_triangle_mesh(str(path), m):
        raise OSError(f"Không ghi được {path}")


def ray_scene(V, F):
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    return sc


def pixel_rays(cam, px):
    """Pixel coordinates -> ray directions in the camera frame (Metashape Brown model)."""
    x = (px[:, 0] - cam["w"] / 2 - cam["cx"]) / cam["f"]
    y = (px[:, 1] - cam["h"] / 2 - cam["cy"]) / cam["f"]
    k1, k2, k3, p1, p2 = cam["k"]
    u, v = x.copy(), y.copy()
    for _ in range(8):
        r = u * u + v * v
        g = 1 + r * (k1 + r * (k2 + r * k3))
        u, v = (x - (p1 * (r + 2 * u * u) + 2 * p2 * u * v)) / g, (y - (p2 * (r + 2 * v * v) + 2 * p1 * u * v)) / g
    return np.c_[u, v, np.ones(len(u))]


# ------------------------------------------------------------------ OBJ
def read_obj(path):
    """V, VT, F, FT and the material name of every face (triangles with v/vt indices)."""
    v, vt, fs, ms, cur = [], [], [], [], None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            h = line[:2]
            if h == "v ":
                v.append(line[2:])
            elif h == "vt":
                vt.append(line[3:])
            elif h == "f ":
                fs.append(line[2:])
                ms.append(cur)
            elif h == "us":
                cur = line.split()[1]

    def arr(x):
        return np.array(" ".join(x).split(), float).reshape(len(x), -1)

    f = np.array(" ".join(fs).replace("/", " ").split(), np.int64).reshape(len(fs), 3, -1) - 1
    return arr(v)[:, :3], arr(vt)[:, :2], f[:, :, 0], f[:, :, 1], np.array(ms)


def mtl_maps(path):
    """{material: diffuse texture path}"""
    out, cur = {}, None
    for line in open(path, encoding="utf-8"):
        if line.startswith("newmtl"):
            cur = line.split()[1]
        elif line.startswith("map_Kd"):
            out[cur] = os.path.join(os.path.dirname(str(path)), line.split(None, 1)[1].strip())
    return out
