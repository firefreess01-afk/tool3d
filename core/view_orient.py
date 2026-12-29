"""Canonical first view of every finished artifact: straight, right way up, front face to the viewer.

One call, `finalize_view_outputs(glb, config, artifact_type)`, replaces the separate "double-sided +
stand thin sheets + write view OBJ" steps in every pipeline and in the re-exports:

  1. Shape: flat sheets stand up squared to their edges (`stand_thin_glb_upright`).
  2. Judgement: the vision model configured in the Auto-QA tab picks, from small renders, which side
     is the front and which way is up. Every question is asked at least twice with the pictures in
     another order; an answer counts only when two rounds agree. No model / no agreement -> the pose
     from step 1 is kept and the result says so (`needs_review`).
  3. Shape again: a solid object is levelled on the flat base it stands on; a rod whose up direction
     nobody could tell is laid along the screen, full length in view.

Only the GLB and the view OBJ turn. The master OBJ always keeps the scan's coordinates.
The result is stored in `work/view_orientation.json`, so a re-export (Blender polish, texture fix) of
the same shape gets the same axes without asking again; `qa_goc_nhin.png` (front + back) shows the choice in the panel.

CLI (fix one artifact by hand; remembered for later re-exports):
    python -m core.view_orient <output_dir> --turn 90        # clockwise, as seen now
    python -m core.view_orient <output_dir> --flip           # show the other side first
    python -m core.view_orient <output_dir> --evaluate       # judge again
"""

from __future__ import annotations

import io
import json
import logging
import random
import struct
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

from core.artifact_folder import deliver_dir, version_dir
from core.obj_view_export import (
    _read_accessor,
    bake_glb_rotation,
    export_viewer_obj_from_glb,
    patch_glb_double_sided,
    sheet_edge_skew_deg,
    stand_thin_glb_upright,
    thin_upright_opts,
    thin_upright_wanted,
)

HARNESS_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
STATE_NAME = "view_orientation.json"
SHEET_NAME = "qa_goc_nhin.png"  # qa_*.png: shown with the QA pictures in the panel
_LETTERS = "ABCDEF"
N_SAMPLES = 3_000_000  # surface points per picture set
_FLAT_RATIO = 0.35  # thinner than this: squared by its outline, not by a base plane
_AXES = {  # display frame of each side: (right, up); the side looks along right x up
    "+z": ((1, 0, 0), (0, 1, 0)), "-z": ((-1, 0, 0), (0, 1, 0)),
    "+x": ((0, 0, -1), (0, 1, 0)), "-x": ((0, 0, 1), (0, 1, 0)),
    "+y": ((1, 0, 0), (0, 0, -1)), "-y": ((1, 0, 0), (0, 0, 1)),
}

# (question, tiles) -> {"choice": "A".."F" | "none", "reason": str}
Asker = Callable[[str, list[Image.Image]], dict[str, Any]]


# ---------------------------------------------------------------------------------- GLB -> renders
def load_glb_surface(glb_path: Path) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None]:
    """(vertices with the node rotation applied, uv, faces, texture) of a one-mesh GLB."""
    raw = Path(glb_path).read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20 : 20 + n].decode("utf-8"))
    blob = raw[28 + n :]
    vs, ts, fs, base = [], [], [], 0
    prims = gltf["meshes"][0]["primitives"]
    for pr in prims:
        v = _read_accessor(gltf, blob, int(pr["attributes"]["POSITION"])).astype(np.float64)
        vs.append(v)
        if "TEXCOORD_0" in pr["attributes"]:
            ts.append(_read_accessor(gltf, blob, int(pr["attributes"]["TEXCOORD_0"])).astype(np.float64))
        fs.append(_read_accessor(gltf, blob, int(pr["indices"])).astype(np.int64).reshape(-1, 3) + base)
        base += len(v)
    V = np.vstack(vs)
    node = next((q for q in gltf.get("nodes", []) if q.get("mesh") == 0), {})
    if "rotation" in node:
        from scipy.spatial.transform import Rotation

        V = V @ Rotation.from_quat(node["rotation"]).as_matrix().T
    tex = None
    try:
        mat = gltf["materials"][int(prims[0].get("material", 0))]
        ti = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        bv = gltf["bufferViews"][gltf["images"][gltf["textures"][ti]["source"]]["bufferView"]]
        off = int(bv.get("byteOffset", 0))
        im = Image.open(io.BytesIO(blob[off : off + int(bv["byteLength"])]))
        im.draft("RGB", (4096, 4096))
        tex = np.asarray(im.convert("RGB"))
    except (KeyError, IndexError, OSError):
        pass
    T = np.vstack(ts) if len(ts) == len(prims) else None
    return V, T, np.vstack(fs), tex


def sample_surface(V, T, F, tex, n: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area-uniform points on the surface: positions, colours, unit normals."""
    n = int(n or N_SAMPLES)
    rng = np.random.default_rng(0)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    N = np.cross(b - a, c - a)
    area = np.linalg.norm(N, axis=1)
    cum = np.cumsum(area)
    if not len(cum) or cum[-1] <= 0:
        raise ValueError("empty surface")
    i = np.searchsorted(cum, rng.random(n) * cum[-1]).clip(0, len(F) - 1)
    u, v = rng.random((2, n))
    over = u + v > 1
    u[over], v[over] = 1 - u[over], 1 - v[over]
    w = np.stack([1 - u - v, u, v], 1)
    P = np.einsum("ij,ijk->ik", w, V[F[i]])
    if T is not None and tex is not None:
        uv = np.einsum("ij,ijk->ik", w, T[F[i]]) % 1.0
        h, wd = tex.shape[:2]
        col = tex[(uv[:, 1] * h).astype(int).clip(0, h - 1), (uv[:, 0] * wd).astype(int).clip(0, wd - 1)]
    else:
        col = np.full((n, 3), 190, np.uint8)
    return P, col, N[i] / np.maximum(area[i, None], 1e-12)


def render_side(surface, right, up, size: int = 440, oversample: int = 2) -> Image.Image:
    """Orthographic picture of the surface with `right` / `up` on the page."""
    P, col, N = surface
    right, up = np.asarray(right, float), np.asarray(up, float)
    look = np.cross(right, up)
    x, y, z = P @ right, P @ up, P @ look
    big = size * oversample
    k = big * 0.92 / max(np.ptp(x), np.ptp(y), 1e-12)
    px = ((x - 0.5 * (x.min() + x.max())) * k + big / 2).astype(int).clip(0, big - 1)
    py = (big / 2 - (y - 0.5 * (y.min() + y.max())) * k).astype(int).clip(0, big - 1)
    q = py * big + px
    order = np.lexsort((z, q))
    top = order[np.r_[q[order][1:] != q[order][:-1], True]]
    img = np.full((big * big, 3), 96, np.uint8)
    img[q[top]] = (col[top] * (0.55 + 0.45 * np.abs(N[top] @ look))[:, None]).astype(np.uint8)
    return Image.fromarray(img.reshape(big, big, 3)).resize((size, size), Image.Resampling.BOX)


def _contact_sheet(tiles: list[Image.Image], labels: list[str], cols: int = 3) -> Image.Image:
    s, bar = tiles[0].width, 34
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * (s + 6), rows * (s + bar + 6)), (20, 20, 20))
    d = ImageDraw.Draw(out)
    for i, (t, lb) in enumerate(zip(tiles, labels)):
        x, y = i % cols * (s + 6), i // cols * (s + bar + 6)
        out.paste(t, (x, y + bar))
        d.text((x + 8, y + 5), lb, fill=(255, 230, 0), font_size=22)
    return out


# ------------------------------------------------------------------------------------- judgement
_SYSTEM = (
    "You set the default display pose of museum artifacts shown in a 3D viewer. "
    "You compare labelled pictures of ONE object and choose the picture a curator would show first. "
    "Reply with JSON only."
)
_Q_UP = (
    "The pictures show the same side of one object, turned by quarter turns. In which picture is it the RIGHT WAY UP? "
    "Look at: readable, not mirrored or sideways text; people, animals and houses standing upright, with the sky above; "
    "plants growing upward from the ground; garment collar on top; vessels standing on their base with the opening on top. "
    "a lotus or flower border runs along the bottom. "
    "If nothing on the object tells up from down (plain cloth, stick, symmetric pattern), answer \"none\"."
)
_Q_FRONT = (
    "The pictures show different sides of one object. Which picture shows its FRONT, the main side to show first? "
    "Prefer the side with readable (not mirrored) text, the main picture or emblem, a garment's front opening, "
    "a vessel seen from the side rather than from above or below. "
    "On embroidery the back shows mirrored text, thread ends and knots. "
    "The picture may be sideways or upside down; ignore that. If no side is clearly the front, answer \"none\"."
)
_SCHEMA = {
    "type": "OBJECT",
    "properties": {"reason": {"type": "STRING"}, "choice": {"type": "STRING", "enum": [*_LETTERS, "none"]}},
    "required": ["reason", "choice"],
}


def default_asker(models: list[str] | None = None, timeout_sec: int = 60) -> Asker | None:
    """The vision provider set up in the Auto-QA tab, or None when it is not set up.

    With Gemini the small `models` are used, in order: the free tier counts requests per day AND per
    model (20 for gemini-3.5-flash), so these questions must not eat the Auto-QA allowance.
    """
    from core import auto_qa_agent as qa

    cfg = qa.load_qa_config(HARNESS_ROOT)
    if cfg.provider == "gemini" and not cfg.effective_gemini_key():
        return None
    cfg.timeout_sec = min(int(cfg.timeout_sec), timeout_sec)
    queue = list(models or DEFAULT_MODELS) if cfg.provider == "gemini" else [cfg.ollama_model]

    def ask(question: str, tiles: list[Image.Image]) -> dict[str, Any]:
        labels = list(_LETTERS[: len(tiles)])
        buf = io.BytesIO()
        _contact_sheet(tiles, labels, cols=3 if len(tiles) > 4 else 2).save(buf, format="JPEG", quality=90)
        prompt = (f"{question}\nPictures: {', '.join(labels)} (label above each picture). In the reason, first describe the figures and text. "
                  'Answer as JSON: {"reason": "<two short sentences, in Vietnamese>", "choice": "<letter or none>"}')
        while True:
            if cfg.provider == "gemini":
                cfg.gemini_model = queue[0]
            try:
                text, _model, _usage = qa.ask_vision_text(cfg, _SYSTEM, prompt, [qa.encode_jpeg_bytes(buf.getvalue())], _SCHEMA)
                return qa._extract_json_object(text)
            except RuntimeError as exc:
                if "HTTP 429" not in str(exc) or len(queue) < 2:
                    raise
                queue.pop(0)  # allowance used up: next model, for the rest of this artifact too

    return ask


def vote(ask: Asker, question: str, options: dict[Any, Image.Image], seed: int = 0, rounds: int = 3) -> dict[str, Any]:
    """Ask up to `rounds` times with the pictures shuffled; `value` is the option two rounds agree on, else None."""
    rng = random.Random(seed)
    votes: list[Any] = []
    reasons: dict[Any, str] = {}
    keys = list(options)
    for _ in range(rounds):
        rng.shuffle(keys)
        ans = ask(question, [options[k] for k in keys])
        ch = str(ans.get("choice", "none")).strip().upper()
        i = _LETTERS.find(ch) if len(ch) == 1 else -1
        val = keys[i] if 0 <= i < len(keys) else None
        votes.append(val)
        reasons.setdefault(val, str(ans.get("reason", ""))[:300])
        top, cnt = Counter(votes).most_common(1)[0]
        if cnt >= 2:
            return {"value": top, "agreed": True, "votes": votes, "reason": reasons[top]}
    return {"value": None, "agreed": False, "votes": votes, "reason": ""}


def _quarter_up(right: np.ndarray, up: np.ndarray, turn: int) -> tuple[np.ndarray, np.ndarray]:
    """Page axes after turning the picture `turn` deg clockwise."""
    for _ in range(turn // 90 % 4):
        right, up = up, -right
    return right, up


def propose_view(surface, ask: Asker, flat: bool, turns: tuple[int, ...] = (0, 90, 180, 270)) -> dict[str, Any]:
    """Rotation (rows = new x, y, z in the current frame) that shows the front, right way up.

    `flat`: a sheet already standing with a face towards +z: which way is up, then which of the two faces.
    Otherwise the six sides compete for the front first, then the up direction is chosen on the winner.
    Four turns side by side is the question small models answer reliably (asking "which edge is the top?"
    was right 5 times out of 14, choosing among the turns 14 out of 14; 2026-12-26).
    """
    sides = {k: (np.array(r, float), np.array(u, float)) for k, (r, u) in _AXES.items()}
    notes: dict[str, Any] = {}
    front = "+z"
    if not flat:
        # end-on views of a long object fill their picture like any other: drop the small sides
        ext = np.ptp(surface[0], axis=0)
        area = {k: float((np.abs(r) @ ext) * (np.abs(u) @ ext)) for k, (r, u) in sides.items()}
        big = {k: ax for k, ax in sides.items() if area[k] >= 0.35 * max(area.values())}
        notes["front"] = vote(ask, _Q_FRONT, {k: render_side(surface, *ax) for k, ax in big.items()})
        front = notes["front"]["value"] or front
    pics = {t: _quarter_up(*sides[front], t) for t in turns}
    res = notes["up"] = vote(ask, _Q_UP, {t: render_side(surface, *ax, size=520) for t, ax in pics.items()}, seed=1)
    turn = int(res["value"] or 0)
    right, up = pics[turn]
    if flat and res["value"] is not None:
        # large and sharp: small embroidered text tells the front from its mirrored back
        two = {"+z": render_side(surface, right, up, 900, 1), "-z": render_side(surface, -right, up, 900, 1)}
        notes["front"] = vote(ask, _Q_FRONT, two, seed=2)
        # Faces of a two-sided embroidery can look alike, then the answers are a coin toss: turn the
        # sheet over on 2 of 2, or on 4 of 5 when the first rounds were split.
        cast = notes["front"]["votes"]
        if notes["front"]["value"] == "-z" and len(cast) == 3:
            for sd in (3, 4):
                cast.append(vote(ask, _Q_FRONT, two, seed=sd, rounds=1)["votes"][0])
        if cast.count("-z") >= (2 if len(cast) == 2 else 4):
            front, right = "-z", -right
    return {"R": np.vstack([right, up, np.cross(right, up)]), "turn_deg": turn, "front": front, "votes": notes,
            "up_known": res["value"] is not None, "needs_review": not all(v["agreed"] for v in notes.values()),
            "reason": res["reason"]}


# ---------------------------------------------------------------------------------------- levelling
def _tilt_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    if s < 1e-9:
        return np.eye(3)
    return Rotation.from_rotvec(axis / s * np.arctan2(s, float(a @ b))).as_matrix()


def level_on_base(P: np.ndarray, N: np.ndarray, max_tilt_deg: float = 35.0,
                  min_contact: float = 0.3, min_points: float = 0.002) -> tuple[np.ndarray, float]:
    """Rotation that puts the flat base of a y-up solid level, and the tilt removed (deg).

    A base is a convex-hull plane facing down within `max_tilt_deg` that the surface really touches: the
    points lying on it must span at least `min_contact` of the object's footprint. Legs, folds, hands and
    round bottoms have no such plane: identity, the pose stays as scanned.
    """
    from scipy.spatial import ConvexHull, QhullError

    size = float(np.ptp(P, axis=0).max())
    pts = P[:: max(1, len(P) // 200_000)]
    try:
        hull = ConvexHull(pts)
    except QhullError:
        return np.eye(3), 0.0
    down = np.array([0.0, -1.0, 0.0])
    tri = pts[hull.simplices]
    facet = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    facing = hull.equations[:, :3] @ down > np.cos(np.radians(max_tilt_deg))
    # a flat base is spanned by large hull facets; round bottoms only have many small ones
    eq = hull.equations[facing][np.argsort(-facet[facing])][:60]
    rim = pts[hull.vertices]
    best, best_area = None, 0.0
    # merge nearly equal facets: test distinct directions only
    seen: list[np.ndarray] = []
    for e in eq:
        n = e[:3] / np.linalg.norm(e[:3])
        if any(float(n @ s) > 0.99995 for s in seen):
            continue
        seen.append(n)
        d = pts @ n + e[3]
        on = pts[d > -0.004 * size]
        if len(on) < 20:
            continue
        b1 = np.cross(n, [1.0, 0.0, 0.0])
        b1 /= np.linalg.norm(b1)
        b2 = np.cross(n, b1)
        try:
            area = float(ConvexHull(np.column_stack([on @ b1, on @ b2])).volume)
            foot = float(ConvexHull(np.column_stack([rim @ b1, rim @ b2])).volume)
        except QhullError:
            continue
        frac_pts = len(on) / len(pts)
        if area >= min_contact * foot and frac_pts >= min_points and area > best_area:
            # least-squares plane of the contact points: steadier than one hull facet
            c = on.mean(0)
            m = np.linalg.svd(on[:: max(1, len(on) // 20000)] - c, full_matrices=False)[2][2]
            best, best_area = (m if float(m @ n) > 0 else -m), area
    if best is None:
        return np.eye(3), 0.0
    tilt = float(np.degrees(np.arccos(np.clip(best @ down, -1, 1))))
    return _tilt_between(best, down), tilt


def lay_long_axis(P: np.ndarray, min_ratio: float = 4.0, upright_deg: float = 20.0) -> tuple[np.ndarray, float]:
    """Rotation that lays a rod (needle, stick, blade) along the screen's x axis, and the angle turned (deg).

    A scan leaves a rod at any slant, often pointing at the viewer so that half its length is lost.
    Identity when the object is not a rod or already stands upright."""
    c = P - P.mean(0)
    w, ax = np.linalg.eigh(np.cov(c[:: max(1, len(c) // 200_000)].T))
    a = ax[:, 2] if ax[0, 2] >= 0 else -ax[:, 2]
    ext = np.ptp(c @ ax, axis=0)
    if ext[2] < min_ratio * max(ext[1], ext[0]) or abs(a[1]) > np.cos(np.radians(upright_deg)):
        return np.eye(3), 0.0
    x = np.array([1.0, 0.0, 0.0])
    return _tilt_between(a, x), float(np.degrees(np.arccos(np.clip(a @ x, -1, 1))))


# ------------------------------------------------------------------------------------- entry points
def _signature(V: np.ndarray) -> list[float]:
    """Pose-dependent size of the raw export: tells whether a stored rotation still applies."""
    c = V - V.mean(0)
    ext = np.ptp(V, axis=0)
    return [float(x) for x in np.r_[ext, (c**3).mean(0) / max(float(ext.max()), 1e-12) ** 2]]


def _same_shape(a: list[float] | None, b: list[float]) -> bool:
    if not a or len(a) != len(b):
        return False
    return bool(np.max(np.abs(np.array(a) - np.array(b))) < 0.01 * max(b[:3]))


def _auto_wanted(config: dict[str, Any] | None) -> bool:
    ms = (config or {}).get("metashape", {}) or {}
    return bool(ms.get("view_auto_orient", False)) and str(ms.get("web_glb_turn_deg", "auto")).strip().lower() in ("auto", "none", "")


def _save_preview(glb: Path, info: dict[str, Any]) -> Path | None:
    surf = sample_surface(*load_glb_surface(glb))
    tiles = [render_side(surf, *_AXES["+z"]), render_side(surf, *_AXES["-z"])]
    out = version_dir(glb.parent) / SHEET_NAME
    note = "CAN XEM LAI" if info.get("needs_review") else "de xuat"
    _contact_sheet(tiles, [f"Mat truoc ({note})", "Mat sau"], cols=2).save(out)
    return out


def _orient(glb: Path, config: dict[str, Any], artifact_type: str | None, ask: Asker | None,
            logger: logging.Logger | None) -> dict[str, Any]:
    raw_sig = _signature(load_glb_surface(glb)[0])
    state_path = version_dir(glb.parent) / "work" / STATE_NAME
    options = {"up": thin_upright_opts(config), "auto": _auto_wanted(config), "type": artifact_type}
    if state_path.is_file():
        old = json.loads(state_path.read_text(encoding="utf-8"))
        if old.get("options") == options and _same_shape(old.get("raw_signature"), raw_sig):
            bake_glb_rotation(glb, np.array(old["R"]), {"stl_tex_upright": True})
            return {**old, "reused": True}

    thin = thin_upright_wanted(config, artifact_type)
    opts = thin_upright_opts(config)
    R = np.eye(3)
    info: dict[str, Any] = {"options": options, "raw_signature": raw_sig, "source": "shape", "needs_review": False}
    if thin:
        st = stand_thin_glb_upright(glb, logger=logger, **opts)
        info["stand"] = {k: v for k, v in st.items() if k != "R"}
        if st.get("applied"):
            R = np.array(st["R"])
        elif "already upright" not in str(st.get("reason")):
            thin = False  # not a sheet after all: judge it as a solid
    if options["auto"]:
        V, T, F, tex = load_glb_surface(glb)
        surf = sample_surface(V, T, F, tex)
        if ask is None:
            info.update(needs_review=True, reason="Chưa cài AI ở tab Auto-QA: chỉ căn thẳng theo hình khối.")
        else:
            try:
                turns = (0, 180) if thin and opts["up"] in ("portrait", "landscape") else (0, 90, 180, 270)
                pr = propose_view(surf, ask, flat=thin, turns=turns)
                Q = pr.pop("R")
                info.update(source="ai", **pr)
                P, N = surf[0] @ Q.T, surf[2] @ Q.T
                if not thin and pr["up_known"]:
                    ext = np.ptp(P, axis=0)
                    if ext[2] < _FLAT_RATIO * max(ext[0], ext[1]):
                        sk = sheet_edge_skew_deg(P[::20, :2])
                        if sk is not None and abs(sk) < 20:
                            a = np.radians(-sk)
                            Q = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ Q
                            info["levelled_deg"] = round(abs(sk), 2)
                    else:
                        L, tilt = level_on_base(P, N)
                        if tilt > 0.2:
                            Q = L @ Q
                            info["levelled_deg"] = round(tilt, 2)
                if not np.allclose(Q, np.eye(3), atol=1e-6):
                    bake_glb_rotation(glb, Q, {"stl_tex_upright": True})
                    R = Q @ R
            except Exception as exc:  # the view pose must never fail a finished run
                info.update(source="shape", needs_review=True, reason=f"AI không trả lời được: {str(exc)[:200]}")
    if options["auto"] and not thin and not info.get("up_known"):  # nobody knows its pose: at least show its full length
        L, turned = lay_long_axis(load_glb_surface(glb)[0])
        if turned > 1.0:
            bake_glb_rotation(glb, L, {"stl_tex_upright": True})
            R = L @ R
            info["laid_deg"] = round(turned, 1)
    info["R"] = np.asarray(R).tolist()
    if state_path.parent.is_dir():
        state_path.write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return info


def finalize_view_outputs(glb_path: Path, config: dict[str, Any] | None, artifact_type: str | None,
                          logger: logging.Logger | None = None, ask: Asker | None = None) -> dict[str, Any]:
    """Double-sided GLB in its canonical first view + matching view OBJ. Returns the view OBJ info,
    with the pose decision under "orientation". Call it on a freshly exported GLB."""
    glb = Path(glb_path).resolve()
    config = config or {}
    patch_glb_double_sided(glb)
    info: dict[str, Any] | None = None
    if thin_upright_wanted(config, artifact_type) or _auto_wanted(config):
        try:
            if ask is None and _auto_wanted(config):
                ask = default_asker((config.get("metashape") or {}).get("view_orient_models"))
            info = _orient(glb, config, artifact_type, ask, logger)
            if _auto_wanted(config):
                _save_preview(glb, info)
        except Exception as exc:
            if logger:
                logger.warning("[GocNhin] Không đặt được góc nhìn chuẩn: %s", exc)
    view = export_viewer_obj_from_glb(glb, logger=logger)
    if info is not None:
        view["orientation"] = {k: info[k] for k in ("source", "turn_deg", "front", "levelled_deg", "laid_deg", "needs_review", "reason",
                                                    "stand", "reused") if k in info}
        if logger:
            logger.info("[GocNhin] %s | %s", "CẦN XEM LẠI" if info.get("needs_review") else "Đã đặt góc nhìn chuẩn",
                        json.dumps(view["orientation"], ensure_ascii=False))
    return view


def turn_output(out_dir: Path, turn_deg: int = 0, flip: bool = False) -> dict[str, Any]:
    """Turn a finished output by hand, as seen now, and remember it for later re-exports."""
    out_dir = Path(out_dir).resolve()
    glb = next(iter(sorted(deliver_dir(out_dir).glob("*_textured.glb"))), None)
    if glb is None:
        raise FileNotFoundError(f"Không thấy *_textured.glb trong {out_dir}")
    right, up = _quarter_up(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), int(round(turn_deg / 90)) * 90 % 360)
    if flip:
        right = -right
    Q = np.vstack([right, up, np.cross(right, up)])
    bake_glb_rotation(glb, Q, {"stl_tex_upright": True})
    st = out_dir / "work" / STATE_NAME
    info: dict[str, Any] = {"needs_review": False}
    if st.is_file():
        info = json.loads(st.read_text(encoding="utf-8"))
        info.update(R=(Q @ np.array(info["R"])).tolist(), source="manual", needs_review=False, reason="Xoay tay")
        st.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    _save_preview(glb, info)
    return export_viewer_obj_from_glb(glb)


def _cli(argv: list[str] | None = None) -> int:
    import argparse

    from core.state import load_config

    ap = argparse.ArgumentParser(prog="python -m core.view_orient", description="Đặt lại góc nhìn ban đầu của 1 hiện vật")
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--turn", type=int, default=0, choices=[0, 90, 180, 270], help="xoay theo chiều kim đồng hồ")
    ap.add_argument("--flip", action="store_true", help="đổi mặt trước / mặt sau")
    ap.add_argument("--evaluate", action="store_true", help="để tool đánh giá lại từ đầu")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if a.evaluate:
        glb = next(iter(sorted(deliver_dir(a.output_dir).glob("*_textured.glb"))))
        (a.output_dir / "work" / STATE_NAME).unlink(missing_ok=True)
        rep = a.output_dir / "report.json"
        kind = json.loads(rep.read_text(encoding="utf-8")).get("artifact_type") if rep.is_file() else None
        cfg = load_config(HARNESS_ROOT / "config.yaml")
        finalize_view_outputs(glb, cfg, kind, logging.getLogger("view"))
    else:
        turn_output(a.output_dir, a.turn, a.flip)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
