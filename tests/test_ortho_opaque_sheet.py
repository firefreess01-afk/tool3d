import numpy as np

from core.ortho_stitch_matcher import match_two_sided_ortho_images


def _card(sz, rng, color, ink, corner=12):
    img = np.zeros((sz, sz, 3), np.uint8)
    m = np.zeros((sz, sz), bool)
    y0, y1, x0, x1 = 120, 264, 60, 324
    m[y0:y1, x0:x1] = True
    m[y0:y0 + corner, x1 - corner:x1] = False  # one clipped corner: breaks 180-deg symmetry a little
    img[m] = color
    # random "print" strokes, different on each side
    for _ in range(60):
        y = rng.integers(y0 + 10, y1 - 10)
        x = rng.integers(x0 + 10, x1 - 40)
        img[y:y + 3, x:x + rng.integers(10, 40)] = ink
    img[~m] = 0
    return img, m


def test_opaque_two_sided_card_keeps_true_scale():
    sz = 384
    rng = np.random.default_rng(3)
    front, mf = _card(sz, rng, (170, 30, 30), (230, 200, 60))
    back, mb = _card(sz, rng, (220, 205, 170), (40, 40, 150))
    # back is photographed flipped: mirror it horizontally so the matcher's own flip restores it
    back, mb = back[:, ::-1].copy(), mb[:, ::-1].copy()
    meta = {"px_per_unit": 2.0, "cx": 0.0, "cy": 0.0, "img_size": float(sz)}
    r = match_two_sided_ortho_images(front, mf, dict(meta), back, mb, dict(meta))
    assert abs(r["scale"] - 1.0) < 0.03
    assert r["silhouette_iou"] > 0.95


def test_silhouette_mode_uses_asymmetric_outline_for_orientation():
    sz = 384
    rng = np.random.default_rng(5)
    front, mf = _card(sz, rng, (170, 30, 30), (230, 200, 60), corner=40)
    back, mb = _card(sz, rng, (220, 205, 170), (40, 40, 150), corner=40)
    # physical flip of the card: back photographed mirrored AND turned 180 deg on the table
    back, mb = back[::-1].copy(), mb[::-1].copy()
    meta = {"px_per_unit": 2.0, "cx": 0.0, "cy": 0.0, "img_size": float(sz)}
    r = match_two_sided_ortho_images(front, mf, dict(meta), back, mb, dict(meta), match_mode="silhouette")
    assert r["match_mode"] == "silhouette"
    assert abs(r["scale"] - 1.0) < 0.03
    assert r["silhouette_iou"] > 0.97  # clipped corner lands on the clipped corner
    assert not r["orientation_ambiguous"]


def test_presets_paper_vs_cloth():
    from core.artifact_presets import apply_preset_config, get_preset, public_presets

    paper = apply_preset_config({"multiface": {"x": 1}}, "paper-2side")["multiface"]
    assert paper["thin_match_mode"] == "silhouette" and paper["thin_rim_mode"] == "perimeter"
    assert paper["thin_sheet_thickness_mm"] == 0.3 and paper["x"] == 1
    embroidery = get_preset("flat-2side")  # "Bức thêu 2 mặt": 0.5 mm cloth, straight edge
    assert embroidery["label"] == "Bức thêu 2 mặt" and embroidery["sheet_thickness_mm"] == 0.5
    assert embroidery["config"]["multiface"]["thin_sheet_thickness_mm"] == 0.5
    assert "thin_edge_round_mm" not in embroidery["config"]["multiface"]
    cutout = get_preset("embroidery-cutout")
    assert cutout["sheet_thickness_mm"] == 0.8
    assert cutout["config"]["multiface"]["thin_edge_round_mm"] > 0  # soft rolled edge
    assert any(p["id"] == "paper-2side" and p["sheet_thickness_mm"] == 0.3 for p in public_presets())
