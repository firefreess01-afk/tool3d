"""Cong chat luong: tool tu biet ban dung nao can nguoi xem lai, khong con ghi SUCCESS cho moi thu.

Hai lop, bat bang `quality_gate.enabled` trong config:
  1. Trong luc dung (arm + check_masks + after_stage): mask rong hang loat, ghep anh hong, khop khoi hong
     -> dung som (QualityStop, main.py tra ma 3). Chay lai voi --resume la di tiep qua buoc do.
  2. Sau khi dung xong (evaluate): doc report.json + so model voi anh chup (core.photo_check)
     -> <output>/quality_gate.json: verdict ok | review | stopped | failed, kem ly do tieng Viet.
Nguong lay tu 40 ban dung cu, xem DECISIONS.md 2026-12-28.
    python -m core.quality_gate <output_dir>
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

FILENAME = "quality_gate.json"
EXIT_CODE = 3

DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "photo_check": True,
    # dung som
    "stop_empty_masks": 0.3,
    "stop_aligned_ratio": 0.5,
    "stop_iou": 0.5,
    # can xem lai
    "min_aligned_ratio": 0.9,
    "min_iou": 0.91,
    "min_ncc": 0.6,
    "min_sharp": 0.6,
    "max_shifted": 0.12,
    "max_tint": 0.11,
    "min_views": 3,
}
SOFT = {"soft-deformable", "photo-only-soft"}


class QualityStop(RuntimeError):
    """Buoc vua xong hong nang: dung tiep chi ton thoi gian."""


_armed: dict[str, Any] | None = None


def settings(config: dict[str, Any] | None) -> dict[str, Any]:
    return {**DEFAULTS, **((config or {}).get("quality_gate") or {})}


def arm(config: dict[str, Any] | None) -> None:
    global _armed
    s = settings(config)
    _armed = s if s["enabled"] else None


# ---------------- 1. trong luc dung ----------------
def check_masks(poses: list[tuple[Path, Path | None]], samples: int = 24) -> None:
    """Dung khi nhieu mask cua mot tu the bi rong (mau rai deu trong thu muc)."""
    if _armed is None:
        return
    from PIL import Image

    from core.auto_mask import list_photos

    for photos, masks in poses:
        if masks is None or not Path(masks).is_dir():
            continue
        by = {p.stem.lower(): p for p in Path(masks).iterdir() if p.is_file()}
        files = [by.get(f"{p.stem.lower()}_mask") or by.get(f"{p.stem.lower()}-mask") or by.get(p.stem.lower()) for p in list_photos(photos)]
        files = [f for f in files if f is not None]
        files = files[:: max(1, len(files) // samples)]
        empty = 0
        for f in files:
            try:
                with Image.open(f) as im:
                    im = im.convert("L")
                    im.thumbnail((512, 512))
                    empty += sum(im.histogram()[128:]) < 0.0003 * im.width * im.height
            except OSError:  # file hong: de luong dung tu bao, cong khong duoc lam sap ban dung
                continue
        if files and empty / len(files) > _armed["stop_empty_masks"]:
            raise QualityStop(f"Mask rỗng {empty}/{len(files)} ảnh thử ở '{Path(photos).name}': tách nền hỏng, cần đổi model mask")


def _median_iou(m: dict[str, Any]) -> float | None:
    a = m.get("silhouette_audit")
    v = a.get("median_iou") if isinstance(a, dict) else None
    return float(v) if v is not None else None


def after_stage(stage: str, metrics: dict[str, Any] | None) -> None:
    """Goi tu PipelineState.mark_stage_done, nen moi luong dung deu qua day."""
    if _armed is None or not metrics:
        return
    if "pose_joint" in stage:  # ghep chung moi tu the hong thi luong tu chuyen sang ghep tung tu the
        return
    r = metrics.get("aligned_ratio")
    if isinstance(r, (int, float)) and r < _armed["stop_aligned_ratio"]:
        raise QualityStop(f"Ghép ảnh hỏng ({stage}): chỉ {r:.0%} ảnh ghép được")
    iou = _median_iou(metrics)
    if iou is not None and iou < _armed["stop_iou"]:
        raise QualityStop(f"Khớp khối hỏng ({stage}): bóng viền chỉ trùng ảnh {iou:.0%}")


# ---------------- 2. sau khi dung ----------------
def judge(metrics: dict[str, Any], photo: dict[str, Any] | None, s: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(ly do can xem lai, ghi chu). `metrics` = core.metrics.get_metrics, `photo` = core.photo_check.check_photos."""
    bad: list[str] = []
    notes: list[str] = []
    for c in metrics.get("checks") or []:
        if c["status"] == "fail" and not c["key"].startswith("silhouette_iou"):
            bad.append(c["detail"])
    for r in metrics.get("registration") or []:
        if r.get("aligned_ratio") is not None and r["aligned_ratio"] < s["min_aligned_ratio"]:
            bad.append(f"{r['pose']}: chỉ {r['aligned_ratio']:.0%} ảnh ghép được")
    poses = (photo or {}).get("poses") or {}
    soft = metrics.get("artifact_type") in SOFT
    if not poses:
        notes.append("Chưa so được model với ảnh chụp" + (f" ({photo['reason']})" if (photo or {}).get("reason") else ""))
        for r in metrics.get("registration") or []:
            if r.get("silhouette_iou") is not None and r["silhouette_iou"] < s["min_iou"]:
                bad.append(f"{r['pose']}: bóng viền chỉ trùng ảnh {r['silhouette_iou']:.0%}")
    for i, (name, p) in enumerate(poses.items()):
        if soft and i > 0:  # do mem doi phom khi lat: tu the sau khong the trung voi khoi cua tu the dau
            notes.append(f"{name}: đồ mềm, không so được với khối của tư thế đầu")
            continue
        if p["views"] < s["min_views"]:
            notes.append(f"{name}: chỉ so được {p['views']} ảnh")
        if p["iou"] is not None and p["iou"] < s["min_iou"]:
            bad.append(f"{name}: khối chỉ trùng ảnh {p['iou']:.0%}")
        if p.get("ncc") is not None:
            if p["ncc"] < s["min_ncc"]:
                bad.append(f"{name}: họa tiết không giống ảnh (điểm {p['ncc']:.2f}, bình thường trên 0,7), có thể lệch hoặc nhòe")
            if p["far"] > s["max_shifted"]:
                bad.append(f"{name}: {p['far']:.0%} vùng họa tiết bị lệch chỗ so với ảnh")
            if p["sharp"] < s["min_sharp"]:
                bad.append(f"{name}: texture mờ (độ nét bằng {p['sharp']:.0%} ảnh, bình thường 65–90%)")
        else:
            notes.append(f"{name}: bề mặt ít họa tiết, không đo được độ lệch và độ nét")
        if p.get("tint") is not None and p["tint"] > s["max_tint"]:
            bad.append(f"{name}: màu ngả khác ảnh {p['tint']:.0%}")
    return bad, notes


def save(out_dir: Path, verdict: str, reasons: list[str], **extra: Any) -> dict[str, Any]:
    res = {"verdict": verdict, "reasons": reasons, "checked_at": datetime.now().isoformat(timespec="seconds"), **extra}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / FILENAME).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def load(out_dir: Path) -> dict[str, Any] | None:
    try:
        d = json.loads((Path(out_dir) / FILENAME).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) and d.get("verdict") else None
    except (OSError, ValueError):
        return None


def evaluate(out_dir: Path, config: dict[str, Any] | None = None) -> dict[str, Any]:
    from core.metrics import get_metrics

    out_dir, s = Path(out_dir), settings(config)
    photo: dict[str, Any] | None = None
    if s["photo_check"]:
        try:
            from core.photo_check import check_photos

            photo = check_photos(out_dir, save_png=out_dir / "qa_so_voi_anh.jpg")
        except Exception as exc:  # phep do hong khong duoc lam hong ban dung
            photo = {"ok": False, "reason": f"lỗi khi so ảnh: {exc}"}
    m = get_metrics(out_dir, include_texture_stats=False)
    bad, notes = judge(m, photo, s)
    verdict = "failed" if not m["has_report"] else "review" if bad else "ok"
    return save(out_dir, verdict, bad, notes=notes, photo_check=photo)


def main(argv: list[str]) -> int:
    from core.state import load_config

    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8", errors="replace")
    r = evaluate(Path(argv[0]), load_config(Path(__file__).resolve().parent.parent / "config.yaml"))
    print(f"[CỔNG] {'ĐẠT' if r['verdict'] == 'ok' else 'CẦN XEM LẠI'} {Path(argv[0]).name}")
    for x in r["reasons"]:
        print(f"[CỔNG]   - {x}")
    for x in r["notes"]:
        print(f"[CỔNG]   (ghi chú) {x}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
