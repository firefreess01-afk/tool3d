"""Auto-QA Agent for strict 3D museum artifact quality inspection (3D Model vs Real Photos).

Zero-dependency REST integration supporting:
  1. Google Gemini API (gemini-3.5-flash / gemini-3.5-flash-lite / gemini-3.6-flash / gemini-3.1-pro-preview)
  2. Ollama Local Vision LLMs (qwen2.5vl:7b / gemma3:12b / llama3.2-vision) — 100% free & offline
  3. OpenAI-compatible Vision endpoints (OpenAI, LM Studio, vLLM)

3-Tier Strict Museum Acceptance Workflow:
  - Tier 1 (0-cost local evidence assembly):
      * Reads numeric metrics (report.json, IoU, bbox error, marker residuals, file deliverables)
      * Builds 3 visual evidence sheets:
          1) Lit 6-view textured 3D render (studio light gray, matches Windows 3D Viewer)
          2) Pure gray Clay 6-view geometry render (exposes pitting, seam steps, stair-stepping, flat black caps)
          3) Real Reference Photo contact sheet (auto-discovered from report/testdata or user folder)
  - Tier 2 (Strict 6-Criterion Vision Rubric + Deterministic Anti-Inflation Scoring):
      * Vision LLM scores 6 weighted criteria independently (0-10) with evidence & photo comparison
      * Python deterministically computes the weighted final score AND enforces Hard Caps:
          - Any HIGH defect -> score capped <= 6.5, status cannot be PASS
          - >= 2 MEDIUM defects -> score capped <= 7.5
          - >= 1 MEDIUM defect -> score capped <= 8.4
  - Tier 3 (Optional Closed-Loop Auto-Fix):
      * Triggers local Stage 6 fixers (delight / close_holes / view_obj) and re-reviews.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageOps

CONFIG_FILENAME = ".qa_agent_config.json"
REVIEW_FILENAME = "qa_agent_review.json"

ALLOWED_PROVIDERS = {"gemini", "ollama", "openai_compat"}
ALLOWED_STATUSES = {"PASS", "AUTO_FIX", "MANUAL_REVIEW"}
AUTO_FIX_ACTIONS = {
    "run_delight",
    "run_despill_fringe",
    "run_erode_and_retexture",
    "run_retexture_high_sharpness",
    "run_close_holes",
    "run_view_obj_export",
}
ALLOWED_ACTIONS = {"accept", "manual_check", *AUTO_FIX_ACTIONS}

VISION_MODEL_HINTS = (
    "vl",
    "vision",
    "gemma3",
    "llava",
    "minicpm-v",
    "bakllava",
    "moondream",
    "pixtral",
    "internvl",
    "mistral-small3",
)

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}

# 6 Official Museum Acceptance Criteria (default weights sum to 100)
RUBRIC_CRITERIA_META: list[dict[str, Any]] = [
    {
        "key": "geometry_smoothness",
        "label_vi": "Độ mịn lưới & Hình học (Clay)",
        "default_weight": 25,
        "desc_vi": "Soi ảnh lưới Clay: kiểm tra rỗ tổ ong (pitting), gợn bậc thang, móp méo, lỗ thủng, hạt bụi rời.",
    },
    {
        "key": "seam_and_form",
        "label_vi": "Khớp nối 2 mặt & Đúng phom gốc",
        "default_weight": 20,
        "desc_vi": "Soi 4 cạnh mép & đối chiếu ảnh chụp thật: kiểm tra bậc thang khớp nối, cánh thừa, lật 180°, tỷ lệ dáng.",
    },
    {
        "key": "photo_color_fidelity",
        "label_vi": "Màu sắc & Hoa văn so với Ảnh Gốc",
        "default_weight": 20,
        "desc_vi": "Đối chiếu 1-1 với ảnh chụp thực tế: độ nét chữ/hoa văn, trung thực màu vải/chất liệu, không bóng ma (ghosting) hay kéo giãn UV.",
    },
    {
        "key": "lighting_and_mask",
        "label_vi": "Ánh sáng, Khử bóng đen & Sạch viền Mask",
        "default_weight": 15,
        "desc_vi": "Kiểm tra vùng tối kịt dưới gầm bèo/viền/đáy, ám đen nền bàn chụp, mảng tam giác phẳng đen do bịt lỗ xấu.",
    },
    {
        "key": "metric_accuracy",
        "label_vi": "Chỉ số đo đạc & Kỹ thuật (IoU / Sai số)",
        "default_weight": 10,
        "desc_vi": "Đánh giá Silhouette IoU, sai số bbox/marker mm, mật độ mặt lưới và độ phân giải texture 4K/8K.",
    },
    {
        "key": "deliverables_ready",
        "label_vi": "Đầy đủ chuẩn bàn giao (GLB / View OBJ)",
        "default_weight": 10,
        "desc_vi": "Có đủ Master OBJ, Web PBR GLB và bản xem mượt 360° (*_view.obj) không khóa góc.",
    },
]

RUBRIC_PRESETS: dict[str, dict[str, Any]] = {
    "museum_strict": {
        "label_vi": "Bảo Tàng Nghiêm Ngặt (Cân bằng 6 tiêu chí)",
        "weights": {
            "geometry_smoothness": 25,
            "seam_and_form": 20,
            "photo_color_fidelity": 20,
            "lighting_and_mask": 15,
            "metric_accuracy": 10,
            "deliverables_ready": 10,
        },
        "custom_rules": (
            "- Phạt nặng nếu bề mặt vải/gốm bị rỗ tổ ong trên ảnh Clay.\n"
            "- Đối chiếu trực tiếp chữ thêu, hoa văn và tông màu với bảng ảnh chụp gốc; nếu sai màu rõ rệt hoặc mờ nhòe thì chấm dưới 7 điểm.\n"
            "- Kiểm tra kỹ 4 cạnh viền: nếu có bậc thang khớp nối, màng tam giác đen phẳng hoặc bóng đen bàn chụp phải liệt kê rõ góc nhìn."
        ),
    },
    "soft_2sided": {
        "label_vi": "Hiện Vật Vải Mềm / 2 Mặt (Gối, Áo, Túi, Thêu)",
        "weights": {
            "geometry_smoothness": 25,
            "seam_and_form": 25,
            "photo_color_fidelity": 20,
            "lighting_and_mask": 15,
            "metric_accuracy": 5,
            "deliverables_ready": 10,
        },
        "custom_rules": (
            "- Ưu tiên soi cực kỹ 4 mép viền ghép giữa mặt trên và mặt dưới (viền ren, đường may, dây đeo): không được có khớp nối dư thừa, hở khe hay lật 180°.\n"
            "- Kiểm tra dưới gầm viền ren/quai túi xem có ám bóng đen đậm bàn chụp hay màng tam giác đen chắn ngang nếp gấp không.\n"
            "- So với ảnh chụp gốc: hoa văn thêu và nếp vải phải tự nhiên, không bị rỗ sần."
        ),
    },
    "rigid_stl": {
        "label_vi": "Khối Cứng Chuẩn Quét STL (Gốm, Gỗ, Kim Loại)",
        "weights": {
            "geometry_smoothness": 15,
            "seam_and_form": 15,
            "photo_color_fidelity": 30,
            "lighting_and_mask": 15,
            "metric_accuracy": 15,
            "deliverables_ready": 10,
        },
        "custom_rules": (
            "- Bắt buộc đối chiếu sát độ sắc nét hoa văn và vị trí chi tiết lên đúng hình khối STL (không lệch texture, không bóng ma).\n"
            "- Kiểm tra sai số đo đạc bbox_error_mm (< 0.1 mm) và Silhouette IoU (>= 0.90).\n"
            "- Đáy và các góc khuất phải đều màu, không loang đen từ bàn xoay."
        ),
    },
}


def default_rubric_weights() -> dict[str, int]:
    return {c["key"]: int(c["default_weight"]) for c in RUBRIC_CRITERIA_META}


@dataclass
class QAAgentConfig:
    provider: str = "gemini"  # gemini | ollama | openai_compat
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5vl:7b"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"
    auto_fix: bool = False
    max_fix_rounds: int = 2
    pass_score_threshold: float = 8.2
    timeout_sec: int = 240
    render_clay_evidence: bool = True
    include_reference_photos: bool = True
    rubric_preset: str = "museum_strict"
    rubric_weights: dict[str, int] = field(default_factory=default_rubric_weights)
    custom_rules: str = RUBRIC_PRESETS["museum_strict"]["custom_rules"]

    def effective_gemini_key(self) -> str:
        return (self.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()

    def effective_openai_key(self) -> str:
        return (self.openai_api_key or os.environ.get("OPENAI_API_KEY", "")).strip()

    @staticmethod
    def _mask_key(k: str) -> str:
        k = k.strip()
        if not k:
            return ""
        if len(k) <= 8:
            return "*" * len(k)
        return f"{k[:4]}...{k[-4:]}"

    def normalized_weights(self) -> dict[str, int]:
        base = default_rubric_weights()
        if isinstance(self.rubric_weights, dict):
            for k in base:
                if k in self.rubric_weights:
                    try:
                        base[k] = max(0, min(100, int(self.rubric_weights[k])))
                    except Exception:
                        pass
        if sum(base.values()) <= 0:
            return default_rubric_weights()
        return base

    def to_public_dict(self) -> dict[str, Any]:
        g_key = self.effective_gemini_key()
        o_key = self.effective_openai_key()
        return {
            "provider": self.provider,
            "gemini_model": self.gemini_model,
            "has_gemini_key": bool(g_key),
            "gemini_key_hint": self._mask_key(g_key),
            "gemini_key_from_env": bool(not self.gemini_api_key.strip() and os.environ.get("GEMINI_API_KEY")),
            "ollama_url": self.ollama_url,
            "ollama_model": self.ollama_model,
            "openai_base_url": self.openai_base_url,
            "openai_model": self.openai_model,
            "has_openai_key": bool(o_key),
            "openai_key_hint": self._mask_key(o_key),
            "auto_fix": self.auto_fix,
            "max_fix_rounds": self.max_fix_rounds,
            "pass_score_threshold": self.pass_score_threshold,
            "timeout_sec": self.timeout_sec,
            "render_clay_evidence": self.render_clay_evidence,
            "include_reference_photos": self.include_reference_photos,
            "rubric_preset": self.rubric_preset,
            "rubric_weights": self.normalized_weights(),
            "custom_rules": self.custom_rules,
            "rubric_criteria_meta": RUBRIC_CRITERIA_META,
            "rubric_presets": RUBRIC_PRESETS,
        }


def load_qa_config(harness_root: Path) -> QAAgentConfig:
    cfg_path = harness_root / CONFIG_FILENAME
    if not cfg_path.is_file():
        return QAAgentConfig()
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = QAAgentConfig()
        for k, v in raw.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        if cfg.provider not in ALLOWED_PROVIDERS:
            cfg.provider = "gemini"
        cfg.max_fix_rounds = max(0, min(3, int(cfg.max_fix_rounds)))
        cfg.pass_score_threshold = max(1.0, min(10.0, float(cfg.pass_score_threshold)))
        cfg.timeout_sec = max(30, min(420, int(cfg.timeout_sec)))
        cfg.rubric_weights = cfg.normalized_weights()
        return cfg
    except Exception:
        return QAAgentConfig()


def save_qa_config(harness_root: Path, updates: dict[str, Any]) -> QAAgentConfig:
    cfg = load_qa_config(harness_root)
    if "provider" in updates and str(updates["provider"]) in ALLOWED_PROVIDERS:
        cfg.provider = str(updates["provider"])
    if "gemini_model" in updates and str(updates["gemini_model"]).strip():
        cfg.gemini_model = str(updates["gemini_model"]).strip()
    if "ollama_url" in updates and str(updates["ollama_url"]).strip():
        cfg.ollama_url = str(updates["ollama_url"]).strip().rstrip("/")
    if "ollama_model" in updates and str(updates["ollama_model"]).strip():
        cfg.ollama_model = str(updates["ollama_model"]).strip()
    if "openai_base_url" in updates and str(updates["openai_base_url"]).strip():
        cfg.openai_base_url = str(updates["openai_base_url"]).strip().rstrip("/")
    if "openai_model" in updates and str(updates["openai_model"]).strip():
        cfg.openai_model = str(updates["openai_model"]).strip()

    if updates.get("clear_gemini_key"):
        cfg.gemini_api_key = ""
    elif isinstance(updates.get("gemini_api_key"), str) and updates["gemini_api_key"].strip():
        cfg.gemini_api_key = updates["gemini_api_key"].strip()

    if updates.get("clear_openai_key"):
        cfg.openai_api_key = ""
    elif isinstance(updates.get("openai_api_key"), str) and updates["openai_api_key"].strip():
        cfg.openai_api_key = updates["openai_api_key"].strip()

    if "auto_fix" in updates:
        cfg.auto_fix = bool(updates["auto_fix"])
    if "max_fix_rounds" in updates:
        cfg.max_fix_rounds = max(0, min(3, int(updates["max_fix_rounds"])))
    if "pass_score_threshold" in updates:
        cfg.pass_score_threshold = max(1.0, min(10.0, float(updates["pass_score_threshold"])))
    if "timeout_sec" in updates:
        cfg.timeout_sec = max(30, min(420, int(updates["timeout_sec"])))
    if "render_clay_evidence" in updates:
        cfg.render_clay_evidence = bool(updates["render_clay_evidence"])
    if "include_reference_photos" in updates:
        cfg.include_reference_photos = bool(updates["include_reference_photos"])
    if "rubric_preset" in updates and str(updates["rubric_preset"]).strip():
        cfg.rubric_preset = str(updates["rubric_preset"]).strip()
    if isinstance(updates.get("rubric_weights"), dict):
        cfg.rubric_weights = updates["rubric_weights"]
        cfg.rubric_weights = cfg.normalized_weights()
    if isinstance(updates.get("custom_rules"), str):
        cfg.custom_rules = updates["custom_rules"].strip()

    cfg_path = harness_root / CONFIG_FILENAME
    cfg_path.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
    return cfg


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 180,
    retries: int = 2,
) -> dict[str, Any]:
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    data_bytes = None
    if payload is not None:
        data_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers["Content-Type"] = "application/json; charset=utf-8"

    attempts = max(1, int(retries))
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(url, data=data_bytes, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            last_exc = RuntimeError(f"HTTP {exc.code} from {urllib.parse.urlparse(url).netloc}: {err_body or exc.reason}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < attempts:
                time.sleep(3.0 * attempt)
                continue
            raise last_exc from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = RuntimeError(f"Connection/timeout error ({urllib.parse.urlparse(url).netloc}): {exc}")
            if attempt < attempts:
                time.sleep(3.0 * attempt)
                continue
            raise last_exc from exc
    raise last_exc or RuntimeError(f"HTTP request failed: {url}")


def test_provider_connection(cfg: QAAgentConfig) -> dict[str, Any]:
    """Validate API key / local Ollama server and return available vision models."""
    t0 = time.perf_counter()
    if cfg.provider == "gemini":
        key = cfg.effective_gemini_key()
        if not key:
            return {
                "ok": False,
                "provider": "gemini",
                "message": "Chưa nhập Gemini API Key (hoặc biến môi trường GEMINI_API_KEY).",
                "models": [],
            }
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={urllib.parse.quote(key)}"
        data = _http_json(url, method="GET", timeout=20)
        skip_tokens = ("tts", "transcribe", "-image", "embedding", "aqa", "bison", "imagen", "veo")
        models = []
        for m in data.get("models", []):
            name = str(m.get("name", "")).replace("models/", "")
            methods = m.get("supportedGenerationMethods", [])
            low = name.lower()
            if (
                "generateContent" in methods
                and ("gemini-3" in low or "gemini-2" in low)
                and not any(tok in low for tok in skip_tokens)
            ):
                models.append(name)
        preferred_order = (
            "gemini-2.5-pro",
            "gemini-3.1-pro-preview",
            "gemini-3.5-flash",
            "gemini-2.5-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "gemini-3-flash-preview",
            "gemini-3.1-flash-lite",
        )
        preferred = [m for m in preferred_order if m in models]
        others = [m for m in models if m not in preferred]
        ordered = preferred + others
        return {
            "ok": True,
            "provider": "gemini",
            "message": f"Kết nối Google Gemini API thành công ({len(ordered)} model khả dụng, {(time.perf_counter()-t0)*1000:.0f} ms).",
            "models": ordered[:20],
            "recommended_model": ordered[0] if ordered else cfg.gemini_model,
        }

    if cfg.provider == "ollama":
        base = cfg.ollama_url.rstrip("/")
        try:
            data = _http_json(f"{base}/api/tags", method="GET", timeout=8)
        except Exception as exc:
            return {
                "ok": False,
                "provider": "ollama",
                "message": (
                    f"Không kết nối được Ollama tại {base}. "
                    "Hãy cài Ollama (https://ollama.com) và chạy `ollama pull qwen2.5vl:7b`. "
                    f"Chi tiết: {exc}"
                ),
                "models": [],
            }
        all_models = [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]
        vision_models = [m for m in all_models if any(h in m.lower() for h in VISION_MODEL_HINTS)]
        if not all_models:
            msg = f"Ollama đang chạy tại {base} nhưng chưa tải model nào. Chạy `ollama pull qwen2.5vl:7b` để dùng Vision QA miễn phí."
        elif not vision_models:
            msg = (
                f"Ollama đang chạy ({len(all_models)} model), nhưng chưa thấy model Vision. "
                "Khuyên chạy `ollama pull qwen2.5vl:7b` hoặc `ollama pull gemma3:12b`."
            )
        else:
            msg = f"Kết nối Ollama thành công ({len(vision_models)} Vision model sẵn sàng: {', '.join(vision_models[:4])})."
        return {
            "ok": True,
            "provider": "ollama",
            "message": msg,
            "models": vision_models + [m for m in all_models if m not in vision_models],
            "vision_models": vision_models,
            "recommended_model": vision_models[0] if vision_models else (all_models[0] if all_models else "qwen2.5vl:7b"),
        }

    base = cfg.openai_base_url.rstrip("/")
    headers = {}
    key = cfg.effective_openai_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = _http_json(f"{base}/models", method="GET", headers=headers, timeout=15)
    models = [str(m.get("id", "")) for m in data.get("data", []) if m.get("id")]
    return {
        "ok": True,
        "provider": "openai_compat",
        "message": f"Kết nối thành công tới {base} ({len(models)} model khả dụng).",
        "models": models[:30],
        "recommended_model": cfg.openai_model,
    }


test_provider_connection.__test__ = False  # Prevent pytest from collecting this helper


def _encode_image_for_vlm(img_path: Path, max_side: int = 1600, jpeg_quality: int = 88) -> tuple[str, str]:
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return "image/jpeg", b64


def _norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def discover_reference_photo_folders(
    output_dir: Path,
    harness_root: Path,
    explicit_ref_dir: str = "",
) -> list[tuple[str, Path]]:
    """Locate original studio photo folders (e.g. mat-tren/jpg, mat-duoi/jpg) for 3D-vs-Photo comparison."""
    candidates: list[Path] = []
    if explicit_ref_dir and Path(explicit_ref_dir).is_dir():
        candidates.append(Path(explicit_ref_dir))

    # 1. Check report.json or work/inspect_metrics.json for exact recorded source photo paths
    for meta_p in (
        output_dir / "report.json",
        output_dir / "work" / "inspect_metrics.json",
        output_dir / "work" / "merge_texture_metrics.json",
    ):
        if not meta_p.is_file():
            continue
        try:
            data = json.loads(meta_p.read_text(encoding="utf-8"))
            # Single-pose report
            inp = data.get("inputs", {})
            if isinstance(inp, dict):
                for k in ("images_dir", "photos_dir"):
                    v = inp.get(k)
                    if v and Path(v).is_dir():
                        candidates.append(Path(v))
                for p in inp.get("poses", []) or []:
                    if isinstance(p, dict):
                        for pk in ("photos_dir", "images_dir"):
                            pv = p.get(pk)
                            if pv and Path(pv).is_dir():
                                candidates.append(Path(pv))
            # Multiface poses list
            for p in data.get("poses_alignment_and_registration", []) or []:
                if isinstance(p, dict):
                    for pk in ("photos_dir", "images_dir"):
                        pv = p.get(pk)
                        if pv and Path(pv).is_dir():
                            candidates.append(Path(pv))
            # 2-chunk Metashape inspect_metrics
            for ch in data.get("chunks", []) or []:
                sp = ch.get("sample_photo") if isinstance(ch, dict) else None
                if sp and Path(sp).parent.is_dir():
                    candidates.append(Path(sp).parent)
        except Exception:
            pass

    # 1b. Fallback to cameras.json inside work/ or work/pose_*/ (exact photo_path recorded by Stage 2)
    if not candidates:
        for cam_j in sorted(list((output_dir / "work").glob("cameras.json")) + list((output_dir / "work").glob("pose_*/cameras.json"))):
            try:
                cdata = json.loads(cam_j.read_text(encoding="utf-8"))
                for c in cdata.get("cameras", [])[:5]:
                    pp = c.get("photo_path") if isinstance(c, dict) else None
                    if pp and Path(pp).parent.is_dir():
                        candidates.append(Path(pp).parent)
                        break
            except Exception:
                pass

    # 2. Always also check testdata/<folder> by artifact name if we didn't find any valid existing folder yet
    testdata_root = harness_root / "testdata"
    if testdata_root.is_dir():
        out_clean = _norm_token(re.sub(r"^output_", "", output_dir.name, flags=re.IGNORECASE))
        best_match: Path | None = None
        best_len = 0
        for sub in sorted(testdata_root.iterdir()):
            if not sub.is_dir():
                continue
            sub_clean = _norm_token(sub.name)
            if not sub_clean:
                continue
            if sub_clean in out_clean or out_clean.startswith(sub_clean):
                if len(sub_clean) > best_len:
                    best_len = len(sub_clean)
                    best_match = sub
        if best_match is not None and best_match not in candidates:
            candidates.append(best_match)

    # Expand root artifact folders into actual photo leaf folders (excluding masks/ and scan3d/)
    photo_dirs: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for base in candidates:
        base_r = base.resolve()
        # Check if base itself directly has photos
        direct_imgs = [p for p in base_r.iterdir() if p.is_file() and p.suffix.lower() in PHOTO_EXTS] if base_r.is_dir() else []
        if direct_imgs and "mask" not in base_r.name.lower():
            if base_r not in seen:
                seen.add(base_r)
                lbl = base_r.parent.name if base_r.name.lower() in ("jpg", "jpeg", "images", "photos") else base_r.name
                photo_dirs.append((lbl, base_r))
            continue
        # Otherwise search subdirectories (skip mask / scan3d / output)
        for sub in sorted(base_r.rglob("*")):
            if not sub.is_dir():
                continue
            parts_low = [x.lower() for x in sub.relative_to(base_r).parts]
            if any(bad in pt for pt in parts_low for bad in ("mask", "scan3d", "stl", "output", "work")):
                continue
            imgs = [p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in PHOTO_EXTS]
            if len(imgs) >= 1 and sub not in seen:
                seen.add(sub)
                lbl = sub.parent.name if sub.name.lower() in ("jpg", "jpeg", "images", "photos") else sub.name
                photo_dirs.append((lbl, sub))
    return photo_dirs


def build_reference_photo_sheet(
    output_dir: Path,
    harness_root: Path,
    explicit_ref_dir: str = "",
    max_photos: int = 6,
) -> tuple[Path | None, list[str]]:
    """Create a 2x3 or 2x2 labeled contact sheet of real studio photos for direct 3D-vs-Photo QA."""
    photo_dirs = discover_reference_photo_folders(output_dir, harness_root, explicit_ref_dir=explicit_ref_dir)
    if not photo_dirs:
        return None, []

    chosen: list[tuple[str, Path]] = []
    per_dir = max(1, max_photos // len(photo_dirs))
    for lbl, d in photo_dirs[:max_photos]:
        imgs = sorted([p for p in d.iterdir() if p.is_file() and p.suffix.lower() in PHOTO_EXTS])
        if not imgs:
            continue
        n = len(imgs)
        # Pick evenly spaced angles (e.g., side, 45-deg, overhead/top) from each pose folder
        if per_dir == 1:
            idxs = [n // 2]
        elif per_dir == 2:
            idxs = [max(0, n // 4), min(n - 1, (3 * n) // 4)]
        else:
            step = max(1, n // per_dir)
            idxs = [min(n - 1, i * step + step // 2) for i in range(per_dir)]
        for idx in dict.fromkeys(idxs):
            chosen.append((f"Ảnh gốc ({lbl}) - {imgs[idx].name}", imgs[idx]))
            if len(chosen) >= max_photos:
                break
        if len(chosen) >= max_photos:
            break

    if not chosen:
        return None, []

    tile_w, tile_h = 640, 480
    cols = 3 if len(chosen) >= 5 else 2
    rows = (len(chosen) + cols - 1) // cols
    grid = Image.new("RGB", (tile_w * cols, tile_h * rows), (24, 28, 34))

    used_names: list[str] = []
    for i, (label, fp) in enumerate(chosen):
        try:
            with Image.open(fp) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((tile_w, tile_h - 34), Image.Resampling.LANCZOS)
                tile = Image.new("RGB", (tile_w, tile_h), (28, 32, 38))
                ox = (tile_w - im.width) // 2
                oy = 34 + (tile_h - 34 - im.height) // 2
                tile.paste(im, (ox, oy))
                d = ImageDraw.Draw(tile)
                d.rectangle([0, 0, tile_w, 34], fill=(16, 24, 38))
                d.text((10, 9), label[:68], fill=(110, 231, 255))
                r, c = divmod(i, cols)
                grid.paste(tile, (c * tile_w, r * tile_h))
                used_names.append(str(fp))
        except Exception:
            continue

    if not used_names:
        return None, []
    out_png = output_dir / "qa_ref_photos_sheet.png"
    grid.save(out_png)
    return out_png, used_names


def render_strict_lit_and_clay_qa(
    obj_path: Path,
    out_lit_png: Path,
    out_clay_png: Path,
    harness_root: Path,
    log_cb: Callable[[str], None] | None = None,
    y_up: bool = False,
) -> tuple[bool, bool, dict[str, Any]]:
    """Render BOTH lit Windows-3D-Viewer-style textured 6-view AND pure gray Clay 6-view + topology stats.

    The view presets assume Z-up (master OBJ in STL space). Pass ``y_up=True`` for Y-up meshes
    such as ``*_view.obj`` so they are rotated to Z-up before rendering.
    """
    code = f"""
import json, open3d as o3d, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw

obj_p = Path({str(obj_path)!r})
lit_p = Path({str(out_lit_png)!r})
clay_p = Path({str(out_clay_png)!r})

m_tex = o3d.io.read_triangle_mesh(str(obj_p), enable_post_processing=True)
if {bool(y_up)!r}:
    # Y-up -> Z-up (+90 deg about X maps +Y onto +Z) so the Z-up view presets below apply.
    m_tex.rotate(o3d.geometry.get_rotation_matrix_from_xyz((np.pi / 2, 0.0, 0.0)), center=(0.0, 0.0, 0.0))
m_tex.compute_vertex_normals()

# Welded pure-clay mesh for accurate topology & geometry inspection
m_clay = o3d.geometry.TriangleMesh()
m_clay.vertices = o3d.utility.Vector3dVector(np.asarray(m_tex.vertices).copy())
m_clay.triangles = o3d.utility.Vector3iVector(np.asarray(m_tex.triangles).copy())
m_clay.remove_duplicated_vertices()
m_clay.remove_duplicated_triangles()
m_clay.compute_vertex_normals()
m_clay.paint_uniform_color([0.52, 0.50, 0.48])  # Matte sculptor clay (zero whiteout glare!)

tc, cnt, _ = m_clay.cluster_connected_triangles()
cnt_sorted = sorted(np.asarray(cnt).tolist(), reverse=True)
be_all = m_clay.get_non_manifold_edges(allow_boundary_edges=False)
nm_only = m_clay.get_non_manifold_edges(allow_boundary_edges=True)
stats = {{
    "welded_verts": int(len(m_clay.vertices)),
    "triangles": int(len(m_clay.triangles)),
    "connected_components": int(len(cnt_sorted)),
    "main_component_ratio": round(cnt_sorted[0] / max(1, sum(cnt_sorted)), 4) if cnt_sorted else 0.0,
    "boundary_edges": int(max(0, len(be_all) - len(nm_only))),
    "non_manifold_edges": int(len(nm_only)),
    "watertight": bool(m_clay.is_watertight()),
}}

c = np.asarray(m_clay.vertices).mean(axis=0)
views = [
    ("Top (+Z)", [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 0.68),
    ("Bottom (-Z)", [0.0, 0.0, -1.0], [0.0, 1.0, 0.0], 0.68),
    ("Side 1 (-Y)", [0.0, -0.96, 0.28], [0.0, 0.28, 0.96], 0.56),
    ("Side 2 (+Y)", [0.0, 0.96, 0.28], [0.0, -0.28, 0.96], 0.56),
    ("Side 3 (-X)", [-0.96, 0.0, 0.28], [0.28, 0.0, 0.96], 0.56),
    ("Side 4 (+X)", [0.96, 0.0, 0.28], [-0.28, 0.0, 0.96], 0.56),
]

vis = o3d.visualization.Visualizer()
vis.create_window(width=640, height=500, visible=False)
opt = vis.get_render_option()
opt.background_color = np.array([0.86, 0.87, 0.89])
opt.mesh_show_back_face = True
opt.light_on = True
ctr = vis.get_view_control()

def render_grid(geo, tag, out_path):
    vis.clear_geometries()
    vis.add_geometry(geo)
    tiles = []
    for lbl, front, up, zoom in views:
        ctr.set_lookat(c)
        ctr.set_front(front)
        ctr.set_up(up)
        ctr.set_zoom(zoom)
        vis.poll_events(); vis.update_renderer()
        vis.poll_events(); vis.update_renderer()
        buf = np.asarray(vis.capture_screen_float_buffer(do_render=True))
        im = Image.fromarray((np.clip(buf, 0, 1) * 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 640, 32], fill=(20, 26, 34))
        d.text((10, 8), f"{{tag}} - {{lbl}}", fill=(245, 248, 255))
        tiles.append(im)
    grid = Image.new("RGB", (640 * 3, 500 * 2), (24, 28, 34))
    for i, im in enumerate(tiles):
        grid.paste(im, ((i % 3) * 640, (i // 3) * 500))
    grid.save(str(out_path))

render_grid(m_tex, "3D Lit Textured", lit_p)
render_grid(m_clay, "3D Clay Geometry", clay_p)
vis.destroy_window()
print("QA_TOPO_JSON:" + json.dumps(stats))
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(harness_root),
            capture_output=True,
            text=True,
            timeout=180,
        )
        stats: dict[str, Any] = {}
        for ln in (proc.stdout or "").splitlines():
            if ln.startswith("QA_TOPO_JSON:"):
                try:
                    stats = json.loads(ln[len("QA_TOPO_JSON:") :])
                except Exception:
                    pass
        if proc.returncode != 0 and log_cb:
            log_cb(f"[Auto-QA WARN] Render Lit/Clay failed: {(proc.stderr or proc.stdout)[-300:]}")
        return out_lit_png.is_file(), out_clay_png.is_file(), stats
    except Exception as exc:
        if log_cb:
            log_cb(f"[Auto-QA WARN] Render Lit/Clay error: {exc}")
        return False, False, {}


def collect_artifact_qa_context(output_dir: Path) -> dict[str, Any]:
    """Tier 1 (0-cost local) inspection of an output folder: metrics, files, QA images."""
    output_dir = Path(output_dir)
    report: dict[str, Any] = {}
    for candidate in (output_dir / "report.json", output_dir / "work" / "merge_texture_metrics.json"):
        if candidate.is_file():
            try:
                report = json.loads(candidate.read_text(encoding="utf-8"))
                break
            except Exception:
                pass

    align_metrics: dict[str, Any] = {}
    align_p = output_dir / "work" / "align_chunks_metrics.json"
    if align_p.is_file():
        try:
            align_metrics = json.loads(align_p.read_text(encoding="utf-8"))
        except Exception:
            pass

    all_objs = sorted(output_dir.glob("*.obj"))
    view_objs = [p for p in all_objs if p.stem.lower().endswith("_view")]
    master_objs = [p for p in all_objs if not p.stem.lower().endswith("_view")]
    glbs = sorted(output_dir.glob("*.glb"))

    qa_pngs = sorted(
        [
            p
            for p in output_dir.glob("*.png")
            if p.name.lower().startswith(("qa_strict_lit", "qa_6view", "qa_", "compare_"))
            and "clay" not in p.name.lower()
            and "ref_photos" not in p.name.lower()
        ],
        key=lambda p: (
            0 if "qa_strict_lit" in p.name.lower() else 1 if "qa_6view" in p.name.lower() else 2,
            -p.stat().st_mtime,
        ),
    )

    ious: list[float] = []
    for p in report.get("poses_alignment_and_registration", []):
        reg = p.get("registration", {}) or {}
        sil = reg.get("silhouette_audit", {})
        if isinstance(sil, dict) and sil.get("median_iou") is not None:
            ious.append(round(float(sil["median_iou"]), 4))
        elif reg.get("global_silhouette_iou") is not None:
            ious.append(round(float(reg["global_silhouette_iou"]), 4))
    if not ious:
        sil3 = report.get("stage3_registration", {}).get("silhouette_audit", {})
        if isinstance(sil3, dict) and sil3.get("median_iou") is not None:
            ious.append(round(float(sil3["median_iou"]), 4))

    verif = report.get("stage5_verification", {})
    stl_ref = report.get("stage1_stl_reference", {})
    faces = (
        stl_ref.get("face_count")
        or stl_ref.get("triangles")
        or report.get("master_model_faces")
        or report.get("final_model_faces")
        or 0
    )

    marker_res_vals = [
        float(m["residual_chunk_units"])
        for m in align_metrics.get("marker_world_residuals", [])
        if isinstance(m, dict) and m.get("residual_chunk_units") is not None
    ]

    return {
        "artifact_name": output_dir.name,
        "output_dir": str(output_dir),
        "artifact_type": report.get("artifact_type") or ("2chunk_metashape_merge" if "merged_chunk_label" in report else "unknown"),
        "pipeline_status": report.get("status", "DONE" if (master_objs or glbs) else "UNKNOWN"),
        "faces": int(faces),
        "master_obj": str(master_objs[0]) if master_objs else "",
        "master_obj_mb": round(master_objs[0].stat().st_size / (1024 * 1024), 2) if master_objs else 0.0,
        "view_obj": str(view_objs[0]) if view_objs else "",
        "has_view_obj": bool(view_objs),
        "glb_path": str(glbs[0]) if glbs else "",
        "glb_mb": round(glbs[0].stat().st_size / (1024 * 1024), 2) if glbs else 0.0,
        "has_glb": bool(glbs),
        "qa_images": [str(p) for p in qa_pngs[:2]],
        "median_ious": ious,
        "bbox_error_mm": verif.get("bbox_error_mm")
        or verif.get("max_bbox_error_mm")
        or (verif.get("verification") or {}).get("max_bbox_size_error_mm"),
        "marker_count": len(marker_res_vals),
        "marker_median_residual_units": round(sorted(marker_res_vals)[len(marker_res_vals) // 2], 5) if marker_res_vals else None,
        "total_elapsed_sec": report.get("total_elapsed_sec") or report.get("elapsed_seconds"),
    }


def build_qa_system_prompt(cfg: QAAgentConfig, has_clay: bool = False, has_ref_photos: bool = False) -> str:
    weights = cfg.normalized_weights()
    crit_lines = []
    for c in RUBRIC_CRITERIA_META:
        k = c["key"]
        w = weights.get(k, c["default_weight"])
        crit_lines.append(f"- `{k}` (trọng số {w}% — {c['label_vi']}): {c['desc_vi']}")
    criteria_block = "\n".join(crit_lines)
    custom_block = cfg.custom_rules.strip() or "(Không có quy tắc bổ sung)"

    evidence_note = (
        "Bằng chứng hình ảnh được gửi theo đúng thứ tự:\n"
        "- Ảnh 1: Render 3D có Texture & Ánh sáng chuẩn Windows 3D Viewer (6 góc nhìn: Top, Bottom, 4 cạnh mép).\n"
        + ("- Ảnh 2: Render 3D LƯỚI CLAY THUẦN (không texture) — DÙNG ẢNH NÀY ĐỂ SOI RỖ BỀ MẶT, GỢN BẬC THANG, BẬC KHỚP NỐI, MÀNG TAM GIÁC ĐEN, HẠT BỤI.\n" if has_clay else "")
        + ("- Ảnh cuối: ẢNH CHỤP GỐC THỰC TẾ của hiện vật trong studio — BẮT BUỘC ĐỐI CHIẾU 1-1 màu sắc, hoa văn/chữ thêu, phom dáng, viền ren/quai đeo giữa Model 3D và Ảnh Chụp Gốc!\n" if has_ref_photos else "- Lưu ý: Chưa có ảnh chụp gốc kèm theo, hãy ghi rõ hạn chế này khi đánh giá `photo_color_fidelity`.\n")
    )

    return (
        "Bạn là Giám khảo Kiểm định Chất lượng (QA) cực kỳ KHẮT KHE cho dự án số hóa 3D di sản/bảo tàng.\n"
        "TUYỆT ĐỐI KHÔNG CHẤM DỄ TÍNH HAY BƠM ĐIỂM! Mọi khuyết điểm nhìn thấy bằng mắt trên ảnh 3D Textured, ảnh Clay, hoặc sai lệch so với Ảnh Chụp Gốc ĐỀU PHẢI TRỪ ĐIỂM THẲNG TAY.\n\n"
        f"{evidence_note}\n"
        "THANG ĐIỂM CHUẨN CHO TỪNG TIÊU CHÍ (0.0 – 10.0):\n"
        "- 9.5 – 10.0: Xuất sắc chuẩn triển lãm bảo tàng, gần như không thể phân biệt lỗi bằng mắt thường.\n"
        "- 8.5 – 9.4: Rất tốt, đạt nghiệm thu, chỉ có 1-2 tiểu tiết rất nhỏ ở góc khuất.\n"
        "- 7.0 – 8.4: Khá nhưng CÒN LỖI NHÌN THẤY ĐƯỢC (bóng đen nhẹ, hơi gợn bề mặt, màu hơi lệch ảnh gốc, hoặc thiếu *_view.obj).\n"
        "- 5.0 – 6.9: KHÔNG ĐẠT — có lỗi rõ rệt (rỗ tổ ong, khớp nối 2 mặt bậc thang/dư thừa, bóng đen lớn, màng tam giác phẳng đen, chữ/hoa văn bị mờ hoặc lệch phom so với ảnh gốc).\n"
        "- < 5.0: Hỏng nặng (lật 180°, rách/biến dạng lớn, mất chi tiết nghiêm trọng).\n\n"
        f"6 TIÊU CHÍ BẮT BUỘC CHẤM ĐỘC LẬP:\n{criteria_block}\n\n"
        f"QUY TẮC KIỂM ĐỊNH BỔ SUNG CỦA XƯỞNG:\n{custom_block}\n\n"
        f"Ngưỡng nghiệm thu PASS: điểm tổng có trọng số >= {cfg.pass_score_threshold:.1f}/10 VÀ KHÔNG có lỗi severity='high'.\n"
        "Quy tắc chọn `recommended_action` (chọn ĐÚNG công cụ tự sửa mạnh nhất tương ứng với lỗi thực tế):\n"
        "- 'accept': đạt nghiệm thu.\n"
        "- 'run_delight': có bóng đen đậm/ám đen bàn chụp dưới mép/viền/đáy.\n"
        "- 'run_despill_fringe': có mảng loang màu phông xanh dương/xanh lá (chroma-key studio) bám ở viền mép (CHỈ chọn khi đối chiếu ảnh gốc thấy nền xanh, KHÔNG xóa màu chỉ thêu thật trên hiện vật!).\n"
        "- 'run_erode_and_retexture': có viền nền đen/xanh rộng bám dọc mép biên do `mask_erode_px` quá nhỏ -> tự tăng erode thêm +8px và chiếu lại texture sạch từ gốc ảnh.\n"
        "- 'run_retexture_high_sharpness': texture bị mờ nhòe, bóng ma (ghosting), hoặc lộ các ô vuông/gạch đường ghép UV trên bề mặt vải -> tự bật cấu hình siêu nét (PhotoConsistencyBased + chống lệch màu + UV blending sạch) và chiếu lại Stage 4.\n"
        "- 'run_close_holes': có lỗ thủng thật xuyên thủng mặt khối cứng (KHÔNG dùng cho vải mỏng/viền bèo hở tự nhiên).\n"
        "- 'run_view_obj_export': mô hình đẹp nhưng `has_view_obj` = false.\n"
        "- 'manual_check': lỗi hình học nặng không thể tự sửa bằng texture (rỗ lớn, khớp nối lệch/dư thừa, lật 180°, biến dạng phom so với ảnh gốc).\n\n"
        "CHỈ TRẢ VỀ ĐÚNG 1 OBJECT JSON HỢP LỆ theo schema:\n"
        "{\n"
        '  "status": "PASS" | "AUTO_FIX" | "MANUAL_REVIEW",\n'
        '  "score": 0.0..10.0,\n'
        '  "summary_vi": "Nhận xét thẳng thắn 2-3 câu về chất lượng thực tế của model 3D so với ảnh chụp gốc",\n'
        '  "vs_reference_photo_vi": "So sánh trực tiếp Model 3D với Ảnh Chụp Gốc (màu sắc, chữ/hoa văn, phom dáng, viền mép)",\n'
        '  "recommended_action": "accept" | "run_delight" | "run_despill_fringe" | "run_erode_and_retexture" | "run_retexture_high_sharpness" | "run_close_holes" | "run_view_obj_export" | "manual_check",\n'
        '  "criteria_scores": [\n'
        '    {"key": "geometry_smoothness|seam_and_form|photo_color_fidelity|lighting_and_mask|metric_accuracy|deliverables_ready", "score": 0.0..10.0, "note_vi": "Lý do chấm điểm dựa trên bằng chứng nhìn thấy"}\n'
        "  ],\n"
        '  "defects": [\n'
        '    {"code": "dark_shadow_pocket|chroma_bg_fringe|uv_grid_seams|texture_blur|seam_step|surface_pitting|flat_black_cap|floating_debris|flipped_180|texture_ghosting|color_mismatch_vs_photo|form_distortion_vs_photo|hole|missing_view_obj|other", "severity": "low|medium|high", "location": "Vị trí góc nhìn", "detail": "Mô tả cụ thể lỗi nhìn thấy"}\n'
        "  ]\n"
        "}"
    )


def _gemini_response_schema() -> dict[str, Any]:
    return {
        "type": "OBJECT",
        "properties": {
            "status": {"type": "STRING", "enum": ["PASS", "AUTO_FIX", "MANUAL_REVIEW"]},
            "score": {"type": "NUMBER"},
            "summary_vi": {"type": "STRING"},
            "vs_reference_photo_vi": {"type": "STRING"},
            "recommended_action": {
                "type": "STRING",
                "enum": [
                    "accept",
                    "run_delight",
                    "run_despill_fringe",
                    "run_erode_and_retexture",
                    "run_retexture_high_sharpness",
                    "run_close_holes",
                    "run_view_obj_export",
                    "manual_check",
                ],
            },
            "criteria_scores": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "key": {"type": "STRING"},
                        "score": {"type": "NUMBER"},
                        "note_vi": {"type": "STRING"},
                    },
                    "required": ["key", "score", "note_vi"],
                },
            },
            "defects": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "code": {"type": "STRING"},
                        "severity": {"type": "STRING", "enum": ["low", "medium", "high"]},
                        "location": {"type": "STRING"},
                        "detail": {"type": "STRING"},
                    },
                    "required": ["code", "severity", "location", "detail"],
                },
            },
        },
        "required": ["status", "score", "summary_vi", "vs_reference_photo_vi", "recommended_action", "criteria_scores", "defects"],
    }


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Vision model did not return valid JSON: {text[:300]}")


def _normalize_review_result(
    raw: dict[str, Any],
    cfg: QAAgentConfig,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    weights = cfg.normalized_weights()
    meta_by_key = {c["key"]: c for c in RUBRIC_CRITERIA_META}

    # Parse and normalize per-criterion breakdown
    raw_crit_map: dict[str, dict[str, Any]] = {}
    for item in raw.get("criteria_scores", []) or []:
        if isinstance(item, dict) and item.get("key"):
            k = str(item["key"]).strip()
            if k in meta_by_key:
                try:
                    sc = round(max(0.0, min(10.0, float(item.get("score", 0.0)))), 2)
                except Exception:
                    sc = 0.0
                raw_crit_map[k] = {
                    "key": k,
                    "label_vi": meta_by_key[k]["label_vi"],
                    "weight": weights[k],
                    "score": sc,
                    "note_vi": str(item.get("note_vi", "")).strip()[:280],
                }

    # Parse defects
    defects_out: list[dict[str, str]] = []
    for d in raw.get("defects", []) or []:
        if isinstance(d, dict):
            sev = str(d.get("severity", "low")).lower()
            if sev not in ("low", "medium", "high"):
                sev = "medium"
            defects_out.append(
                {
                    "code": str(d.get("code", "other"))[:64],
                    "severity": sev,
                    "location": str(d.get("location", "Tổng thể"))[:120],
                    "detail": str(d.get("detail", ""))[:320],
                }
            )
        elif isinstance(d, str) and d.strip():
            defects_out.append({"code": "other", "severity": "medium", "location": "Tổng thể", "detail": d.strip()[:320]})

    # Deterministic Tier-1 check for missing deliverables & noisy floating components
    if context is not None:
        if context.get("has_glb") and not context.get("has_view_obj"):
            if not any(d["code"] == "missing_view_obj" for d in defects_out):
                defects_out.append(
                    {
                        "code": "missing_view_obj",
                        "severity": "low",
                        "location": "File bàn giao",
                        "detail": "Thiếu bản *_view.obj xoay mượt 360° (có thể tự tạo ngay từ GLB).",
                    }
                )
            if "deliverables_ready" in raw_crit_map:
                raw_crit_map["deliverables_ready"]["score"] = min(raw_crit_map["deliverables_ready"]["score"], 7.5)

        topo = context.get("mesh_topology")
        if isinstance(topo, dict):
            comps = int(topo.get("connected_components", 1) or 1)
            if comps >= 10:
                if not any(d["code"] == "floating_debris" for d in defects_out):
                    defects_out.append(
                        {
                            "code": "floating_debris",
                            "severity": "medium",
                            "location": "Topology toàn lưới",
                            "detail": f"Lưới còn {comps} mảng tách rời/hạt bụi nổi (chưa lọc sạch 1 khối thống nhất).",
                        }
                    )
                if "geometry_smoothness" in raw_crit_map:
                    raw_crit_map["geometry_smoothness"]["score"] = min(raw_crit_map["geometry_smoothness"]["score"], 7.2)

    # Deterministic weighted score calculation (eliminates arbitrary LLM score inflation!)
    criteria_list: list[dict[str, Any]] = []
    weighted_sum = 0.0
    weight_total = 0.0
    for c in RUBRIC_CRITERIA_META:
        k = c["key"]
        if k in raw_crit_map:
            entry = raw_crit_map[k]
            criteria_list.append(entry)
            weighted_sum += entry["score"] * entry["weight"]
            weight_total += entry["weight"]

    if weight_total > 0:
        computed_score = weighted_sum / weight_total
    else:
        try:
            computed_score = max(0.0, min(10.0, float(raw.get("score", 0.0))))
        except Exception:
            computed_score = 0.0

    # Strict Anti-Inflation Hard Caps based on observed defect severities!
    high_cnt = sum(1 for d in defects_out if d["severity"] == "high")
    med_cnt = sum(1 for d in defects_out if d["severity"] == "medium")
    cap_reason = ""
    if high_cnt >= 2:
        if computed_score > 5.5:
            computed_score = 5.5
            cap_reason = f"Áp trần <= 5.5 do có {high_cnt} lỗi nghiêm trọng (high)."
    elif high_cnt == 1:
        if computed_score > 6.5:
            computed_score = 6.5
            cap_reason = "Áp trần <= 6.5 do có 1 lỗi nghiêm trọng (high)."
    elif med_cnt >= 3:
        if computed_score > 7.0:
            computed_score = 7.0
            cap_reason = f"Áp trần <= 7.0 do có {med_cnt} lỗi mức trung bình (medium)."
    elif med_cnt == 2:
        if computed_score > 7.6:
            computed_score = 7.6
            cap_reason = "Áp trần <= 7.6 do có 2 lỗi mức trung bình (medium)."
    elif med_cnt == 1:
        if computed_score > 8.5:
            computed_score = 8.5
            cap_reason = "Áp trần <= 8.5 do còn 1 lỗi mức trung bình (medium)."

    score = round(max(0.0, min(10.0, computed_score)), 2)

    action = str(raw.get("recommended_action", "manual_check")).strip().lower()
    if action not in ALLOWED_ACTIONS:
        action = "manual_check"

    status = str(raw.get("status", "MANUAL_REVIEW")).strip().upper()
    if status not in ALLOWED_STATUSES:
        status = "PASS" if (score >= cfg.pass_score_threshold and high_cnt == 0) else "MANUAL_REVIEW"

    # Enforce strict pass/fail gates
    auto_fixable_high_codes = {
        "dark_shadow_pocket",
        "chroma_bg_fringe",
        "uv_grid_seams",
        "texture_blur",
        "texture_ghosting",
        "flat_black_cap",
        "hole",
        "missing_view_obj",
    }
    if high_cnt > 0 or score < cfg.pass_score_threshold:
        if action in AUTO_FIX_ACTIONS and high_cnt == 0:
            status = "AUTO_FIX"
        elif action in AUTO_FIX_ACTIONS and all(
            d["code"] in auto_fixable_high_codes
            for d in defects_out
            if d["severity"] == "high"
        ):
            status = "AUTO_FIX"
        else:
            status = "MANUAL_REVIEW"
            if action == "accept":
                action = "manual_check"
    else:
        status = "PASS"
        if action == "manual_check":
            action = "accept"

    summary_vi = str(raw.get("summary_vi") or raw.get("summary") or "Đã hoàn tất kiểm định chất lượng 3D.").strip()
    vs_photo_vi = str(raw.get("vs_reference_photo_vi") or "").strip()

    return {
        "status": status,
        "score": score,
        "cap_applied": cap_reason,
        "summary_vi": summary_vi,
        "vs_reference_photo_vi": vs_photo_vi,
        "recommended_action": action,
        "criteria_scores": criteria_list,
        "defects": defects_out,
    }


def call_vision_reviewer(
    cfg: QAAgentConfig,
    context: dict[str, Any],
    image_paths: list[Path],
    image_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Call Gemini, Ollama, or OpenAI-compatible Vision API and return strict normalized verdict + usage."""
    t0 = time.perf_counter()
    labels = image_labels or [p.name for p in image_paths]
    has_clay = any("clay" in lb.lower() or "clay" in p.name.lower() for lb, p in zip(labels, image_paths))
    has_ref = any("ref" in lb.lower() or "gốc" in lb.lower() or "ref_photos" in p.name.lower() for lb, p in zip(labels, image_paths))

    sys_prompt = build_qa_system_prompt(cfg, has_clay=has_clay, has_ref_photos=has_ref)
    metrics_summary = {
        k: v
        for k, v in context.items()
        if k not in ("qa_images", "output_dir")
    }
    img_manifest = "\n".join([f"  - Ảnh {i + 1}: {lb}" for i, lb in enumerate(labels)])
    user_prompt = (
        f"Kiểm định khắt khe hiện vật 3D `{context['artifact_name']}` theo 6 tiêu chí quy chuẩn.\n"
        f"Danh sách ảnh bằng chứng đính kèm:\n{img_manifest}\n\n"
        f"Thông số kỹ thuật đo đạc:\n{json.dumps(metrics_summary, ensure_ascii=False, indent=2)}\n\n"
        "Hãy chấm điểm độc lập từng tiêu chí 0..10 (không chấm dễ tính), chỉ rõ sai khác giữa Model 3D và Ảnh Chụp Gốc (nếu có), "
        "và trả về đúng 1 object JSON hợp lệ."
    )

    encoded_images = [_encode_image_for_vlm(p) for p in image_paths if p.is_file()]
    if not encoded_images:
        raise RuntimeError("Không tìm thấy ảnh QA (.png) nào để gửi tới Vision Reviewer.")

    usage: dict[str, Any] = {}
    model_used = ""

    if cfg.provider == "gemini":
        key = cfg.effective_gemini_key()
        if not key:
            raise RuntimeError("Thiếu Gemini API Key. Hãy nhập Key trong tab Auto-QA Agent hoặc set GEMINI_API_KEY.")
        model_used = cfg.gemini_model
        parts: list[dict[str, Any]] = [{"text": user_prompt}]
        for mime, b64 in encoded_images:
            parts.append({"inline_data": {"mime_type": mime, "data": b64}})
        payload = {
            "system_instruction": {"parts": [{"text": sys_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
                "responseSchema": _gemini_response_schema(),
            },
        }
        try_models = [model_used]
        for fb in ("gemini-3.5-flash", "gemini-2.5-pro", "gemini-2.5-flash", "gemini-3.5-flash-lite"):
            if fb not in try_models:
                try_models.append(fb)
        resp = None
        last_exc: Exception | None = None
        for cand_model in try_models:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{urllib.parse.quote(cand_model)}:generateContent?key={urllib.parse.quote(key)}"
            )
            try:
                resp = _http_json(url, method="POST", payload=payload, timeout=cfg.timeout_sec)
                model_used = cand_model
                break
            except RuntimeError as exc:
                last_exc = exc
                if "HTTP 404" in str(exc) or "NOT_FOUND" in str(exc):
                    continue
                raise
        if resp is None:
            raise last_exc or RuntimeError("Gemini API call failed.")
        cands = resp.get("candidates", [])
        if not cands:
            raise RuntimeError(f"Gemini returned no candidates: {json.dumps(resp)[:400]}")
        text_parts = [p.get("text", "") for p in cands[0].get("content", {}).get("parts", []) if "text" in p]
        raw_text = "\n".join(text_parts).strip()
        um = resp.get("usageMetadata", {})
        if um:
            usage = {
                "prompt_tokens": um.get("promptTokenCount"),
                "output_tokens": um.get("candidatesTokenCount"),
                "total_tokens": um.get("totalTokenCount"),
            }

    elif cfg.provider == "ollama":
        model_used = cfg.ollama_model
        url = f"{cfg.ollama_url.rstrip('/')}/api/chat"
        payload = {
            "model": model_used,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": user_prompt,
                    "images": [b64 for _, b64 in encoded_images],
                },
            ],
        }
        resp = _http_json(url, method="POST", payload=payload, timeout=cfg.timeout_sec)
        raw_text = str(resp.get("message", {}).get("content", "")).strip()
        usage = {
            "prompt_tokens": resp.get("prompt_eval_count"),
            "output_tokens": resp.get("eval_count"),
            "local_free": True,
        }

    elif cfg.provider == "openai_compat":
        model_used = cfg.openai_model
        url = f"{cfg.openai_base_url.rstrip('/')}/chat/completions"
        headers = {}
        key = cfg.effective_openai_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        content_items: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for mime, b64 in encoded_images:
            content_items.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        payload = {
            "model": model_used,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": content_items},
            ],
        }
        resp = _http_json(url, method="POST", payload=payload, headers=headers, timeout=cfg.timeout_sec)
        choices = resp.get("choices", [])
        if not choices:
            raise RuntimeError(f"OpenAI-compatible API returned no choices: {json.dumps(resp)[:400]}")
        raw_text = str(choices[0].get("message", {}).get("content", "")).strip()
        if isinstance(resp.get("usage"), dict):
            usage = {
                "prompt_tokens": resp["usage"].get("prompt_tokens"),
                "output_tokens": resp["usage"].get("completion_tokens"),
                "total_tokens": resp["usage"].get("total_tokens"),
            }
    else:
        raise ValueError(f"Unsupported provider: {cfg.provider}")

    parsed = _extract_json_object(raw_text)
    verdict = _normalize_review_result(parsed, cfg, context=context)
    verdict["provider"] = cfg.provider
    verdict["model"] = model_used
    verdict["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    verdict["usage"] = usage
    verdict["images_reviewed"] = [str(p) for p in image_paths]
    verdict["image_labels"] = labels
    return verdict


def _prepare_evidence_images(
    output_dir: Path,
    ctx: dict[str, Any],
    cfg: QAAgentConfig,
    harness_root: Path,
    reference_photos_dir: str,
    log: Callable[[str], None],
    render_qa_cb: Callable[[Path, Path], bool] | None,
    force_rerender: bool = False,
) -> tuple[list[Path], list[str], dict[str, Any]]:
    """Assemble the 3-sheet visual evidence package: Lit 3D + Clay Geometry + Real Reference Photos."""
    evidence_paths: list[Path] = []
    evidence_labels: list[str] = []
    topo_stats: dict[str, Any] = {}

    lit_png = output_dir / "qa_strict_lit.png"
    clay_png = output_dir / "qa_strict_clay.png"

    # Prefer fresh lit + clay dual render directly from Master OBJ (or View OBJ) so lighting matches Windows 3D Viewer!
    src_obj = Path(ctx["master_obj"]) if ctx.get("master_obj") and Path(ctx["master_obj"]).is_file() else (
        Path(ctx["view_obj"]) if ctx.get("view_obj") and Path(ctx["view_obj"]).is_file() else None
    )

    if cfg.render_clay_evidence and src_obj is not None:
        need_render = force_rerender or (not lit_png.is_file()) or (not clay_png.is_file())
        if need_render:
            log(f"[Auto-QA] Đang render bộ ảnh đối chiếu chuẩn (3D Lit + Lưới Clay) từ {src_obj.name}...")
            ok_lit, ok_clay, topo_stats = render_strict_lit_and_clay_qa(src_obj, lit_png, clay_png, harness_root, log_cb=log)
            if topo_stats:
                ctx["mesh_topology"] = topo_stats
                log(
                    f"[Auto-QA] Topology: {topo_stats.get('triangles', 0):,} tris | "
                    f"components={topo_stats.get('connected_components')} | "
                    f"boundary_edges={topo_stats.get('boundary_edges')} | watertight={topo_stats.get('watertight')}"
                )
        if lit_png.is_file():
            evidence_paths.append(lit_png)
            evidence_labels.append("3D Textured Lit (6 góc có ánh sáng chuẩn Windows 3D Viewer)")
        if clay_png.is_file():
            evidence_paths.append(clay_png)
            evidence_labels.append("3D Clay Geometry (Lưới thuần không texture để soi rỗ, gợn, khớp nối)")

    # Fallback to existing QA PNG if lit render wasn't built
    if not evidence_paths:
        existing = [Path(p) for p in ctx.get("qa_images", []) if Path(p).is_file()]
        if not existing and src_obj is not None and render_qa_cb is not None:
            out_png = output_dir / f"qa_6view_{output_dir.name}.png"
            if render_qa_cb(src_obj, out_png) and out_png.is_file():
                existing = [out_png]
        if existing:
            evidence_paths.append(existing[0])
            evidence_labels.append(f"3D QA Render ({existing[0].name})")

    # Build Reference Real Studio Photos sheet for 1-to-1 comparison!
    if cfg.include_reference_photos:
        ref_sheet, used_photos = build_reference_photo_sheet(
            output_dir=output_dir,
            harness_root=harness_root,
            explicit_ref_dir=reference_photos_dir,
            max_photos=6,
        )
        if ref_sheet is not None and ref_sheet.is_file():
            evidence_paths.append(ref_sheet)
            evidence_labels.append(f"Ảnh chụp gốc thực tế ({len(used_photos)} ảnh đối chiếu)")
            ctx["reference_photos_matched"] = len(used_photos)
            log(f"[Auto-QA] Đã ghép {len(used_photos)} ảnh chụp gốc thực tế vào {ref_sheet.name} để đối chiếu 1-1.")
        else:
            ctx["reference_photos_matched"] = 0
            log("[Auto-QA] Không tự tìm thấy thư mục ảnh gốc trong testdata/ (có thể chọn thủ công trong tab Auto-QA).")

    return evidence_paths, evidence_labels, topo_stats


def review_artifact_folder(
    output_dir: Path,
    cfg: QAAgentConfig,
    log_cb: Callable[[str], None] | None = None,
    render_qa_cb: Callable[[Path, Path], bool] | None = None,
    auto_fix_cb: Callable[[str, dict[str, Any]], bool] | None = None,
    harness_root: Path | None = None,
    reference_photos_dir: str = "",
) -> dict[str, Any]:
    """Run full 3-tier strict Auto-QA Agent review (+ optional closed-loop Auto-Fix) on an output folder."""
    log = log_cb or (lambda msg: None)
    output_dir = Path(output_dir)
    root_dir = harness_root or output_dir.parent
    ctx = collect_artifact_qa_context(output_dir)

    evidence_paths, evidence_labels, _ = _prepare_evidence_images(
        output_dir=output_dir,
        ctx=ctx,
        cfg=cfg,
        harness_root=root_dir,
        reference_photos_dir=reference_photos_dir,
        log=log,
        render_qa_cb=render_qa_cb,
        force_rerender=False,
    )

    if not evidence_paths:
        raise RuntimeError(f"Không tìm thấy ảnh QA (.png) hoặc file .obj trong {output_dir}")

    rounds: list[dict[str, Any]] = []
    max_rounds = 1 + (cfg.max_fix_rounds if cfg.auto_fix else 0)
    attempted_actions: set[str] = set()

    final_verdict: dict[str, Any] = {}
    for round_idx in range(1, max_rounds + 1):
        mod_name = cfg.gemini_model if cfg.provider == "gemini" else cfg.ollama_model if cfg.provider == "ollama" else cfg.openai_model
        log(
            f"[Auto-QA] Vòng {round_idx}/{max_rounds} | {output_dir.name} | "
            f"Provider={cfg.provider} ({mod_name}) | {len(evidence_paths)} ảnh bằng chứng..."
        )
        verdict = call_vision_reviewer(cfg, ctx, evidence_paths, image_labels=evidence_labels)
        verdict["round"] = round_idx
        rounds.append(verdict)
        final_verdict = verdict

        cap_txt = f" [{verdict['cap_applied']}]" if verdict.get("cap_applied") else ""
        log(
            f"[Auto-QA] Kết quả vòng {round_idx}: {verdict['status']} | Điểm {verdict['score']}/10{cap_txt} | "
            f"Đề xuất: {verdict['recommended_action']} ({verdict['elapsed_sec']}s)"
        )
        if verdict.get("criteria_scores"):
            parts = [f"{c['key']}={c['score']}" for c in verdict["criteria_scores"]]
            log(f"[Auto-QA] Điểm 6 tiêu chí: {', '.join(parts)}")
        if verdict.get("vs_reference_photo_vi"):
            log(f"[Auto-QA] So với ảnh gốc: {verdict['vs_reference_photo_vi']}")
        log(f"[Auto-QA] Nhận xét: {verdict['summary_vi']}")

        action = verdict["recommended_action"]
        can_fix = (
            cfg.auto_fix
            and round_idx < max_rounds
            and verdict["status"] == "AUTO_FIX"
            and action in AUTO_FIX_ACTIONS
            and action not in attempted_actions
            and auto_fix_cb is not None
        )
        if not can_fix:
            break

        attempted_actions.add(action)
        log(f"[Auto-QA] Kích hoạt tự sửa vòng {round_idx}: `{action}`...")
        fixed_ok = auto_fix_cb(action, ctx)
        if not fixed_ok:
            log(f"[Auto-QA] Bước tự sửa `{action}` không hoàn tất -> chuyển MANUAL_REVIEW.")
            final_verdict["status"] = "MANUAL_REVIEW"
            break

        ctx = collect_artifact_qa_context(output_dir)
        evidence_paths, evidence_labels, _ = _prepare_evidence_images(
            output_dir=output_dir,
            ctx=ctx,
            cfg=cfg,
            harness_root=root_dir,
            reference_photos_dir=reference_photos_dir,
            log=log,
            render_qa_cb=render_qa_cb,
            force_rerender=(
                action
                in (
                    "run_delight",
                    "run_despill_fringe",
                    "run_erode_and_retexture",
                    "run_retexture_high_sharpness",
                    "run_close_holes",
                )
            ),
        )
        if not evidence_paths:
            break

    report_doc = {
        "artifact_name": output_dir.name,
        "output_dir": str(output_dir),
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "provider": final_verdict.get("provider", cfg.provider),
        "model": final_verdict.get("model", ""),
        "rubric_preset": cfg.rubric_preset,
        "status": final_verdict.get("status", "MANUAL_REVIEW"),
        "score": final_verdict.get("score", 0.0),
        "cap_applied": final_verdict.get("cap_applied", ""),
        "summary_vi": final_verdict.get("summary_vi", ""),
        "vs_reference_photo_vi": final_verdict.get("vs_reference_photo_vi", ""),
        "recommended_action": final_verdict.get("recommended_action", "manual_check"),
        "criteria_scores": final_verdict.get("criteria_scores", []),
        "defects": final_verdict.get("defects", []),
        "images_reviewed": final_verdict.get("images_reviewed", []),
        "image_labels": final_verdict.get("image_labels", []),
        "usage": final_verdict.get("usage", {}),
        "rounds_count": len(rounds),
        "rounds": rounds,
        "tier1_context": ctx,
    }
    out_json = output_dir / REVIEW_FILENAME
    out_json.write_text(json.dumps(report_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"[Auto-QA] Đã lưu báo cáo kiểm định tại {out_json.name}")
    return report_doc


def load_all_qa_reviews(harness_root: Path) -> list[dict[str, Any]]:
    reviews: list[dict[str, Any]] = []
    for d in sorted(harness_root.glob("output_*")):
        if not d.is_dir():
            continue
        p = d / REVIEW_FILENAME
        if p.is_file():
            try:
                reviews.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                pass
    reviews.sort(key=lambda r: r.get("reviewed_at", ""), reverse=True)
    return reviews
