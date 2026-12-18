"""Optional Vision LLM (Gemini / OpenAI) Visual QA Agent with structured JSON output."""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
from typing import Any, Literal

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class QADecision(BaseModel):
    decision: Literal["PASS", "RETRY", "HITL"]
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    issues: list[str] = Field(default_factory=list)
    suggested_strategy: str | None = Field(default=None)
    reason: str = ""


REG_QA_PROMPT = """You are a Senior 3D Computer Vision QA Engineer inspecting a 6-view alignment overlay.
- RED (semi-transparent) mesh = Standard STL geometry.
- BLUE mesh = Metashape photogrammetry rough mesh.
Metrics: fitness={fitness:.4f}, rmse_ratio={rmse_ratio:.5f}.

Evaluate whether RED and BLUE overlap tightly in position, rotation, and scale across all 6 views.
Ignore minor background clutter/table surface on the BLUE mesh if the core object itself matches tightly.

Return ONLY valid JSON matching this exact schema:
{{
  "decision": "PASS" | "RETRY" | "HITL",
  "confidence": 0.0 to 1.0,
  "issues": ["flipped_180", "scale_mismatch", "shifted_edge", ...],
  "suggested_strategy": "increase_samples" | "pca_orientations" | "adjust_voxel_radius" | null,
  "reason": "concise explanation"
}}
"""

TEX_QA_PROMPT = """You are a Senior 3D Photogrammetry QA Engineer inspecting a 6-view render of a textured 3D model.
Check for:
- Large pitch-black inverted-normal patches
- Severe texture ghosting / double edges
- Texture misaligned / slipped off geometric edges

Return ONLY valid JSON matching this exact schema:
{
  "decision": "PASS" | "RETRY" | "HITL",
  "confidence": 0.0 to 1.0,
  "issues": ["black_patches", "ghosting", "misaligned_texture", ...],
  "suggested_strategy": null,
  "reason": "concise explanation"
}
"""


def _extract_json_block(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return json.loads(text)


def _call_gemini(
    image_b64: str, prompt: str, model: str, api_key: str, timeout: int
) -> dict[str, Any]:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        f"?key={api_key}"
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/png", "data": image_b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    body = resp.json()
    text = body["candidates"][0]["content"]["parts"][0]["text"]
    return _extract_json_block(text)


def _call_openai(
    image_b64: str, prompt: str, model: str, api_key: str, timeout: int
) -> dict[str, Any]:
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    },
                ],
            }
        ],
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    body = resp.json()
    text = body["choices"][0]["message"]["content"]
    return _extract_json_block(text)


def _run_vlm_request(
    image_path: Path,
    prompt: str,
    config: dict[str, Any],
    logger: logging.Logger | None = None,
) -> QADecision | None:
    load_dotenv()
    qa_cfg = config.get("qa", {})
    provider = str(qa_cfg.get("vlm_provider", "gemini")).lower()
    timeout = int(qa_cfg.get("vlm_timeout_seconds", 60))

    image_b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")

    try:
        if provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if not api_key or api_key.startswith("your_"):
                if logger:
                    logger.warning("GEMINI_API_KEY is not configured; skipping VLM QA.")
                return None
            model = str(qa_cfg.get("gemini_model", "gemini-2.5-flash"))
            raw = _call_gemini(image_b64, prompt, model=model, api_key=api_key, timeout=timeout)
        elif provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if not api_key or api_key.startswith("your_"):
                if logger:
                    logger.warning("OPENAI_API_KEY is not configured; skipping VLM QA.")
                return None
            model = str(qa_cfg.get("openai_model", "gpt-4o"))
            raw = _call_openai(image_b64, prompt, model=model, api_key=api_key, timeout=timeout)
        else:
            raise ValueError(f"Unsupported VLM provider: {provider}")

        decision = QADecision.model_validate(raw)
        if logger:
            logger.info(
                "VLM QA (%s) decision=%s (conf=%.2f) | issues=%s | reason=%s",
                provider,
                decision.decision,
                decision.confidence,
                decision.issues,
                decision.reason,
            )
        return decision
    except Exception as exc:
        if logger:
            logger.warning("VLM QA request failed (%s); falling back to numeric metrics.", exc)
        return None


def evaluate_registration_qa(
    grid_png_path: Path,
    fitness: float,
    rmse_ratio: float,
    config: dict[str, Any],
    logger: logging.Logger | None = None,
) -> QADecision | None:
    prompt = REG_QA_PROMPT.format(fitness=fitness, rmse_ratio=rmse_ratio)
    return _run_vlm_request(grid_png_path, prompt, config, logger=logger)


def evaluate_texture_qa(
    grid_png_path: Path,
    config: dict[str, Any],
    logger: logging.Logger | None = None,
) -> QADecision | None:
    return _run_vlm_request(grid_png_path, TEX_QA_PROMPT, config, logger=logger)
