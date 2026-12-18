"""Unit & HTTP integration tests for core.auto_qa_agent (strict 6-criterion rubric + photo comparison)."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from unittest import mock

from PIL import Image

import app_ui
from core.auto_qa_agent import (
    QAAgentConfig,
    REVIEW_FILENAME,
    _normalize_review_result,
    build_reference_photo_sheet,
    call_vision_reviewer,
    collect_artifact_qa_context,
    load_qa_config,
    review_artifact_folder,
    save_qa_config,
    test_provider_connection as check_provider_connection,
)


def _make_dummy_output_dir(root: Path, name: str = "output_demo_pillow") -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (640, 480), (210, 190, 185))
    img.save(d / "qa_6view_demo.png")
    (d / "demo_textured.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    (d / "demo_textured_view.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    (d / "demo_textured.glb").write_bytes(b"glTF" + b"\x00" * 64)
    (d / "report.json").write_text(
        json.dumps(
            {
                "status": "SUCCESS",
                "artifact_type": "soft-deformable",
                "total_elapsed_sec": 612.5,
                "stage1_stl_reference": {"face_count": 320000},
                "stage5_verification": {"bbox_error_mm": 0.002},
                "poses_alignment_and_registration": [
                    {"registration": {"silhouette_audit": {"median_iou": 0.9412}}}
                ],
            }
        ),
        encoding="utf-8",
    )
    return d


def test_qa_config_save_load_and_rubric_persistence(tmp_path: Path) -> None:
    saved = save_qa_config(
        tmp_path,
        {
            "provider": "gemini",
            "gemini_api_key": "AIzaSyTestSecretKey9876",
            "gemini_model": "gemini-3.5-flash",
            "auto_fix": True,
            "max_fix_rounds": 2,
            "pass_score_threshold": 8.5,
            "rubric_preset": "soft_2sided",
            "rubric_weights": {
                "geometry_smoothness": 30,
                "seam_and_form": 25,
                "photo_color_fidelity": 20,
                "lighting_and_mask": 10,
                "metric_accuracy": 5,
                "deliverables_ready": 10,
            },
            "custom_rules": "Soi thật kỹ viền ren hồng và chữ thêu.",
        },
    )
    assert saved.provider == "gemini"
    assert saved.rubric_preset == "soft_2sided"
    assert saved.rubric_weights["geometry_smoothness"] == 30

    loaded = load_qa_config(tmp_path)
    pub = loaded.to_public_dict()
    assert pub["has_gemini_key"] is True
    assert pub["gemini_key_hint"] == "AIza...9876"
    assert "AIzaSyTestSecretKey9876" not in json.dumps(pub)
    assert pub["custom_rules"] == "Soi thật kỹ viền ren hồng và chữ thêu."


def test_anti_inflation_weighted_score_and_hard_caps() -> None:
    cfg = QAAgentConfig(pass_score_threshold=8.2)

    # Even if an LLM hallucinates overall score=9.4 and status=PASS,
    # Python MUST compute exact weighted score AND enforce the HIGH defect cap (<= 6.5) & block PASS!
    inflated_raw = {
        "status": "PASS",
        "score": 9.4,
        "summary_vi": "Tổng thể khá đẹp nhưng bề mặt bị rỗ.",
        "vs_reference_photo_vi": "Màu gần giống ảnh gốc nhưng rỗ lưới mạnh.",
        "recommended_action": "accept",
        "criteria_scores": [
            {"key": "geometry_smoothness", "score": 5.0, "note_vi": "Bị rỗ nặng trên ảnh Clay"},
            {"key": "seam_and_form", "score": 7.0, "note_vi": "Mép hơi gợn"},
            {"key": "photo_color_fidelity", "score": 8.5, "note_vi": "Màu ổn"},
            {"key": "lighting_and_mask", "score": 8.0, "note_vi": "Ánh sáng ổn"},
            {"key": "metric_accuracy", "score": 9.0, "note_vi": "IoU tốt"},
            {"key": "deliverables_ready", "score": 10.0, "note_vi": "Đủ file"},
        ],
        "defects": [
            {"code": "surface_pitting", "severity": "high", "location": "Top +Z", "detail": "Rỗ tổ ong diện rộng"}
        ],
    }
    res = _normalize_review_result(inflated_raw, cfg)
    assert res["score"] <= 6.5
    assert res["status"] == "MANUAL_REVIEW"
    assert res["recommended_action"] == "manual_check"
    assert "6.5" in res["cap_applied"]


def test_reference_photo_discovery_and_contact_sheet(tmp_path: Path) -> None:
    out_dir = _make_dummy_output_dir(tmp_path, "output_2D2_ms_merge")
    # Simulate testdata/2D-2/mat-tren/jpg and mat-duoi/jpg
    top_dir = tmp_path / "testdata" / "2D-2" / "mat-tren" / "jpg"
    bot_dir = tmp_path / "testdata" / "2D-2" / "mat-duoi" / "jpg"
    mask_dir = tmp_path / "testdata" / "2D-2" / "mat-tren" / "mask"
    for d, col in ((top_dir, (240, 140, 160)), (bot_dir, (235, 230, 210)), (mask_dir, (0, 0, 0))):
        d.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            Image.new("RGB", (320, 240), col).save(d / f"img_{i:02d}.jpg")

    sheet_path, used = build_reference_photo_sheet(out_dir, tmp_path, max_photos=4)
    assert sheet_path is not None and sheet_path.is_file()
    assert len(used) == 4
    # Must never pick mask images as reference studio photos
    assert all("mask" not in p.lower() for p in used)


def test_gemini_vision_review_and_404_fallback(tmp_path: Path) -> None:
    out_dir = _make_dummy_output_dir(tmp_path)
    ctx = collect_artifact_qa_context(out_dir)

    fake_gemini_resp = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "status": "PASS",
                                    "score": 9.1,
                                    "summary_vi": "Khớp nối 2 mặt liền mạch, bề mặt mịn và chữ thêu 8K rõ nét.",
                                    "vs_reference_photo_vi": "Màu vải và đường thêu khớp sát ảnh chụp gốc.",
                                    "recommended_action": "accept",
                                    "criteria_scores": [
                                        {"key": "geometry_smoothness", "score": 9.0, "note_vi": "Lưới Clay mịn"},
                                        {"key": "seam_and_form", "score": 9.0, "note_vi": "Mép ren khớp đều"},
                                        {"key": "photo_color_fidelity", "score": 9.2, "note_vi": "Chuẩn màu gốc"},
                                        {"key": "lighting_and_mask", "score": 8.8, "note_vi": "Không bóng đen"},
                                        {"key": "metric_accuracy", "score": 9.4, "note_vi": "IoU 0.94"},
                                        {"key": "deliverables_ready", "score": 10.0, "note_vi": "Đủ GLB + View OBJ"},
                                    ],
                                    "defects": [],
                                }
                            )
                        }
                    ]
                }
            }
        ],
        "usageMetadata": {"promptTokenCount": 520, "candidatesTokenCount": 140, "totalTokenCount": 660},
    }

    cfg = QAAgentConfig(provider="gemini", gemini_api_key="AIzaFakeKey1234", gemini_model="gemini-2.5-flash")
    with mock.patch(
        "core.auto_qa_agent._http_json",
        side_effect=[RuntimeError("HTTP 404 NOT_FOUND"), fake_gemini_resp],
    ) as m_http:
        verdict = call_vision_reviewer(cfg, ctx, [Path(ctx["qa_images"][0])])
        assert m_http.call_count == 2
        assert verdict["model"] == "gemini-3.5-flash"
        assert verdict["status"] == "PASS"
        assert verdict["score"] == 9.15
        assert len(verdict["criteria_scores"]) == 6


def test_ollama_discovery_and_closed_loop_autofix(tmp_path: Path) -> None:
    out_dir = _make_dummy_output_dir(tmp_path, "output_2D2_test")
    cfg = QAAgentConfig(
        provider="ollama",
        ollama_url="http://127.0.0.1:11434",
        ollama_model="qwen2.5vl:7b",
        auto_fix=True,
        max_fix_rounds=1,
        pass_score_threshold=8.2,
        render_clay_evidence=False,
        include_reference_photos=False,
    )

    fake_tags = {"models": [{"name": "llama3.1:8b"}, {"name": "qwen2.5vl:7b"}, {"name": "gemma3:12b"}]}
    with mock.patch("core.auto_qa_agent._http_json", return_value=fake_tags):
        conn = check_provider_connection(cfg)
        assert conn["ok"] is True
        assert "qwen2.5vl:7b" in conn["vision_models"]

    round1_resp = {
        "message": {
            "content": json.dumps(
                {
                    "status": "AUTO_FIX",
                    "score": 7.0,
                    "summary_vi": "Có vùng bóng đen bàn chụp dưới mép bèo ren.",
                    "vs_reference_photo_vi": "Mép ren bị tối hơn ảnh gốc.",
                    "recommended_action": "run_delight",
                    "criteria_scores": [
                        {"key": "geometry_smoothness", "score": 8.5, "note_vi": "Ổn"},
                        {"key": "seam_and_form", "score": 8.5, "note_vi": "Ổn"},
                        {"key": "photo_color_fidelity", "score": 7.5, "note_vi": "Hơi tối mép"},
                        {"key": "lighting_and_mask", "score": 5.5, "note_vi": "Ám đen bàn chụp"},
                        {"key": "metric_accuracy", "score": 8.5, "note_vi": "Ổn"},
                        {"key": "deliverables_ready", "score": 10.0, "note_vi": "Đủ file"},
                    ],
                    "defects": [
                        {
                            "code": "dark_shadow_pocket",
                            "severity": "medium",
                            "location": "Side 3 (-X)",
                            "detail": "Vùng tối đậm dưới nếp ren",
                        }
                    ],
                }
            )
        },
        "prompt_eval_count": 300,
        "eval_count": 75,
    }
    round2_resp = {
        "message": {
            "content": json.dumps(
                {
                    "status": "PASS",
                    "score": 9.1,
                    "summary_vi": "Sau khi khử bóng đen, màu vải đồng đều và đạt chuẩn nghiệm thu.",
                    "vs_reference_photo_vi": "Sáng đều khớp ảnh chụp gốc.",
                    "recommended_action": "accept",
                    "criteria_scores": [
                        {"key": "geometry_smoothness", "score": 9.0, "note_vi": "Mịn"},
                        {"key": "seam_and_form", "score": 9.0, "note_vi": "Khớp đều"},
                        {"key": "photo_color_fidelity", "score": 9.0, "note_vi": "Chuẩn màu"},
                        {"key": "lighting_and_mask", "score": 9.0, "note_vi": "Đã sạch bóng đen"},
                        {"key": "metric_accuracy", "score": 9.0, "note_vi": "Tốt"},
                        {"key": "deliverables_ready", "score": 10.0, "note_vi": "Đủ file"},
                    ],
                    "defects": [],
                }
            )
        },
        "prompt_eval_count": 310,
        "eval_count": 64,
    }

    fix_calls: list[str] = []
    with mock.patch("core.auto_qa_agent._http_json", side_effect=[round1_resp, round2_resp]):
        report = review_artifact_folder(out_dir, cfg, auto_fix_cb=lambda a, c: (fix_calls.append(a) or True))

    assert fix_calls == ["run_delight"]
    assert report["rounds_count"] == 2
    assert report["status"] == "PASS"
    assert report["score"] == 9.1
    assert (out_dir / REVIEW_FILENAME).is_file()


def test_control_panel_qa_http_endpoints(tmp_path: Path) -> None:
    _make_dummy_output_dir(tmp_path, "output_http_demo")
    with mock.patch.object(app_ui, "HARNESS_ROOT", tmp_path):
        server = app_ui.create_server("127.0.0.1", 0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            # GET / returns UI containing our new Auto-QA tab & visual step progress bar
            html = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8")
            assert 'id="tab-qa"' in html
            assert "qaRubricPreset" in html
            assert "jobStepsGrid" in html
            assert "jobProgFill" in html

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/qa/config",
                data=json.dumps(
                    {
                        "provider": "gemini",
                        "gemini_api_key": "AIzaUnitTest123456",
                        "rubric_preset": "soft_2sided",
                        "custom_rules": "Kiểm tra thật kỹ mép vải.",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            res = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
            assert res["rubric_preset"] == "soft_2sided"
            assert res["custom_rules"] == "Kiểm tra thật kỹ mép vải."
            assert len(res["rubric_criteria_meta"]) == 6
        finally:
            server.shutdown()
            server.server_close()


def test_job_manager_visual_step_progress_and_log_sync() -> None:
    jm = app_ui.JobManager()
    jm.status = "running"
    jm.job_kind = "single"
    jm.init_steps(
        [
            ("prep", "1. Chuẩn bị"),
            ("align", "2. Align"),
            ("register", "3. Khớp 3D"),
            ("texture", "4. Texture 8K"),
            ("verify", "5. Xác minh"),
            ("post", "6. QA"),
        ]
    )
    jm.set_step("prep", "running", "Khởi tạo")
    s1 = jm.snapshot()
    assert 0 < s1["progress_pct"] < 30
    assert s1["steps"][0]["status"] == "running"

    # Log line from Metashape Texture stage must auto-complete prep/align/register and activate texture!
    jm.append_log("[MS] project-shared-uv -> buildTexture 8192")
    s2 = jm.snapshot()
    assert [x["status"] for x in s2["steps"][:4]] == ["done", "done", "done", "running"]
    assert s2["progress_pct"] > s1["progress_pct"]

    # Auto-QA multi-item queue progress check
    jm.job_kind = "auto_qa"
    jm.init_queue_items(["output_A", "output_B"])
    jm.init_steps([("tier1", "1. Chỉ số"), ("render", "2. Clay"), ("vision", "3. AI")])
    jm.queue_index = 1
    jm.update_queue_item(1, "running")
    jm.append_log("[Auto-QA] Vòng 1/1 | output_A | Provider=gemini (gemini-3.5-flash)...")
    s3 = jm.snapshot()
    assert s3["steps"][2]["status"] == "running"
    assert s3["queue_items"][0]["stage"] == "3. AI"

