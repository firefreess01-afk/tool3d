"""Photo recognition: category ranking, mask advice, and clean failures (the model itself is never loaded here)."""
import json
import sys
from types import SimpleNamespace

from PIL import Image

from core import artifact_recognizer as ar
from core.artifact_presets import get_preset


def _photos(tmp_path, level=10):
    for d in ("matA", "matB"):
        (tmp_path / d).mkdir()
        for i in range(8):
            Image.new("RGB", (300, 200), (level,) * 3).save(tmp_path / d / f"{i}.jpg")
    return [tmp_path / "matA", tmp_path / "matB"]


def _runner(winner, gap):
    def run(cmd, input, **kw):
        req = json.loads(input)
        owners = [k for k, v in ar.LOOKS.items() for _ in v for _ in ar._TEMPLATES]
        assert len(req["images"]) == 6 and len(req["prompts"]) == len(owners)
        return SimpleNamespace(stdout="noise\n" + json.dumps({"ok": True, "scores": [0.1 + gap * (o == winner) for o in owners]}))
    return run


CFG = {"recognize": {"enabled": True, "python": sys.executable}}


def test_every_described_category_exists():
    assert all(get_preset(k) for k in ar.LOOKS)


def test_pillow_in_mata_matb_is_not_called_thin_cloth(tmp_path):
    r = ar.recognize(_photos(tmp_path), False, CFG, runner=_runner("pillow", 0.05))
    assert r["ok"] and r["sure"] and r["dark_table"]
    assert r["suggestions"][0]["preset"] == "pillow" and r["suggestions"][0]["mode"] == "photo-only-soft"
    assert len(r["suggestions"]) == 3 and json.dumps(r)  # goes out as JSON


def test_close_call_is_reported_as_unsure(tmp_path):
    r = ar.recognize(_photos(tmp_path, 240), True, CFG, runner=_runner("flat-2side", 0.005))
    assert r["ok"] and not r["sure"] and not r["dark_table"]
    assert r["suggestions"][0]["mask"]["model"] == "birefnet-general"  # table model fails on white turntables


def test_failures_give_a_reason(tmp_path):
    d = _photos(tmp_path)
    assert "tắt" in ar.recognize(d, False, {})["reason"]
    assert "Python" in ar.recognize(d, False, {"recognize": {"enabled": True, "python": "Z:/none.exe"}})["reason"]
    bad = lambda *a, **k: SimpleNamespace(stdout="Traceback")
    assert not ar.recognize(d, False, CFG, runner=bad)["ok"]
