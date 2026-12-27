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
        assert all(len(s) == 6 for s in req["sets"]) and len(req["prompts"]) == len(owners)
        run.calls += 1
        return SimpleNamespace(stdout="noise\n" + json.dumps({"ok": True, "sets": [[0.1 + gap * (o == winner) for o in owners] for _ in req["sets"]]}))
    run.calls = 0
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


def test_batch_loads_the_model_once_and_one_bad_object_spoils_only_itself(tmp_path):
    good, broken = tmp_path / "a", tmp_path / "b"
    good.mkdir(), broken.mkdir()
    dirs = _photos(good)
    (broken / "x.jpg").write_bytes(b"not a photo")
    run = _runner("thin-long", 0.05)
    r = ar.recognize_many([(dirs, False), ([broken], False), ([tmp_path / "none"], True), (dirs, True)], CFG, runner=run)
    assert [x["ok"] for x in r] == [True, False, False, True] and run.calls == 1
    assert r[0]["suggestions"][0]["mask"]["model"] == "sam2-auto"
    assert r[0]["suggestions"][0]["mode"] != r[3]["suggestions"][0]["mode"]


def test_failures_give_a_reason(tmp_path):
    d = _photos(tmp_path)
    assert "tắt" in ar.recognize(d, False, {})["reason"]
    assert "Python" in ar.recognize(d, False, {"recognize": {"enabled": True, "python": "Z:/none.exe"}})["reason"]
    bad = lambda *a, **k: SimpleNamespace(stdout="Traceback")
    assert not ar.recognize(d, False, CFG, runner=bad)["ok"]
