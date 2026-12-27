"""Zero-shot photo recognition (SigLIP 2). Runs with a Python that has torch + transformers, not the harness one.

stdin : {"model": str, "sets": [[paths of one object], ...], "prompts": [str]}
stdout: last line = {"ok": true, "sets": [[mean image-text similarity per prompt] or null when its photos cannot be read, ...]}
        or {"ok": false, "reason": str}
Nothing is sent anywhere: the model is read from the local Hugging Face cache (HF_HUB_OFFLINE).
First use on a machine: <python> tools/recognize_runner.py --download
"""
from __future__ import annotations

import json
import os
import sys

DEFAULT_MODEL = "google/siglip2-so400m-patch14-384"


def _features(out):
    import torch

    t = out if torch.is_tensor(out) else out.pooler_output
    return torch.nn.functional.normalize(t.float(), dim=-1)


def run(req: dict) -> dict:
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    model = req.get("model") or DEFAULT_MODEL
    net = AutoModel.from_pretrained(model, dtype=dtype).to(dev).eval()
    proc = AutoProcessor.from_pretrained(model)
    text = proc(text=[t.lower() for t in req["prompts"]], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(dev)
    with torch.no_grad():
        t = _features(net.get_text_features(**text))
        sets = []
        for paths in req["sets"]:  # one object at a time: the model is loaded once, memory use stays flat
            images = []
            try:
                for p in paths:
                    im = Image.open(p).convert("RGB")
                    w, h = im.size
                    images += [im, im.crop((int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8)))]
            except OSError:
                images = []
            if not images:
                sets.append(None)
                continue
            px = {k: (v.to(dtype) if v.is_floating_point() else v).to(dev) for k, v in proc(images=images, return_tensors="pt").items()}
            sets.append([round(float(v), 5) for v in (_features(net.get_image_features(**px)) @ t.T).mean(0)])
    return {"ok": True, "sets": sets, "device": dev}


def main() -> int:
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    if "--download" in sys.argv:
        from huggingface_hub import snapshot_download

        print(snapshot_download(DEFAULT_MODEL, allow_patterns=["*.json", "*.safetensors", "*.model"]))
        return 0
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        res = run(json.load(sys.stdin))
    except Exception as exc:
        res = {"ok": False, "reason": f"{type(exc).__name__}: {str(exc)[:300]}"}
    print("\n" + json.dumps(res), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
