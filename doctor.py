"""Kiem tra suc khoe moi truong stl-tex-harness tren MAY HIEN TAI (khong sua gi).

    .venv\\Scripts\\python.exe doctor.py           # day du (~30-60 s: chay thu Metashape, Blender)
    .venv\\Scripts\\python.exe doctor.py --quick   # nhanh (~3 s: chi kiem tra file/thu vien)

Moi muc tra ve PASS / WARN / FAIL kem cach sua. Ma thoat 1 neu co FAIL.
Kiem tra MOI TRUONG (app, thu vien, license, model). Chat luong pipeline: xem bench_eval / pytest.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
RESULTS: list[tuple[str, str, str, str]] = []  # group, name, status, detail
NO_WINDOW = 0x08000000 if os.name == "nt" else 0


CHECKS: list[Callable[[bool], None]] = []  # in declaration order = report order


def check(group: str, name: str) -> Callable:
    """Register a check. The function may take `full: bool` (False with --quick)."""
    def deco(fn: Callable[..., tuple[str, str]]) -> Callable:
        takes_full = fn.__code__.co_argcount == 1

        def run(full: bool) -> None:
            try:
                status, detail = fn(full) if takes_full else fn()
            except Exception as exc:  # a broken check must not hide the others
                status, detail = FAIL, f"{type(exc).__name__}: {exc}"
            RESULTS.append((group, name, status, detail))
        CHECKS.append(run)
        return run
    return deco


def _run(cmd: list[str], timeout: int = 60, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, cwd=str(cwd) if cwd else None, creationflags=NO_WINDOW)


def _config() -> dict:
    from core.state import load_config
    return load_config(ROOT / "config.yaml")


# ------------------------------------------------------------------ [A] CHUNG
@check("A. Chung", "Duong dan project")
def c_path():
    p = str(ROOT)
    bad = [ch for ch in p if ord(ch) > 127]
    if bad:
        return WARN, f"{p} co ky tu co dau -> Metashape/Blender/CUDA de loi. Nen dat o C:\\stl-tex-harness"
    if " " in p:
        return WARN, f"{p} co dau cach. Nen dat o duong dan khong dau cach (vd C:\\stl-tex-harness)"
    return PASS, p


@check("A. Chung", "Git + dong bo")
def c_git():
    try:
        r = _run(["git", "-C", str(ROOT), "status", "--porcelain", "--branch"], timeout=15)
    except FileNotFoundError:
        return FAIL, "Chua cai Git -> 0.cai_dat_may_moi.bat buoc 1"
    if r.returncode != 0:
        return WARN, "Thu muc chua phai repo git (git clone thay vi chep tay)"
    lines = r.stdout.splitlines()
    head = lines[0] if lines else ""
    dirty = len(lines) - 1
    notes = []
    if "..." not in head:
        notes.append("chua co remote/upstream -> chua push duoc")
    if "behind" in head:
        notes.append("dang CU HON remote -> git pull")
    if "ahead" in head:
        notes.append("co commit chua push")
    if dirty:
        notes.append(f"{dirty} file chua commit")
    return (WARN if notes else PASS), (head.replace("## ", "") + (" | " + "; ".join(notes) if notes else ""))


@check("A. Chung", "Python harness (.venv)")
def c_python():
    v = sys.version_info
    in_venv = Path(sys.prefix).resolve() == (ROOT / ".venv").resolve()
    if (v.major, v.minor) != (3, 12):
        return WARN, f"Python {v.major}.{v.minor} (da kiem chung voi 3.12)"
    if not in_venv:
        return WARN, f"Dang chay bang {sys.executable}, khong phai .venv cua project"
    return PASS, f"Python {v.major}.{v.minor}.{v.micro}"


@check("A. Chung", "Thu vien khop requirements.lock.txt")
def c_lock():
    lock = ROOT / "requirements.lock.txt"
    if not lock.is_file():
        return WARN, "Chua co requirements.lock.txt"
    from importlib import metadata
    want = {}
    for line in lock.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "==" in line:
            n, ver = line.split("==", 1)
            want[n.lower().replace("_", "-")] = ver.split(";")[0].strip()
    have = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in metadata.distributions()}
    missing = [n for n in want if n not in have]
    diff = [f"{n} {have[n]}!={want[n]}" for n in want if n in have and have[n] != want[n]]
    if missing:
        return FAIL, f"Thieu {len(missing)} goi ({', '.join(missing[:5])}) -> 0.cai_dat_may_moi.bat buoc 4"
    if diff:
        return WARN, f"{len(diff)} goi khac phien ban: {', '.join(diff[:4])} -> pip install -r requirements.lock.txt"
    return PASS, f"{len(want)} goi dung phien ban"


@check("A. Chung", "Config (config.yaml + config.local.yaml)")
def c_config():
    cfg = _config()
    local = (ROOT / "config.local.yaml").is_file()
    import re
    raw = (ROOT / "config.yaml").read_text(encoding="utf-8")
    user_paths = re.findall(r'"[A-Za-z]:\\\\Users\\\\[^"]+"', raw)
    if user_paths:
        return WARN, f"config.yaml co duong dan rieng cua 1 may ({user_paths[0]}) -> chuyen sang config.local.yaml"
    return PASS, f"{len(cfg)} nhom thiet lap" + (" + config.local.yaml" if local else "")


# ------------------------------------------------------------------ [B] LUONG MASK
@check("B. Luong Mask", "Tool mask + .venv")
def c_mask_tool():
    from core.auto_mask import settings, tool_python
    s = settings(_config())
    if not s.get("enabled", True):
        return PASS, "auto_mask tat (enabled: false) - bo qua"
    py, tool_dir, why = tool_python(s)
    if why:
        return FAIL, why + " -> 0.cai_dat_may_moi.bat buoc 3"
    return PASS, str(tool_dir)


@check("B. Luong Mask", "rembg + GPU (onnxruntime)")
def c_mask_gpu():
    from core.auto_mask import settings, tool_python
    s = settings(_config())
    if not s.get("enabled", True):
        return PASS, "auto_mask tat - bo qua"
    py, tool_dir, why = tool_python(s)
    if why:
        return FAIL, "khong co tool mask (xem muc tren)"
    code = "import rembg, onnxruntime as o; print(','.join(o.get_available_providers()))"
    r = _run([str(py), "-c", code], timeout=90, cwd=tool_dir)
    if r.returncode != 0:
        return FAIL, (r.stderr.strip().splitlines() or ["import loi"])[-1] + " -> 0.cai_dat_may_moi.bat buoc 3"
    prov = r.stdout.strip()
    if s.get("use_gpu", True) and not any(p in prov for p in ("CUDAExecutionProvider", "DmlExecutionProvider")):
        return WARN, f"Chi co CPU ({prov}) -> mask cham. Chay: <tool>\\.venv\\Scripts\\python -m core.gpu_setup"
    return PASS, prov.replace("ExecutionProvider", "")


@check("B. Luong Mask", "Model mask cua harness")
def c_mask_model():
    from core.auto_mask import settings
    s = settings(_config())
    if not s.get("enabled", True):
        return PASS, "auto_mask tat - bo qua"
    model = str(s.get("model") or "birefnet-general")
    home = Path.home()
    # auto = general or table; the tool's "birefnet-table" runs on the birefnet-hrsod weights
    need = {"auto": ["birefnet-general", "birefnet-hrsod"], "birefnet-table": ["birefnet-hrsod"], "sam2-auto": ["birefnet-general"]}.get(model, [model])
    if all((home / ".rembg" / "models" / m).exists() or (home / ".u2net" / f"{m}.onnx").exists() for m in need):
        return PASS, f"{model} da tai san"
    return WARN, f"Chua co model {model} -> lan mask dau se tai ~1 GB giua chung. Chay SETUP buoc 3 de tai truoc"


# ------------------------------------------------------------------ [C] LUONG RENDER
@check("C. Luong Render", "Metashape Pro + license")
def c_metashape(full: bool):
    from core.system_info import find_metashape_info
    exe, ver = find_metashape_info(_config())
    if not exe:
        return FAIL, "Khong thay metashape.exe -> 0.cai_dat_may_moi.bat buoc 5"
    if not full:
        return PASS, f"{exe} {ver}".strip()
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "ms.json"
        script = Path(td) / "ms_probe.py"
        script.write_text(
            "import json, sys, Metashape\n"
            f"open(r'{out}', 'w').write(json.dumps({{'v': str(Metashape.app.version), 'act': bool(Metashape.app.activated)}}))\n"
            "sys.exit(0)\n", encoding="utf-8")
        try:
            _run([str(exe), "-r", str(script)], timeout=120)
        except subprocess.TimeoutExpired:
            return WARN, "Metashape khong tu thoat sau 120 s (kiem tra thu cong)"
        if not out.is_file():
            return FAIL, "Metashape khong chay duoc script Python"
        info = json.loads(out.read_text(encoding="utf-8"))
    if not info["act"]:
        return FAIL, f"Metashape {info['v']} CHUA KICH HOAT license -> Help > Activate Product"
    return PASS, f"Metashape {info['v']}, da kich hoat"


@check("C. Luong Render", "Blender")
def c_blender(full: bool):
    from core.system_info import find_blender_info
    exe, ver = find_blender_info(_config())
    if not exe:
        return FAIL, "Khong thay blender.exe -> 0.cai_dat_may_moi.bat buoc 7"
    if not full:
        return PASS, f"{exe} {ver}".strip()
    r = _run([str(exe), "--background", "--factory-startup", "--python-expr",
              "import bpy; print('BLV', bpy.app.version_string)"], timeout=120)
    line = next((l for l in r.stdout.splitlines() if l.startswith("BLV ")), "")
    if not line:
        return FAIL, "Blender khong chay duoc o che do nen (--background)"
    return PASS, f"Blender {line[4:]}"


@check("C. Luong Render", "CloudCompare")
def c_cloudcompare():
    from core.system_info import find_cloudcompare_info
    exe, ver = find_cloudcompare_info(_config())
    if not exe:
        backend = (_config().get("cloudcompare") or {}).get("icp_backend", "auto")
        if backend == "cloudcompare":
            return FAIL, "icp_backend=cloudcompare nhung khong thay CloudCompare -> SETUP buoc 6"
        return WARN, "Khong co CloudCompare -> ICP dung ban Python (cham hon)"
    return PASS, f"{exe} {ver}".strip()


# ------------------------------------------------------------------ [D] TUY CHON AI
@check("D. Tuy chon AI", "Vision QA provider")
def c_vlm():
    cfg_file = ROOT / ".qa_agent_config.json"  # tab Auto-QA luu provider + key o day
    qa: dict = {}
    if cfg_file.is_file():
        try:
            qa = json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:
            qa = {}
    provider = str(qa.get("provider", ""))
    if provider == "gemini" and str(qa.get("gemini_api_key") or "").strip():
        return PASS, f"gemini ({qa.get('gemini_model', '')}), key trong .qa_agent_config.json"
    if provider == "ollama":
        from core.system_info import detect_ollama
        o = detect_ollama()
        if not o.get("installed") and not o.get("exe"):
            return FAIL, "Auto-QA dung Ollama nhung chua cai -> SETUP buoc 8-9"
        if not o.get("running"):
            return WARN, "Ollama chua chay -> mo app Ollama hoac `ollama serve`"
        return PASS, "Ollama dang chay"
    env = (ROOT / ".env").read_text(encoding="utf-8") if (ROOT / ".env").is_file() else ""
    keys = [k for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY")
            if k + "=" in env and "your_" not in env.split(k + "=", 1)[1].split("\n", 1)[0]]
    if keys:
        return PASS, f"{provider or 'cloud'}: co {', '.join(keys)} trong .env"
    return WARN, "Chua co API key trong .env va khong dung Ollama -> Vision QA se tat"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="bo qua chay thu Metashape/Blender")
    ap.add_argument("--json", type=Path, help="ghi ket qua ra file JSON")
    args = ap.parse_args()
    full = not args.quick
    t0 = time.time()
    print(f"stl-tex-harness doctor ({'day du' if full else 'nhanh'}) - {ROOT}")
    group = ""
    for run in CHECKS:
        run(full)
        g, name, status, detail = RESULTS[-1]
        if g != group:
            print(f"\n[{g}]")
            group = g
        print(f"  {status:<4}  {name:<38} {detail}")
    n_fail = sum(1 for r in RESULTS if r[2] == FAIL)
    n_warn = sum(1 for r in RESULTS if r[2] == WARN)
    print(f"\nKet qua: {len(RESULTS) - n_fail - n_warn} PASS, {n_warn} WARN, {n_fail} FAIL ({time.time() - t0:.0f} s)")
    if args.json:
        args.json.write_text(json.dumps([dict(zip(("group", "name", "status", "detail"), r)) for r in RESULTS],
                                        ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
