"""Headless runner for the external "Batch AI Background Remover v4.0" mask tool.

Runs with the TOOL's own Python (its .venv has rembg / onnxruntime-gpu / opencv, which the
harness .venv deliberately does not), not with the harness Python. Called by core/auto_mask.py:

    <tool>/.venv/Scripts/python.exe -I tools/auto_mask_runner.py --tool-dir <tool> \
        --input <photos_dir> --output <mask_parent> --mask-dirname <name> [--model birefnet-general]

Masks are written as <output>/<mask-dirname>/<photo stem>_mask.png (white = object), the same
files the tool's GUI makes in "Ảnh Đen Trắng" mode with its default settings. Already existing
masks are skipped (resume). Prints one JSON line `{"done":..,"total":..,"errors":..}` at the end;
exit code 0 = no error.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool-dir", required=True, type=Path)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--mask-dirname", default="mask")
    ap.add_argument("--model", default="birefnet-general")
    ap.add_argument("--erode-px", type=int, default=1)
    ap.add_argument("--no-sharp-edge", action="store_true")
    ap.add_argument("--no-skip-existing", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="do not use the GPU")
    args = ap.parse_args(argv)
    # Piped stdout on Windows defaults to cp1252 (and -I ignores PYTHONIOENCODING): the tool logs emoji + Vietnamese.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    tool_dir = args.tool_dir.resolve()
    # The tool's package is also called `core`: put the tool first so it wins over anything else.
    sys.path.insert(0, str(tool_dir))
    from core.processor import MODEL_MAP, BatchProcessor  # type: ignore  # noqa: E402

    display = next((k for k, v in MODEL_MAP.items() if v == args.model), None)
    if display is None:
        print(f"[auto-mask] unknown model '{args.model}'; known: {sorted(MODEL_MAP.values())}", flush=True)
        return 2

    result: dict[str, int] = {}
    finished = threading.Event()

    def on_log(msg: str, level: str = "info", *a, **kw) -> None:
        print(f"[auto-mask] {msg}", flush=True)

    def on_done(done: int, total: int, errors: int, *a, **kw) -> None:
        result.update(done=int(done), total=int(total), errors=int(errors))
        finished.set()

    proc = BatchProcessor(on_log=on_log, on_done=on_done)
    proc.start(
        input_folder=str(args.input.resolve()),
        output_folder=str(args.output.resolve()),
        model_display_name=display,
        skip_existing=not args.no_skip_existing,
        sharp_edge=not args.no_sharp_edge,
        erode_px=int(args.erode_px),
        output_mode="mask_bw",
        batch_mode="single_folder",
        mask_dirname=args.mask_dirname,
        write_report=False,
        prefer_gpu=not args.cpu,
    )
    thread = proc._thread
    try:
        while not finished.wait(1.0):
            if thread is not None and not thread.is_alive():
                break
    except KeyboardInterrupt:
        proc.stop()
        if thread is not None:
            thread.join()
        return 130
    if thread is not None:
        thread.join()
    if not result:
        result.update(done=0, total=0, errors=1)
    print(json.dumps(result), flush=True)
    return 0 if result.get("errors", 1) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
