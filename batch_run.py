"""CLI Industrial Batch Runner for stl-tex-harness.

Usage:
  # Dry-run scan & auto-classify all artifacts in a batch folder:
  python batch_run.py --root testdata --scan-only

  # Run full unattended sequential batch production:
  python batch_run.py --root testdata --out-root . --resume
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from core.batch_manager import run_batch_queue, scan_batch_root
from core.state import load_config


def main(argv: list[str] | None = None) -> int:
    harness_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        prog="batch_run",
        description="Industrial batch auto-classifier and sequential queue runner for stl-tex-harness.",
    )
    parser.add_argument("--root", required=True, type=Path, help="Parent folder containing artifact subfolders (e.g. testdata)")
    parser.add_argument("--out-root", type=Path, default=harness_root, help="Parent directory for output_<id> folders")
    parser.add_argument("--config", type=Path, default=harness_root / "config.yaml", help="Base config.yaml path")
    parser.add_argument("--only", nargs="+", default=None, help="Optional list of artifact IDs to run")
    parser.add_argument(
        "--engine",
        choices=["auto", "metashape", "realityscan"],
        default=None,
        help="Photogrammetry engine override for all batch items (auto | metashape | realityscan)",
    )
    parser.add_argument("--resume", action="store_true", help="Resume completed stages if output already exists")
    parser.add_argument("--scan-only", action="store_true", help="Only scan, auto-classify, and print production plan")
    parser.add_argument("--json", action="store_true", help="Output scan results as JSON")
    args = parser.parse_args(argv)

    scans = scan_batch_root(args.root, outputs_root=args.out_root)
    if args.only:
        wanted = {x.lower() for x in args.only}
        scans = [s for s in scans if s.artifact_id.lower() in wanted]

    if args.scan_only:
        if args.json:
            print(json.dumps([s.to_dict() for s in scans], indent=2, ensure_ascii=False))
        else:
            print(f"{'ARTIFACT':<14} {'VALID':<6} {'MODE':<16} {'FACES':>10} {'POSES':>5} {'PHOTOS':>6} {'ERODE':>5} {'STATUS':<8} REASON")
            print("-" * 115)
            for s in scans:
                print(
                    f"{s.artifact_id:<14} {'OK' if s.valid else 'ERR':<6} {s.recommended_mode:<16} "
                    f"{s.stl_faces:>10,} {len(s.poses):>5} {s.total_photos:>6} {s.recommended_erode_px:>4}px "
                    f"{s.existing_status:<8} {s.classification_reason}"
                )
        return 0

    valid_items = [{"scan": s} for s in scans if s.valid]
    if not valid_items:
        print("No valid artifacts found to process.", file=sys.stderr)
        return 1

    base_cfg = load_config(args.config)
    if args.engine:
        base_cfg.setdefault("photogrammetry", {})["engine"] = args.engine

    def _cb(ev: dict) -> None:
        if ev["event"] == "item_started":
            print(f"\n[{ev['index'] + 1}/{ev['total']}] >>> STARTING {ev['artifact_id']} ({ev['mode']})", flush=True)
        elif ev["event"] == "item_finished":
            r = ev["record"]
            print(
                f"[{ev['index'] + 1}/{ev['total']}] <<< {r['artifact_id']}: {r['status']} "
                f"in {r['elapsed_sec']:.1f}s -> {r['out_dir']}",
                flush=True,
            )

    records = run_batch_queue(
        items=valid_items,
        harness_root=harness_root,
        outputs_root=args.out_root,
        base_config=base_cfg,
        resume=args.resume,
        on_progress=_cb,
    )
    failed = sum(1 for r in records if r["status"] != "SUCCESS")
    print(f"\nBatch complete: {len(records) - failed}/{len(records)} succeeded. Summary saved to batch_summary.csv")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
