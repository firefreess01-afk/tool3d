"""CLI entrypoint for Stage 6: Post-Build Blender AI Feedback Fixer.

Examples:
    # Interactive 3D click + Vietnamese prompt to smooth fishing-line crease on handbag strap:
    python fix_feedback.py --obj output/tui_textured.obj --prompt "Làm mềm vết hằn dây cước bán kính 8mm" --out output_fixed

    # Remove auxiliary pins with explicit 3D points (headless):
    python fix_feedback.py --obj output/tranh_textured.obj --prompt "Xóa kim ghim cố định 5mm" --points "12.5,40.2,1.0" "-10.1,40.0,1.0" --out output_fixed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from core.feedback_fixer import run_feedback_fix
from core.state import load_config


def _parse_point_str(s: str) -> list[float]:
    parts = [float(x.strip()) for x in s.replace(";", ",").split(",") if x.strip()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"Point must have 3 coords 'x,y,z', got: {s}")
    return parts


def build_parser() -> argparse.ArgumentParser:
    default_cfg = Path(__file__).resolve().parent / "config.yaml"
    parser = argparse.ArgumentParser(
        prog="stl-tex-feedback",
        description="Post-build Blender 5.x + UV Inpainting feedback repair for finished textured OBJ models.",
    )
    parser.add_argument("--obj", required=True, type=Path, help="Finished textured .obj file to refine")
    parser.add_argument("--prompt", required=True, type=str, help="Natural language feedback (Vietnamese or English)")
    parser.add_argument("--out", required=True, type=Path, help="Output folder for repaired .obj / .glb / report")
    parser.add_argument("--config", type=Path, default=default_cfg, help="Path to config.yaml")
    parser.add_argument(
        "--points",
        nargs="+",
        type=_parse_point_str,
        default=None,
        help="Optional 3D target coords 'x,y,z' (if omitted, opens interactive 3D click window)",
    )
    parser.add_argument("--radius-mm", type=float, default=None, help="Override edit radius in mm")
    parser.add_argument("--stroke", action="store_true", help="Treat picked/given points as a continuous capsule stroke")
    parser.add_argument("--use-llm", action="store_true", help="Use Gemini (GEMINI_API_KEY) to parse complex prompts")
    parser.add_argument("--no-glb", action="store_true", help="Skip Draco+WebP GLB export")
    parser.add_argument("--no-draco", action="store_true", help="Export GLB without Draco compression")
    parser.add_argument("--no-preview", action="store_true", help="Skip Before/After close-up preview render")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)
    try:
        run_feedback_fix(
            input_obj=args.obj,
            prompt=args.prompt,
            out_dir=args.out,
            config=config,
            points_3d=args.points,
            stroke_mode=True if args.stroke else None,
            radius_override_mm=args.radius_mm,
            use_llm=args.use_llm,
            export_glb=not args.no_glb,
            draco_glb=not args.no_draco,
            render_preview=not args.no_preview,
        )
        return 0
    except KeyboardInterrupt:
        print("\nFeedback fix cancelled by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\n[ERROR] Feedback fix failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
