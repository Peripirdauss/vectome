from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .config import ALLOWED_UPSCALE_FACTORS, PipelineConfig, TracingMode, UpscaleStrategy
from .pipeline import VTracerPipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vectome",
        description="VTracer V1 with Adaptive Color Intelligence & Clean Vector Reconstruction",
    )
    p.add_argument("input", help="Input image path (PNG/JPEG/WebP)")
    p.add_argument("-o", "--output", help="Output SVG path (defaults to <input>.svg)")
    p.add_argument(
        "--mode",
        choices=[m.value for m in TracingMode],
        default=TracingMode.CLEAN_FLAT.value,
        help="Tracing quality mode",
    )
    p.add_argument("--no-upscale", action="store_true", help="Disable adaptive upscaling")
    p.add_argument(
        "--max-upscale",
        type=int,
        default=8,
        help="Maximum adaptive upscale factor (capped at 8)",
    )
    p.add_argument(
        "--forced-upscale",
        type=int,
        choices=[f for f in ALLOWED_UPSCALE_FACTORS],
        default=None,
        help="Force a specific upscale factor (1,2,3,4,6,8)",
    )
    p.add_argument(
        "--upscale-strategy",
        choices=[s.value for s in UpscaleStrategy],
        default=UpscaleStrategy.AUTO.value,
        help="Upscaling interpolation method",
    )
    p.add_argument("--debug", action="store_true", help="Print full diagnostics JSON to stderr")
    p.add_argument("--include-svg-metadata", action="store_true", help="Embed debug comment in SVG")
    p.add_argument("--no-validate", action="store_true", help="Skip rasterization quality validation")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Error: input file not found: {in_path}", file=sys.stderr)
        return 1

    out_path = Path(args.output) if args.output else in_path.with_suffix(".svg")

    cfg = PipelineConfig.for_mode(
        args.mode,
        adaptive_upscale_enabled=not args.no_upscale,
        max_upscale_factor=min(8, max(1, args.max_upscale)),
        forced_upscale_factor=args.forced_upscale,
        upscale_strategy=UpscaleStrategy(args.upscale_strategy),
        enable_quality_validation=not args.no_validate,
        debug=args.debug,
        include_debug_svg_metadata=args.include_svg_metadata,
    )

    result = VTracerPipeline(cfg).trace(str(in_path))
    out_path.write_text(result.svg, encoding="utf-8")

    if args.debug:
        print(json.dumps(result.diagnostics.to_dict(), indent=2), file=sys.stderr)
    else:
        d = result.diagnostics
        q = f"{d.validation.overall_quality_score:.3f}" if d.validation else "n/a"
        print(
            f"Saved {out_path} | mode={d.mode} strategy={d.strategy} scale={d.selected_upscale_factor}x "
            f"colors={d.detected_colors} paths={d.generated_paths} quality={q} time={d.processing_duration_ms:.1f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
