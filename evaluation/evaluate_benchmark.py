from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.dataset_generator import generate_evaluation_dataset
from vectome import PipelineConfig, TracingMode, VTracerPipeline


def run_benchmark() -> Dict[str, Any]:
    """Evaluate all 8 categories across V1 Legacy, Adaptive Enhanced, and 1x/2x/4x/8x scales."""
    dataset = generate_evaluation_dataset()
    configs = [
        ("v1_legacy", PipelineConfig.for_mode(TracingMode.V1_LEGACY)),
        ("adaptive_clean_flat", PipelineConfig.for_mode(TracingMode.CLEAN_FLAT)),
        ("adaptive_precision", PipelineConfig.for_mode(TracingMode.PRECISION)),
        ("forced_1x", PipelineConfig.for_mode(TracingMode.CLEAN_FLAT, adaptive_upscale_enabled=False)),
        ("forced_2x", PipelineConfig.for_mode(TracingMode.CLEAN_FLAT, forced_upscale_factor=2)),
        ("forced_4x", PipelineConfig.for_mode(TracingMode.CLEAN_FLAT, forced_upscale_factor=4)),
        ("forced_8x", PipelineConfig.for_mode(TracingMode.CLEAN_FLAT, forced_upscale_factor=8)),
    ]

    report: List[Dict[str, Any]] = []
    for sample in dataset:
        row: Dict[str, Any] = {
            "sample": sample.name,
            "category": sample.category,
            "resolution": list(sample.image_rgba.shape[:2][::-1]),
            "runs": {},
        }
        for label, cfg in configs:
            res = VTracerPipeline(cfg).trace(sample.image_rgba)
            d = res.diagnostics
            v = d.validation
            row["runs"][label] = {
                "scale_used": d.selected_upscale_factor,
                "strategy": d.strategy,
                "colors": d.detected_colors,
                "paths": d.generated_paths,
                "commands": d.total_svg_commands,
                "aa_reassigned": d.aa_pixels_reassigned,
                "quality_score": round(v.overall_quality_score, 4) if v else None,
                "ssim": round(v.ssim, 4) if v else None,
                "mean_delta_e": round(v.mean_delta_e, 3) if v else None,
                "edge_f1": round(v.edge_f1, 4) if v else None,
                "region_pres": round(v.region_preservation, 4) if v else None,
                "alpha_iou": round(v.alpha_iou, 4) if v else None,
                "duration_ms": round(d.processing_duration_ms, 1),
            }
        report.append(row)

    return {"samples": report}


def print_summary(data: Dict[str, Any]) -> None:
    print(f"{'Category / Sample':<42} | {'Config':<20} | {'Scale':>5} | {'Paths':>5} | {'Colors':>6} | {'SSIM':>6} | {'dE':>6} | {'EdgeF1':>6} | {'Qual':>6}")
    print("-" * 124)
    for item in data["samples"]:
        title = f"{item['category']}/{item['sample']}"[:42]
        for label in ("v1_legacy", "adaptive_clean_flat", "adaptive_precision", "forced_2x", "forced_4x", "forced_8x"):
            r = item["runs"][label]
            print(
                f"{title:<42} | {label:<20} | {r['scale_used']:>4}x | {r['paths']:>5} | {r['colors']:>6} | "
                f"{r['ssim']:>6.3f} | {r['mean_delta_e']:>6.2f} | {r['edge_f1']:>6.3f} | {r['quality_score']:>6.3f}"
            )
        print("-" * 124)


if __name__ == "__main__":
    out = run_benchmark()
    print_summary(out)
    out_file = ROOT / "evaluation" / "benchmark_results.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved detailed benchmark results to {out_file}")
