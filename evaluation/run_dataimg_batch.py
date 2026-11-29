from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vectome import PipelineConfig, TracingMode, VTracerPipeline, rasterize_svg

DATA_DIR = ROOT / "Dataimg"
OUT_DIR = ROOT / "result fix"
PREVIEW_DIR = OUT_DIR / "previews"


def _process_one(img_path_str: str) -> Dict[str, Any]:
    img_path = Path(img_path_str)
    # Use calibrated default CLEAN_FLAT configuration (with Real-ESRGAN + human curve defaults)
    cfg = PipelineConfig.for_mode(TracingMode.CLEAN_FLAT)
    pipe = VTracerPipeline(cfg)
    orig_rgba = pipe.load_image_rgba(str(img_path))
    h, w = orig_rgba.shape[:2]

    result = pipe.trace(orig_rgba)
    svg_out = OUT_DIR / f"{img_path.stem}.svg"
    svg_out.write_text(result.svg, encoding="utf-8")

    # Render side-by-side comparison preview (512x512 | 512x512)
    rend_rgba = rasterize_svg(result.svg, width=w, height=h, supersample=2)
    orig_small = cv2.resize(orig_rgba[:, :, :3], (512, 512), interpolation=cv2.INTER_AREA)
    rend_small = cv2.resize(rend_rgba[:, :, :3], (512, 512), interpolation=cv2.INTER_AREA)
    sep = np.full((512, 6, 3), 220, dtype=np.uint8)
    compare = np.concatenate([orig_small, sep, rend_small], axis=1)
    Image.fromarray(compare).save(PREVIEW_DIR / f"{img_path.stem}_compare.png")

    d = result.diagnostics
    v = d.validation
    subpath_count = sum(
        len([s for s in m.split("Z") if s.strip()]) for m in re.findall(r'd="([^"]+)"', result.svg)
    )
    return {
        "file": img_path.name,
        "svg_file": svg_out.name,
        "resolution": [w, h],
        "scale_used": d.selected_upscale_factor,
        "strategy": d.strategy,
        "detected_colors": d.detected_colors,
        "generated_paths": d.generated_paths,
        "total_subpaths": subpath_count,
        "total_commands": d.total_svg_commands,
        "aa_reassigned": d.aa_pixels_reassigned,
        "ssim": round(v.ssim, 4) if v else None,
        "mean_delta_e": round(v.mean_delta_e, 3) if v else None,
        "p95_delta_e": round(v.p95_delta_e, 2) if v else None,
        "edge_f1": round(v.edge_f1, 4) if v else None,
        "region_preservation": round(v.region_preservation, 4) if v else None,
        "quality_score": round(v.overall_quality_score, 4) if v else None,
        "passed": v.passed if v else True,
        "duration_ms": round(d.processing_duration_ms, 1),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = sorted(str(p) for p in DATA_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not files:
        raise RuntimeError(f"No images found in {DATA_DIR}")

    print(f"Vectorizing {len(files)} images from {DATA_DIR} into {OUT_DIR} ...")
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for idx, row in enumerate(pool.map(_process_one, files), start=1):
            rows.append(row)
            print(
                f"[{idx:>2}/{len(files)}] {row['file'][:38]:<38} | col={row['detected_colors']:>2} | "
                f"subs={row['total_subpaths']:>4} | cmds={row['total_commands']:>5} | SSIM={row['ssim']:.3f} | "
                f"dE={row['mean_delta_e']:.2f} | EdgeF1={row['edge_f1']:.3f} | Qual={row['quality_score']:.3f} | {row['duration_ms']:.0f}ms"
            )

    n = len(rows)
    avg = {
        "total_images": n,
        "passed_count": sum(1 for r in rows if r["passed"]),
        "avg_colors": round(sum(r["detected_colors"] for r in rows) / n, 2),
        "avg_paths": round(sum(r["generated_paths"] for r in rows) / n, 2),
        "avg_subpaths": round(sum(r["total_subpaths"] for r in rows) / n, 1),
        "avg_commands": round(sum(r["total_commands"] for r in rows) / n, 1),
        "avg_ssim": round(sum(r["ssim"] for r in rows) / n, 4),
        "avg_mean_delta_e": round(sum(r["mean_delta_e"] for r in rows) / n, 3),
        "avg_edge_f1": round(sum(r["edge_f1"] for r in rows) / n, 4),
        "avg_region_preservation": round(sum(r["region_preservation"] for r in rows) / n, 4),
        "avg_quality_score": round(sum(r["quality_score"] for r in rows) / n, 4),
    }

    (OUT_DIR / "summary_report.json").write_text(
        json.dumps({"summary": avg, "images": rows}, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Vectome — `Dataimg` Batch Vectorization Results (`result fix`)",
        "",
        f"- **Total images processed**: {avg['total_images']}",
        f"- **Validation passed**: {avg['passed_count']} / {avg['total_images']}",
        f"- **Average SSIM**: {avg['avg_ssim']}",
        f"- **Average Mean CIEDE2000 ΔE**: {avg['avg_mean_delta_e']}",
        f"- **Average Edge F1**: {avg['avg_edge_f1']}",
        f"- **Average Region Preservation**: {avg['avg_region_preservation']}",
        f"- **Average Quality Score**: {avg['avg_quality_score']}",
        f"- **Average Colors / Paths / Subpaths / Commands**: {avg['avg_colors']} colors / {avg['avg_paths']} paths / {avg['avg_subpaths']} subpaths / {avg['avg_commands']} cmds",
        "",
        "| Image | Colors | Paths | Subpaths | Commands | SSIM | Mean ΔE | Edge F1 | Quality | Time (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| [{r['svg_file']}](./{r['svg_file']}) | {r['detected_colors']} | {r['generated_paths']} | "
            f"{r['total_subpaths']} | {r['total_commands']} | {r['ssim']:.3f} | {r['mean_delta_e']:.2f} | {r['edge_f1']:.3f} | "
            f"{r['quality_score']:.3f} | {r['duration_ms']:.0f} |"
        )
    (OUT_DIR / "summary_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\nSUMMARY:", json.dumps(avg, indent=2))


if __name__ == "__main__":
    main()
