# Vectome — VTracer V1 with Adaptive Color Intelligence & Clean Vector Reconstruction

Vectome upgrades the VTracer V1 raster-to-SVG workflow with perceptual CIE L\*a\*b\* / CIEDE2000 color confidence scoring, bounded multi-resolution adaptive upscaling (up to **8×** relative to original dimensions), anti-aliasing boundary reconstruction, topological gap-free contour extraction, corner-aware cubic Bézier fitting, and automated rasterization-based quality validation — while maintaining backward compatibility with VTracer V1 APIs.

## Key Capabilities

- **Adaptive Color Confidence Engine**: Analyzes RGB, HSV, LAB, local variation, anti-aliasing transitions, compression noise, and alpha boundaries; assigns per-cluster and palette-level confidence (`HIGH`, `MEDIUM`, `LOW`) and preserves small high-contrast intentional details.
- **Bounded Adaptive Upscaling (Max 8×)**: Triggers enlargement (`2×`, `3×`, `4×`, `6×`, `8×`) only when confidence/resolution analysis indicates it is needed; strictly enforces `scale <= 8×` relative to original dimensions with deterministic interpolation (`auto`, `lanczos`, `bicubic`, `edge_aware`, `nearest`), overshoot clamping, tiled execution for large images, and memory-budget fallback.
- **Anti-Aliasing & Edge-Aware Segmentation**: Resolves intermediate edge blend halos back to authoritative solid colors from the original image without inventing colors or turning flat artwork into gradients.
- **Clean Vector Reconstruction & SVG Optimization**: Topological crack-grid boundary tracing ensures zero gaps/overlaps between adjoining regions, preserves sharp corners, fits smooth cubic Béziers, and outputs clean editor-ready SVG (`viewBox`, `preserveAspectRatio`, `fill-rule="evenodd"`).
- **4 Quality Modes + V1 Legacy**: `clean_flat`, `precision`, `minimal`, `color_fidelity`, and `v1_legacy`.
- **Quality Validation**: Rasterizes generated SVGs and computes SSIM, mean/p95 CIEDE2000 $\Delta E$, Edge F1, Boundary IoU, Alpha IoU, region preservation, and path complexity.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[quality]"
```

Or install core runtime requirements:

```bash
.venv/bin/pip install -r requirements.txt
```

### Optional Real-ESRGAN Support

Vectome supports optional neural super-resolution pre-upscaling via [`xinntao/Real-ESRGAN`](https://github.com/xinntao/Real-ESRGAN) (`realesrgan-ncnn-vulkan`) for heavily compressed or low-resolution inputs. Model binaries/weights are excluded from git due to file size; to enable neural upscaling locally, place `realesrgan-ncnn-vulkan` and its `models/*.{bin,param}` weights under `models/realesrgan/`. If absent, Vectome deterministically falls back to classical edge-aware/Lanczos upscaling.

## Quick Start

### Python API

```python
from vectome import trace_image, TracingMode

result = trace_image("input.png", mode=TracingMode.CLEAN_FLAT)
with open("output.svg", "w", encoding="utf-8") as f:
    f.write(result.svg)

print(result.diagnostics.to_dict())
```

### VTracer V1 Backward-Compatible API

```python
from vectome import convert_image_to_svg_py, convert_raw_image_to_svg

convert_image_to_svg_py("input.png", "output.svg", colormode="color", mode="spline")
```

Pass `enhanced=False` or `quality_mode="v1_legacy"` to delegate directly to the native V1 `vtracer` engine.

### CLI

```bash
.venv/bin/python -m vectome.cli input.png -o output.svg --mode clean_flat --debug
```

### FastAPI Service

```bash
.venv/bin/uvicorn vectome.api:app --host 0.0.0.0 --port 8000
```

## Testing & Benchmark

```bash
.venv/bin/pytest -v
.venv/bin/python evaluation/evaluate_benchmark.py
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full architectural overview and [result fix/summary_report.md](result%20fix/summary_report.md) for the 41-image batch evaluation results.

## License & Upstream Attributions

Vectome is released under the **MIT License** ([`LICENSE`](LICENSE)).

- Inspired by and backward-compatible with [**VTracer (`visioncortex/vtracer`)**](https://github.com/visioncortex/vtracer) (MIT).
- Optional neural super-resolution powered by [**Real-ESRGAN (`xinntao/Real-ESRGAN`)**](https://github.com/xinntao/Real-ESRGAN) (BSD-3-Clause).
- Optional fast validation rasterizer powered by [**resvg-py**](https://github.com/baseplate-admin/resvg-py) (MIT) / [**resvg**](https://github.com/linebender/resvg) (Apache-2.0).

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the complete list of upstream libraries, forks, licenses, and algorithmic references.
