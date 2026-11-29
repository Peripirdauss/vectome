# Vectome Architecture & Multi-Resolution Pipeline

## Pipeline Overview

```text
Original Image (RGBA)
    │
    ▼
[1] ColorAnalyzer + ColorConfidenceEngine + EdgeAnalyzer
    │  (RGB / HSV / CIE L*a*b*, CIEDE2000 separation, AA ratio, thin-line density)
    ▼
[2] AdaptiveDecisionEngine
    ├── High Confidence ──────────────────────► Standard 1× Tracing
    ├── Medium Confidence ────────────────────► Adaptive 1× (AA cleanup + conservative merge)
    └── Low Confidence / Low-Res / Thin Art ──► AdaptiveUpscaler (2×, 3×, 4×, 6×, or 8× max)
                                                       │
                                                       ▼
[3] ColorSegmenter + AntiAliasingDetector
    (Authoritative original colors + AA halo removal + detail-preserving speckle cleanup)
    │
    ▼
[4] ShapeReconstructor + PathOptimizer + SVGOptimizer
    (Topological crack-grid shared arcs + corner detection + Schneider cubic Béziers)
    │
    ▼
[5] TraceQualityValidator (2× supersampled SVG rasterization vs authoritative original)
```

## Module Map

| Module | Responsibility |
| :--- | :--- |
| [vectome/config.py](../vectome/config.py) | `TracingMode`, `UpscaleStrategy`, `PipelineConfig`, calibrated mode presets, hard `8×` cap |
| [vectome/color_utils.py](../vectome/color_utils.py) | Vectorized `srgb_to_lab`, `lab_to_srgb`, CIEDE2000 (`delta_e_cie2000`), alpha edge unpremultiplication |
| [vectome/color_analyzer.py](../vectome/color_analyzer.py) | Deterministic LAB density-peak + farthest-point clustering, local variation, AA & noise estimation |
| [vectome/edge_analyzer.py](../vectome/edge_analyzer.py) | LAB Scharr gradients, sharpness, contour continuity, thin-line & small-component triggers |
| [vectome/color_confidence.py](../vectome/color_confidence.py) | Per-cluster & palette confidence scoring; protects small high-contrast details |
| [vectome/adaptive_upscaler.py](../vectome/adaptive_upscaler.py) | Deterministic `2×–8×` upscaling with overshoot clamping, tiling, and memory-budget fallback |
| [vectome/decision_engine.py](../vectome/decision_engine.py) | Routes images to `STANDARD`, `ADAPTIVE`, or `MULTI_RES_UPSCALE` with smallest sufficient factor |
| [vectome/anti_aliasing.py](../vectome/anti_aliasing.py) | Collinear LAB halo cluster removal and 1px edge-blend snapping |
| [vectome/color_segmenter.py](../vectome/color_segmenter.py) | Conservative confidence-aware merging, detail-preserving speckle removal, original-color anchoring |
| [vectome/shape_reconstructor.py](../vectome/shape_reconstructor.py) | Crack-grid topological shared-arc extraction, corner detection, Schneider cubic Bézier fitting |
| [vectome/path_optimizer.py](../vectome/path_optimizer.py) | Flattens linear Béziers, merges collinear segments, drops degenerate clutter |
| [vectome/svg_optimizer.py](../vectome/svg_optimizer.py) | Clean `viewBox` SVG output with `H`/`V`/`L`/`C`/`Z`, compound holes (`evenodd`), optional debug metadata |
| [vectome/svg_rasterizer.py](../vectome/svg_rasterizer.py) | Self-contained 2× supersampled SVG rasterizer for quality validation |
| [vectome/quality_validator.py](../vectome/quality_validator.py) | Computes SSIM, CIEDE2000 $\Delta E$, Edge F1, Boundary IoU, Alpha IoU, region preservation |
| [vectome/pipeline.py](../vectome/pipeline.py) | End-to-end orchestrator (`VTracerPipeline`) with stage timings & graceful fallback |
| [vectome/v1_compat.py](../vectome/v1_compat.py) | VTracer V1 drop-in functions (`convert_image_to_svg_py`, `convert_raw_image_to_svg`, `convert_pixels_to_svg`) |

## Resource & Safety Guarantees

- **Strict 8× Cap**: `AdaptiveUpscaler.compute_safe_scale` tracks cumulative enlargement relative to original image dimensions and guarantees `total_scale <= 8` even across repeated calls.
- **Memory Budget Guard**: Estimates working buffer footprint (`max_working_pixels`, `max_memory_mb`) and steps down scale gracefully instead of crashing.
- **Authoritative Color Anchoring**: Final fill colors are always sampled via median RGB from the original raster image, preventing color hallucination from interpolation.
