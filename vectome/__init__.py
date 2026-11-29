from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np
from PIL import Image

from .config import ALLOWED_UPSCALE_FACTORS, HARD_MAX_UPSCALE_FACTOR, PipelineConfig, TracingMode, UpscaleStrategy
from .diagnostics import (
    ColorAnalysisResult,
    ColorClusterInfo,
    ConfidenceLevel,
    EdgeAnalysisResult,
    PipelineDecision,
    ProcessingStrategy,
    TraceDiagnostics,
    TraceResult,
    ValidationReport,
)
from .pipeline import VTracerPipeline
from .svg_rasterizer import count_svg_stats, rasterize_svg
from .v1_compat import convert_image_to_svg_py, convert_pixels_to_svg, convert_raw_image_to_svg


def trace_image(
    source: Union[str, bytes, np.ndarray, Image.Image],
    mode: Union[TracingMode, str] = TracingMode.CLEAN_FLAT,
    config: Optional[PipelineConfig] = None,
    **overrides: Any,
) -> TraceResult:
    """High-level convenience entrypoint to vectorize an image with the enhanced VTracer pipeline."""
    cfg = config if config is not None else PipelineConfig.for_mode(mode, **overrides)
    return VTracerPipeline(cfg).trace(source)


def trace_bytes(
    data: bytes,
    mode: Union[TracingMode, str] = TracingMode.CLEAN_FLAT,
    **overrides: Any,
) -> TraceResult:
    """Convenience entrypoint for raw image bytes."""
    return trace_image(data, mode=mode, **overrides)


__all__ = [
    "ALLOWED_UPSCALE_FACTORS",
    "HARD_MAX_UPSCALE_FACTOR",
    "PipelineConfig",
    "TracingMode",
    "UpscaleStrategy",
    "ColorAnalysisResult",
    "ColorClusterInfo",
    "ConfidenceLevel",
    "EdgeAnalysisResult",
    "PipelineDecision",
    "ProcessingStrategy",
    "TraceDiagnostics",
    "TraceResult",
    "ValidationReport",
    "VTracerPipeline",
    "trace_image",
    "trace_bytes",
    "convert_image_to_svg_py",
    "convert_raw_image_to_svg",
    "convert_pixels_to_svg",
    "rasterize_svg",
    "count_svg_stats",
]
