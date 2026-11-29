from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

from .config import PipelineConfig, TracingMode
from .pipeline import VTracerPipeline


def _build_config_from_v1(
    colormode: str = "color",
    hierarchical: str = "stacked",
    mode: str = "spline",
    filter_speckle: int = 4,
    color_precision: int = 6,
    layer_difference: int = 16,
    corner_threshold: int = 60,
    length_threshold: float = 4.0,
    max_iterations: int = 10,
    splice_threshold: int = 45,
    path_precision: Optional[int] = 2,
    quality_mode: str = "clean_flat",
    enhanced: bool = True,
) -> PipelineConfig:
    """Translate classic VTracer V1 arguments into PipelineConfig while preserving V1 defaults."""
    if not enhanced or quality_mode == "v1_legacy":
        return PipelineConfig(
            mode=TracingMode.V1_LEGACY,
            colormode=colormode,
            hierarchical=hierarchical,
            v1_mode=mode,
            filter_speckle=filter_speckle,
            color_precision=color_precision,
            layer_difference=layer_difference,
            corner_threshold=corner_threshold,
            length_threshold=length_threshold,
            max_iterations=max_iterations,
            splice_threshold=splice_threshold,
            path_precision=path_precision if path_precision is not None else 2,
        )

    # Map V1 parameters smoothly onto enhanced adaptive config
    max_colors = 2 if colormode == "binary" else min(128, max(8, 2 ** min(7, color_precision)))
    cfg = PipelineConfig.for_mode(
        quality_mode,
        colormode=colormode,
        hierarchical=hierarchical,
        v1_mode=mode,
        filter_speckle=filter_speckle,
        min_region_size=max(2, filter_speckle),
        corner_threshold_deg=float(max(20, min(85, corner_threshold * 0.7))),
        path_precision=path_precision if path_precision is not None else 2,
        max_palette_colors=max_colors,
        enable_bezier_curves=(mode != "polygon"),
    )
    return cfg


def convert_image_to_svg_py(
    image_path: str,
    out_path: str,
    colormode: str = "color",
    hierarchical: str = "stacked",
    mode: str = "spline",
    filter_speckle: int = 4,
    color_precision: int = 6,
    layer_difference: int = 16,
    corner_threshold: int = 60,
    length_threshold: float = 4.0,
    max_iterations: int = 10,
    splice_threshold: int = 45,
    path_precision: Optional[int] = 2,
    quality_mode: str = "clean_flat",
    enhanced: bool = True,
) -> str:
    """Backward-compatible VTracer V1 file-to-SVG API (upgraded with enhanced pipeline by default)."""
    cfg = _build_config_from_v1(
        colormode=colormode,
        hierarchical=hierarchical,
        mode=mode,
        filter_speckle=filter_speckle,
        color_precision=color_precision,
        layer_difference=layer_difference,
        corner_threshold=corner_threshold,
        length_threshold=length_threshold,
        max_iterations=max_iterations,
        splice_threshold=splice_threshold,
        path_precision=path_precision,
        quality_mode=quality_mode,
        enhanced=enhanced,
    )
    res = VTracerPipeline(cfg).trace(image_path)
    Path(out_path).write_text(res.svg, encoding="utf-8")
    return res.svg


def convert_raw_image_to_svg(
    img_bytes: bytes,
    img_format: Optional[str] = None,
    colormode: str = "color",
    hierarchical: str = "stacked",
    mode: str = "spline",
    filter_speckle: int = 4,
    color_precision: int = 6,
    layer_difference: int = 16,
    corner_threshold: int = 60,
    length_threshold: float = 4.0,
    max_iterations: int = 10,
    splice_threshold: int = 45,
    path_precision: Optional[int] = 2,
    quality_mode: str = "clean_flat",
    enhanced: bool = True,
) -> str:
    """Backward-compatible VTracer V1 bytes-to-SVG API."""
    _ = img_format  # PIL detects format automatically from bytes
    cfg = _build_config_from_v1(
        colormode=colormode,
        hierarchical=hierarchical,
        mode=mode,
        filter_speckle=filter_speckle,
        color_precision=color_precision,
        layer_difference=layer_difference,
        corner_threshold=corner_threshold,
        length_threshold=length_threshold,
        max_iterations=max_iterations,
        splice_threshold=splice_threshold,
        path_precision=path_precision,
        quality_mode=quality_mode,
        enhanced=enhanced,
    )
    return VTracerPipeline(cfg).trace(bytes(img_bytes)).svg


def convert_pixels_to_svg(
    rgba_pixels: Union[List[Tuple[int, int, int, int]], np.ndarray],
    size: Tuple[int, int],
    colormode: str = "color",
    hierarchical: str = "stacked",
    mode: str = "spline",
    filter_speckle: int = 4,
    color_precision: int = 6,
    layer_difference: int = 16,
    corner_threshold: int = 60,
    length_threshold: float = 4.0,
    max_iterations: int = 10,
    splice_threshold: int = 45,
    path_precision: Optional[int] = 2,
    quality_mode: str = "clean_flat",
    enhanced: bool = True,
) -> str:
    """Backward-compatible VTracer V1 raw pixel buffer API."""
    w, h = size
    arr = np.asarray(rgba_pixels, dtype=np.uint8).reshape((h, w, 4))
    cfg = _build_config_from_v1(
        colormode=colormode,
        hierarchical=hierarchical,
        mode=mode,
        filter_speckle=filter_speckle,
        color_precision=color_precision,
        layer_difference=layer_difference,
        corner_threshold=corner_threshold,
        length_threshold=length_threshold,
        max_iterations=max_iterations,
        splice_threshold=splice_threshold,
        path_precision=path_precision,
        quality_mode=quality_mode,
        enhanced=enhanced,
    )
    return VTracerPipeline(cfg).trace(arr).svg
