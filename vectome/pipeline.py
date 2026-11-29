from __future__ import annotations

import io
import time
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image

from .adaptive_upscaler import AdaptiveUpscaler
from .color_analyzer import ColorAnalyzer
from .color_confidence import ColorConfidenceEngine
from .color_segmenter import ColorSegmenter
from .config import PipelineConfig, TracingMode
from .decision_engine import AdaptiveDecisionEngine
from .diagnostics import ProcessingStrategy, TraceDiagnostics, TraceResult
from .edge_analyzer import EdgeAnalyzer
from .gradient_fitter import GradientFitter
from .path_optimizer import PathOptimizer
from .quality_validator import TraceQualityValidator
from .shape_reconstructor import ShapeReconstructor
from .svg_optimizer import SVGOptimizer
from .svg_rasterizer import count_svg_stats


class VTracerPipeline:
    """Main VTracer V1 + Adaptive Color Intelligence & Clean Vector Reconstruction pipeline."""

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.color_analyzer = ColorAnalyzer(self.config)
        self.edge_analyzer = EdgeAnalyzer(self.config)
        self.confidence_engine = ColorConfidenceEngine(self.config)
        self.decision_engine = AdaptiveDecisionEngine(self.config)
        self.upscaler = AdaptiveUpscaler(self.config)
        self.segmenter = ColorSegmenter(self.config)
        self.gradient_fitter = GradientFitter(self.config)
        self.reconstructor = ShapeReconstructor(self.config)
        self.path_optimizer = PathOptimizer(self.config)
        self.svg_optimizer = SVGOptimizer(self.config)
        self.validator = TraceQualityValidator(self.config)

    @staticmethod
    def load_image_rgba(source: Union[str, bytes, np.ndarray, Image.Image]) -> np.ndarray:
        """Load file path, raw bytes, PIL Image, or ndarray into canonical (H, W, 4) uint8 RGBA."""
        if isinstance(source, np.ndarray):
            arr = source
            if arr.ndim == 2:
                rgb = np.stack([arr, arr, arr], axis=-1)
                alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
                return np.concatenate([rgb, alpha], axis=-1).astype(np.uint8)
            if arr.shape[2] == 3:
                alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
                return np.concatenate([arr, alpha], axis=-1).astype(np.uint8)
            return arr[:, :, :4].astype(np.uint8)

        if isinstance(source, Image.Image):
            return np.asarray(source.convert("RGBA"), dtype=np.uint8)

        if isinstance(source, (bytes, bytearray)):
            with Image.open(io.BytesIO(source)) as im:
                return np.asarray(im.convert("RGBA"), dtype=np.uint8)

        if isinstance(source, str):
            with Image.open(source) as im:
                return np.asarray(im.convert("RGBA"), dtype=np.uint8)

        raise TypeError(f"Unsupported image source type: {type(source)}")

    def trace(self, source: Union[str, bytes, np.ndarray, Image.Image]) -> TraceResult:
        """Vectorize an image with adaptive color confidence, multi-res upscaling, and validation."""
        t_start = time.perf_counter()
        timings: Dict[str, float] = {}
        warnings: list[str] = []

        orig_rgba = self.load_image_rgba(source)
        orig_h, orig_w = orig_rgba.shape[:2]

        # V1 legacy compatibility mode
        if self.config.mode == TracingMode.V1_LEGACY:
            return self._run_v1_legacy(orig_rgba, t_start)

        # Stage 1: Initial Color & Edge Analysis on authoritative original image
        t0 = time.perf_counter()
        color_res, clean_rgb, fg_mask, lab_img = self.color_analyzer.analyze(orig_rgba)
        color_res = self.confidence_engine.evaluate(color_res)
        edge_res = self.edge_analyzer.analyze(lab_img, fg_mask)
        timings["analysis_ms"] = (time.perf_counter() - t0) * 1000.0
        warnings.extend(color_res.warnings)

        # Stage 2: Decision Engine
        t0 = time.perf_counter()
        decision = self.decision_engine.decide(color_res, edge_res)
        timings["decision_ms"] = (time.perf_counter() - t0) * 1000.0
        if decision.memory_fallback_applied:
            warnings.append("Resource guard stepped down upscale factor to stay within memory budget")

        # Stage 3: Adaptive Upscaling (strictly <= 8x, deterministic, with graceful fallback)
        t0 = time.perf_counter()
        work_rgba = orig_rgba
        scale_used = 1
        upscale_method = "none"

        if decision.selected_upscale_factor > 1:
            try:
                up_res = self.upscaler.upscale(
                    image_rgba=orig_rgba,
                    scale_factor=decision.selected_upscale_factor,
                    orig_width=orig_w,
                    orig_height=orig_h,
                    compression_noise_score=color_res.compression_noise_score,
                    aa_pixel_fraction=color_res.aa_pixel_fraction,
                    already_scaled_by=1,
                )
                work_rgba = up_res.image_rgba
                scale_used = up_res.scale_factor
                upscale_method = up_res.method_used
                decision.upscale_method = upscale_method
                if up_res.memory_fallback_applied and "memory budget" not in " ".join(warnings):
                    warnings.append("Upscale factor reduced to fit working memory budget")
            except MemoryError as exc:
                warnings.append(f"Upscale fell back to 1x due to memory error: {exc}")
                work_rgba = orig_rgba
                scale_used = 1
                upscale_method = "fallback_1x"
        timings["upscale_ms"] = (time.perf_counter() - t0) * 1000.0

        # Stage 4: Confidence-guided, edge-aware, anti-aliasing-clean Color Segmentation
        t0 = time.perf_counter()
        seg_res = self.segmenter.segment(
            orig_rgba=orig_rgba,
            work_rgba=work_rgba,
            orig_analysis=color_res,
            decision=decision,
            scale_factor=scale_used,
        )
        timings["segmentation_ms"] = (time.perf_counter() - t0) * 1000.0

        # Stage 5: Topological Shape Reconstruction & Curve Fitting
        t0 = time.perf_counter()
        shapes = self.reconstructor.reconstruct(seg_res)
        shapes = self.path_optimizer.optimize(shapes)
        timings["reconstruction_ms"] = (time.perf_counter() - t0) * 1000.0

        # Stage 6: SVG Output Optimization
        t0 = time.perf_counter()
        debug_payload = None
        if self.config.include_debug_svg_metadata:
            debug_payload = {
                "mode": self.config.mode.value,
                "strategy": decision.strategy.value,
                "scale": scale_used,
                "color_conf": round(color_res.overall_color_confidence, 3),
                "edge_conf": round(edge_res.overall_edge_confidence, 3),
            }
        svg, path_count, cmd_count = self.svg_optimizer.render(
            shapes=shapes,
            width=orig_w,
            height=orig_h,
            debug_info=debug_payload,
        )
        timings["svg_emit_ms"] = (time.perf_counter() - t0) * 1000.0

        # Stage 7: Quality Validation against authoritative original image
        t0 = time.perf_counter()
        validation = None
        if self.config.enable_quality_validation:
            validation = self.validator.validate(
                orig_rgba=orig_rgba,
                svg=svg,
                detected_colors=len(seg_res.clusters),
            )
            warnings.extend(validation.issues)
        timings["validation_ms"] = (time.perf_counter() - t0) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        diag = TraceDiagnostics(
            original_resolution=(orig_w, orig_h),
            working_resolution=(work_rgba.shape[1], work_rgba.shape[0]),
            selected_upscale_factor=scale_used,
            upscale_method=upscale_method,
            strategy=decision.strategy.value,
            mode=self.config.mode.value,
            color_confidence=color_res.overall_color_confidence,
            edge_confidence=edge_res.overall_edge_confidence,
            detected_colors=len(seg_res.clusters),
            reconstructed_regions=len(shapes),
            generated_paths=path_count,
            total_svg_commands=cmd_count,
            aa_pixels_reassigned=seg_res.aa_pixels_reassigned,
            processing_duration_ms=total_ms,
            stage_timings_ms=timings,
            upscale_triggers=decision.upscale_triggers,
            validation=validation,
            warnings=warnings,
        )

        return TraceResult(
            svg=svg,
            diagnostics=diag,
            color_analysis=color_res,
            edge_analysis=edge_res,
            decision=decision,
        )

    def _run_v1_legacy(self, orig_rgba: np.ndarray, t_start: float) -> TraceResult:
        """Delegate to native VTracer V1 (visioncortex vtracer) while capturing diagnostics."""
        import vtracer

        h, w = orig_rgba.shape[:2]
        buf = io.BytesIO()
        Image.fromarray(orig_rgba).save(buf, format="PNG")
        png_bytes = buf.getvalue()

        svg = vtracer.convert_raw_image_to_svg(
            png_bytes,
            img_format="png",
            colormode=self.config.colormode,
            hierarchical=self.config.hierarchical,
            mode=self.config.v1_mode,
            filter_speckle=self.config.filter_speckle,
            color_precision=self.config.color_precision,
            layer_difference=self.config.layer_difference,
            corner_threshold=self.config.corner_threshold,
            length_threshold=self.config.length_threshold,
            max_iterations=self.config.max_iterations,
            splice_threshold=self.config.splice_threshold,
            path_precision=self.config.path_precision,
        )
        p_cnt, cmd_cnt, _, col_cnt = count_svg_stats(svg)
        validation = self.validator.validate(orig_rgba, svg, col_cnt) if self.config.enable_quality_validation else None
        total_ms = (time.perf_counter() - t_start) * 1000.0
        diag = TraceDiagnostics(
            original_resolution=(w, h),
            working_resolution=(w, h),
            selected_upscale_factor=1,
            upscale_method="none",
            strategy=ProcessingStrategy.V1_LEGACY.value,
            mode=TracingMode.V1_LEGACY.value,
            color_confidence=1.0,
            edge_confidence=1.0,
            detected_colors=col_cnt,
            reconstructed_regions=p_cnt,
            generated_paths=p_cnt,
            total_svg_commands=cmd_cnt,
            aa_pixels_reassigned=0,
            processing_duration_ms=total_ms,
            validation=validation,
        )
        return TraceResult(svg=svg, diagnostics=diag)
