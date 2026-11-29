from __future__ import annotations

from typing import List

from .adaptive_upscaler import AdaptiveUpscaler
from .config import ALLOWED_UPSCALE_FACTORS, PipelineConfig, TracingMode
from .diagnostics import (
    ColorAnalysisResult,
    EdgeAnalysisResult,
    PipelineDecision,
    ProcessingStrategy,
)


class AdaptiveDecisionEngine:
    """Selects optimal tracing strategy and smallest sufficient upscale factor (<= 8x)."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.upscaler = AdaptiveUpscaler(config)

    def decide(
        self,
        color_analysis: ColorAnalysisResult,
        edge_analysis: EdgeAnalysisResult,
    ) -> PipelineDecision:
        if self.config.mode == TracingMode.V1_LEGACY:
            return PipelineDecision(
                strategy=ProcessingStrategy.V1_LEGACY,
                selected_upscale_factor=1,
                upscale_method="none",
                upscale_triggers=[],
                color_confidence=color_analysis.overall_color_confidence,
                edge_confidence=edge_analysis.overall_edge_confidence,
                conservative_color_merging=False,
                recommended_aa_cleanup=False,
                recommended_edge_refinement=False,
                notes=["Running in V1 legacy compatibility mode"],
            )

        c_conf = color_analysis.overall_color_confidence
        e_conf = edge_analysis.overall_edge_confidence
        w, h = color_analysis.width, color_analysis.height
        min_dim = min(w, h)

        triggers: List[str] = list(edge_analysis.triggers)
        if c_conf < self.config.color_confidence_medium:
            triggers.append("low_color_confidence")
        elif c_conf < self.config.color_confidence_high:
            triggers.append("moderate_color_uncertainty")

        if color_analysis.aa_pixel_fraction > 0.10:
            triggers.append("heavy_anti_aliasing")
        if color_analysis.dominant_separation_delta_e < 10.0 and len(color_analysis.clusters) > 2:
            triggers.append("subtle_color_separation")

        # Handle forced upscale factor (e.g. evaluation at 2x, 4x, 8x)
        if self.config.forced_upscale_factor is not None:
            safe_scale, mem_fb = self.upscaler.compute_safe_scale(w, h, self.config.forced_upscale_factor)
            strat = ProcessingStrategy.MULTI_RES_UPSCALE if safe_scale > 1 else ProcessingStrategy.ADAPTIVE
            return PipelineDecision(
                strategy=strat,
                selected_upscale_factor=safe_scale,
                upscale_method=self.config.upscale_strategy.value if safe_scale > 1 else "none",
                upscale_triggers=triggers + [f"forced_{self.config.forced_upscale_factor}x"],
                color_confidence=c_conf,
                edge_confidence=e_conf,
                conservative_color_merging=(c_conf < self.config.color_confidence_high),
                recommended_aa_cleanup=(color_analysis.aa_pixel_fraction > 0.03),
                recommended_edge_refinement=(e_conf < self.config.edge_confidence_high),
                memory_fallback_applied=mem_fb,
                notes=[f"Forced upscale factor {safe_scale}x applied"],
            )

        # Tier 1: High color & edge confidence and sufficient resolution -> Standard 1x tracing
        has_resolution_trigger = any(
            t in triggers
            for t in (
                "small_image_dimensions",
                "low_resolution_detailed_artwork",
                "thin_lines_or_strokes",
                "tiny_isolated_regions",
                "poor_edge_definition",
            )
        )
        needs_sr_clean = (
            self.config.adaptive_upscale_enabled
            and self.config.enable_neural_sr
            and self.upscaler.neural.is_available()
            and min_dim >= 128
            and (color_analysis.compression_noise_score >= 0.22 or color_analysis.aa_pixel_fraction >= 0.055)
        )
        if (
            c_conf >= self.config.color_confidence_high
            and e_conf >= self.config.edge_confidence_high
            and not has_resolution_trigger
            and not needs_sr_clean
        ):
            return PipelineDecision(
                strategy=ProcessingStrategy.STANDARD,
                selected_upscale_factor=1,
                upscale_method="none",
                upscale_triggers=[],
                color_confidence=c_conf,
                edge_confidence=e_conf,
                conservative_color_merging=False,
                recommended_aa_cleanup=(color_analysis.aa_pixel_fraction > 0.03),
                recommended_edge_refinement=False,
                notes=["High color & edge confidence; standard 1x tracing selected"],
            )

        # Tier 2: Medium confidence OR high-resolution artwork (>= 512px) with crisp edges -> Adaptive 1x
        # Do NOT upscale >= 512px images unnecessarily when edge_confidence is already high!
        if (
            (c_conf >= self.config.color_confidence_medium and e_conf >= self.config.edge_confidence_medium and min_dim >= 96)
            or (min_dim >= 512 and e_conf >= self.config.edge_confidence_medium)
        ) and not ("thin_lines_or_strokes" in triggers and min_dim < 180):
            # In Precision/Color Fidelity mode with AA or subtle features at modest resolution, allow 2x;
            # Also trigger 2x on dense anti-aliased artwork (>=256px) with high edge + AA density and low color confidence.
            requested = 1
            if (
                self.config.adaptive_upscale_enabled
                and self.config.mode in (TracingMode.PRECISION, TracingMode.COLOR_FIDELITY)
                and min_dim < 200
                and ("thin_lines_or_strokes" in triggers or "tiny_isolated_regions" in triggers)
            ):
                requested = 2
            elif (
                self.config.adaptive_upscale_enabled
                and self.config.mode in (TracingMode.CLEAN_FLAT, TracingMode.PRECISION, TracingMode.COLOR_FIDELITY)
                and min_dim >= 256
                and edge_analysis.strong_edge_fraction >= 0.125
                and color_analysis.aa_pixel_fraction >= 0.072
                and c_conf < self.config.color_confidence_medium
            ):
                requested = 2
            elif (
                self.config.adaptive_upscale_enabled
                and self.config.enable_neural_sr
                and self.upscaler.neural.is_available()
                and self.config.mode in (TracingMode.CLEAN_FLAT, TracingMode.PRECISION, TracingMode.COLOR_FIDELITY)
                and min_dim >= 128
                and (
                    color_analysis.compression_noise_score >= 0.14
                    or color_analysis.aa_pixel_fraction >= 0.040
                    or edge_analysis.edge_sharpness_score < 0.78
                )
            ):
                requested = 2

            safe_scale, mem_fb = (
                self.upscaler.compute_safe_scale(w, h, requested) if requested > 1 else (1, False)
            )
            return PipelineDecision(
                strategy=ProcessingStrategy.MULTI_RES_UPSCALE if safe_scale > 1 else ProcessingStrategy.ADAPTIVE,
                selected_upscale_factor=safe_scale,
                upscale_method=self.config.upscale_strategy.value if safe_scale > 1 else "none",
                upscale_triggers=triggers,
                color_confidence=c_conf,
                edge_confidence=e_conf,
                conservative_color_merging=(c_conf < self.config.color_confidence_high),
                recommended_aa_cleanup=True,
                recommended_edge_refinement=True,
                memory_fallback_applied=mem_fb,
                notes=["Adaptive segmentation and AA cleanup enabled at 1x"],
            )

        # Tier 3: Low confidence or resolution-starved artwork -> Adaptive Upscaling (smallest sufficient 2x-8x)
        if not self.config.adaptive_upscale_enabled:
            return PipelineDecision(
                strategy=ProcessingStrategy.ADAPTIVE,
                selected_upscale_factor=1,
                upscale_method="none",
                upscale_triggers=triggers,
                color_confidence=c_conf,
                edge_confidence=e_conf,
                conservative_color_merging=True,
                recommended_aa_cleanup=True,
                recommended_edge_refinement=True,
                notes=["Adaptive upscaling disabled; falling back to adaptive 1x"],
            )

        # Determine smallest sufficient enlargement factor in {2, 3, 4, 6, 8}
        requested_scale = self._select_smallest_sufficient_scale(
            w=w,
            h=h,
            c_conf=c_conf,
            e_conf=e_conf,
            edge_analysis=edge_analysis,
            color_analysis=color_analysis,
        )
        safe_scale, mem_fb = self.upscaler.compute_safe_scale(w, h, requested_scale)

        return PipelineDecision(
            strategy=ProcessingStrategy.MULTI_RES_UPSCALE if safe_scale > 1 else ProcessingStrategy.ADAPTIVE,
            selected_upscale_factor=safe_scale,
            upscale_method=self.config.upscale_strategy.value if safe_scale > 1 else "none",
            upscale_triggers=triggers,
            color_confidence=c_conf,
            edge_confidence=e_conf,
            conservative_color_merging=True,
            recommended_aa_cleanup=True,
            recommended_edge_refinement=True,
            memory_fallback_applied=mem_fb,
            notes=[f"Adaptive multi-resolution upscaling selected {safe_scale}x (requested {requested_scale}x)"],
        )

    def _select_smallest_sufficient_scale(
        self,
        w: int,
        h: int,
        c_conf: float,
        e_conf: float,
        edge_analysis: EdgeAnalysisResult,
        color_analysis: ColorAnalysisResult,
    ) -> int:
        """Choose the smallest factor in {2, 3, 4, 6, 8} needed to resolve thin lines / low res / fuzzy edges."""
        min_dim = min(w, h)
        # For crisp pixel-sharp icons (low AA, high edge sharpness), 2x-3x preserves pixel geometry
        # without introducing unnecessary spline drift; for soft/low-res AA art, target ~160-240px.
        is_crisp_pixel_art = (
            color_analysis.aa_pixel_fraction < 0.025 and edge_analysis.edge_sharpness_score >= 0.72
        )
        if is_crisp_pixel_art:
            target_min_dim = 96 if min_dim >= 36 else 128
        else:
            target_min_dim = 160
            if edge_analysis.thin_feature_density > 0.25 or edge_analysis.small_component_count >= 5:
                target_min_dim = 200
            if e_conf < 0.32 or c_conf < 0.35:
                target_min_dim = max(target_min_dim, 240)

        needed_ratio = target_min_dim / max(1, min_dim)

        if min_dim >= 200:
            return 2

        for factor in ALLOWED_UPSCALE_FACTORS:
            if factor == 1:
                continue
            if factor >= needed_ratio:
                return factor
        return 8
