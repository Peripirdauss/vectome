from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Dict, Optional, Tuple


class TracingMode(str, Enum):
    """Supported tracing quality modes."""

    CLEAN_FLAT = "clean_flat"
    PRECISION = "precision"
    MINIMAL = "minimal"
    COLOR_FIDELITY = "color_fidelity"
    V1_LEGACY = "v1_legacy"


class UpscaleStrategy(str, Enum):
    """Deterministic interpolation strategies for adaptive enlargement."""

    AUTO = "auto"
    LANCZOS = "lanczos"
    BICUBIC = "bicubic"
    EDGE_AWARE = "edge_aware"
    NEAREST = "nearest"
    NEURAL_SR = "neural_sr"


ALLOWED_UPSCALE_FACTORS: Tuple[int, ...] = (1, 2, 3, 4, 6, 8)
HARD_MAX_UPSCALE_FACTOR: int = 8


@dataclass
class PipelineConfig:
    """Configuration for the enhanced VTracer V1 vectorization pipeline."""

    # Quality mode
    mode: TracingMode = TracingMode.CLEAN_FLAT

    # Adaptive upscaling (strictly capped at 8x)
    adaptive_upscale_enabled: bool = True
    max_upscale_factor: int = 8
    forced_upscale_factor: Optional[int] = None
    upscale_strategy: UpscaleStrategy = UpscaleStrategy.AUTO
    enable_neural_sr: bool = True
    neural_sr_model: str = "realesr-animevideov3"

    # Confidence thresholds (calibrated for [0, 1] confidence scores)
    color_confidence_high: float = 0.78
    color_confidence_medium: float = 0.52
    edge_confidence_high: float = 0.74
    edge_confidence_medium: float = 0.48

    # Color analysis & segmentation
    color_clustering_sensitivity: float = 0.62  # [0, 1], higher keeps more clusters
    color_merge_tolerance: float = 7.5  # Delta E 2000 merge threshold for confident flat colors
    low_confidence_merge_factor: float = 0.45  # Conservative multiplier when confidence is low
    max_palette_colors: int = 48
    min_region_size: int = 6  # Minimum pixels at original scale for low-contrast speckles
    preserve_high_contrast_min_pixels: int = 2  # Never drop crisp small details >= 2px
    noise_filtering_strength: float = 0.35  # [0, 1]
    anti_aliasing_sensitivity: float = 0.60  # [0, 1]
    edge_refinement_strength: float = 0.60  # [0, 1]
    alpha_threshold: int = 16  # Pixels below this alpha are transparent background
    preserve_intentional_gradients: bool = True

    # Geometry reconstruction & curve fitting
    path_simplification_tolerance: float = 1.1  # Base px tolerance in original coords
    curve_fitting_tolerance: float = 1.0  # Max cubic Bezier fitting error in original px
    corner_threshold_deg: float = 42.0  # Turning angle above which vertex is a sharp corner
    min_path_area: float = 1.5  # Minimum SVG path area in original px^2
    snap_shared_boundaries: bool = True
    enable_bezier_curves: bool = True
    path_precision: int = 2

    # SVG optimization
    group_by_color: bool = False
    use_shared_defs: bool = True
    fill_rule: str = "evenodd"
    optimize_svg: bool = True

    # Quality control & resource management
    enable_quality_validation: bool = True
    max_working_pixels: int = 24_000_000  # ~24 MP budget to prevent OOM at 8x
    max_memory_mb: int = 512
    tile_threshold_pixels: int = 8_000_000

    # Determinism & debugging
    deterministic_seed: int = 42
    debug: bool = False
    include_debug_svg_metadata: bool = False

    # V1 backward compatibility fields
    colormode: str = "color"  # "color" or "binary"
    hierarchical: str = "stacked"  # "stacked" or "cutout"
    v1_mode: str = "spline"  # "spline", "polygon", "none"
    filter_speckle: int = 4
    color_precision: int = 6
    layer_difference: int = 16
    corner_threshold: int = 60
    length_threshold: float = 4.0
    max_iterations: int = 10
    splice_threshold: int = 45

    def __post_init__(self) -> None:
        if isinstance(self.mode, str):
            self.mode = TracingMode(self.mode)
        if isinstance(self.upscale_strategy, str):
            self.upscale_strategy = UpscaleStrategy(self.upscale_strategy)
        if self.max_upscale_factor > HARD_MAX_UPSCALE_FACTOR:
            self.max_upscale_factor = HARD_MAX_UPSCALE_FACTOR
        if self.max_upscale_factor < 1:
            self.max_upscale_factor = 1
        if self.forced_upscale_factor is not None:
            if self.forced_upscale_factor > HARD_MAX_UPSCALE_FACTOR:
                raise ValueError(
                    f"forced_upscale_factor={self.forced_upscale_factor} exceeds hard cap of {HARD_MAX_UPSCALE_FACTOR}x"
                )
            if self.forced_upscale_factor not in ALLOWED_UPSCALE_FACTORS:
                raise ValueError(
                    f"forced_upscale_factor={self.forced_upscale_factor} must be one of {ALLOWED_UPSCALE_FACTORS}"
                )

    @classmethod
    def for_mode(cls, mode: TracingMode | str, **overrides: Any) -> "PipelineConfig":
        """Create a calibrated config for a given TracingMode with optional overrides."""
        m = TracingMode(mode) if isinstance(mode, str) else mode
        presets: Dict[TracingMode, Dict[str, Any]] = {
            TracingMode.CLEAN_FLAT: {
                "color_clustering_sensitivity": 0.62,
                "color_merge_tolerance": 7.5,
                "min_region_size": 6,
                "noise_filtering_strength": 0.35,
                "anti_aliasing_sensitivity": 0.65,
                "path_simplification_tolerance": 1.10,
                "curve_fitting_tolerance": 1.00,
                "corner_threshold_deg": 42.0,
                "min_path_area": 1.5,
                "max_palette_colors": 48,
            },
            TracingMode.PRECISION: {
                "color_clustering_sensitivity": 0.75,
                "color_merge_tolerance": 5.5,
                "min_region_size": 3,
                "preserve_high_contrast_min_pixels": 1,
                "noise_filtering_strength": 0.18,
                "anti_aliasing_sensitivity": 0.60,
                "edge_refinement_strength": 0.75,
                "path_simplification_tolerance": 0.55,
                "curve_fitting_tolerance": 0.50,
                "corner_threshold_deg": 34.0,
                "min_path_area": 0.5,
                "max_palette_colors": 96,
            },
            TracingMode.MINIMAL: {
                "color_clustering_sensitivity": 0.35,
                "color_merge_tolerance": 13.0,
                "min_region_size": 14,
                "noise_filtering_strength": 0.55,
                "anti_aliasing_sensitivity": 0.72,
                "path_simplification_tolerance": 1.75,
                "curve_fitting_tolerance": 1.60,
                "corner_threshold_deg": 48.0,
                "min_path_area": 4.0,
                "max_palette_colors": 24,
            },
            TracingMode.COLOR_FIDELITY: {
                "color_clustering_sensitivity": 0.88,
                "color_merge_tolerance": 3.5,
                "low_confidence_merge_factor": 0.35,
                "min_region_size": 3,
                "preserve_high_contrast_min_pixels": 1,
                "noise_filtering_strength": 0.15,
                "anti_aliasing_sensitivity": 0.55,
                "edge_refinement_strength": 0.70,
                "path_simplification_tolerance": 0.70,
                "curve_fitting_tolerance": 0.65,
                "corner_threshold_deg": 38.0,
                "min_path_area": 0.75,
                "max_palette_colors": 128,
            },
            TracingMode.V1_LEGACY: {
                "adaptive_upscale_enabled": False,
            },
        }
        base = cls(mode=m, **presets.get(m, {}))
        if overrides:
            return replace(base, **overrides)
        return base

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return {
            "mode": self.mode.value,
            "adaptive_upscale_enabled": self.adaptive_upscale_enabled,
            "max_upscale_factor": self.max_upscale_factor,
            "forced_upscale_factor": self.forced_upscale_factor,
            "upscale_strategy": self.upscale_strategy.value,
            "enable_neural_sr": self.enable_neural_sr,
            "neural_sr_model": self.neural_sr_model,
            "color_confidence_high": self.color_confidence_high,
            "color_confidence_medium": self.color_confidence_medium,
            "edge_confidence_high": self.edge_confidence_high,
            "edge_confidence_medium": self.edge_confidence_medium,
            "color_clustering_sensitivity": self.color_clustering_sensitivity,
            "color_merge_tolerance": self.color_merge_tolerance,
            "low_confidence_merge_factor": self.low_confidence_merge_factor,
            "max_palette_colors": self.max_palette_colors,
            "min_region_size": self.min_region_size,
            "noise_filtering_strength": self.noise_filtering_strength,
            "anti_aliasing_sensitivity": self.anti_aliasing_sensitivity,
            "edge_refinement_strength": self.edge_refinement_strength,
            "path_simplification_tolerance": self.path_simplification_tolerance,
            "curve_fitting_tolerance": self.curve_fitting_tolerance,
            "corner_threshold_deg": self.corner_threshold_deg,
            "min_path_area": self.min_path_area,
            "path_precision": self.path_precision,
            "colormode": self.colormode,
            "debug": self.debug,
        }
