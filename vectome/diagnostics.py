from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class ConfidenceLevel(str, Enum):
    """Categorical confidence level."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ProcessingStrategy(str, Enum):
    """Decision engine routing outcome."""

    STANDARD = "standard"
    ADAPTIVE = "adaptive"
    MULTI_RES_UPSCALE = "multi_res_upscale"
    V1_LEGACY = "v1_legacy"


@dataclass
class ColorClusterInfo:
    """Per-cluster color & confidence metrics."""

    cluster_id: int
    rgb: Tuple[int, int, int]
    lab: Tuple[float, float, float]
    hsv: Tuple[float, float, float]
    hex_color: str
    pixel_count: int
    pixel_fraction: float
    intra_delta_e_std: float
    nearest_cluster_delta_e: float
    edge_overlap_ratio: float
    confidence_score: float
    confidence_level: ConfidenceLevel
    is_small_detail: bool = False
    is_anti_aliased_candidate: bool = False


@dataclass
class ColorAnalysisResult:
    """Aggregate image color analysis metrics."""

    width: int
    height: int
    has_alpha: bool
    opaque_fraction: float
    semi_transparent_fraction: float
    unique_quantized_colors: int
    mean_local_lab_variation: float
    edge_color_variation_ratio: float
    aa_pixel_fraction: float
    compression_noise_score: float
    gradient_likelihood: float
    dominant_separation_delta_e: float
    clusters: List[ColorClusterInfo] = field(default_factory=list)
    overall_color_confidence: float = 1.0
    confidence_level: ConfidenceLevel = ConfidenceLevel.HIGH
    warnings: List[str] = field(default_factory=list)


@dataclass
class EdgeAnalysisResult:
    """Image edge, boundary, and thin-feature analysis."""

    mean_edge_strength: float
    strong_edge_fraction: float
    edge_sharpness_score: float
    contour_continuity_score: float
    thin_feature_density: float
    small_component_count: int
    ambiguous_boundary_fraction: float
    overall_edge_confidence: float
    confidence_level: ConfidenceLevel = ConfidenceLevel.HIGH
    triggers: List[str] = field(default_factory=list)


@dataclass
class PipelineDecision:
    """Decision selected by AdaptiveDecisionEngine."""

    strategy: ProcessingStrategy
    selected_upscale_factor: int
    upscale_method: str
    upscale_triggers: List[str]
    color_confidence: float
    edge_confidence: float
    conservative_color_merging: bool
    recommended_aa_cleanup: bool
    recommended_edge_refinement: bool
    memory_fallback_applied: bool = False
    notes: List[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    """Quality validation metrics comparing rasterized SVG to original image."""

    mean_delta_e: float
    p95_delta_e: float
    ssim: float
    edge_f1: float
    boundary_iou: float
    region_preservation: float
    alpha_iou: float
    path_count: int
    total_commands: int
    total_anchor_points: int
    color_count: int
    noise_level: float
    overall_quality_score: float
    issues: List[str] = field(default_factory=list)
    passed: bool = True


@dataclass
class TraceDiagnostics:
    """Full diagnostics exposed for debugging and benchmarking."""

    original_resolution: Tuple[int, int]
    working_resolution: Tuple[int, int]
    selected_upscale_factor: int
    upscale_method: str
    strategy: str
    mode: str
    color_confidence: float
    edge_confidence: float
    detected_colors: int
    reconstructed_regions: int
    generated_paths: int
    total_svg_commands: int
    aa_pixels_reassigned: int
    processing_duration_ms: float
    stage_timings_ms: Dict[str, float] = field(default_factory=dict)
    upscale_triggers: List[str] = field(default_factory=list)
    validation: Optional[ValidationReport] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TraceResult:
    """Complete result returned by VTracerPipeline."""

    svg: str
    diagnostics: TraceDiagnostics
    color_analysis: Optional[ColorAnalysisResult] = None
    edge_analysis: Optional[EdgeAnalysisResult] = None
    decision: Optional[PipelineDecision] = None
