from __future__ import annotations

from typing import List

import cv2
import numpy as np

from .config import PipelineConfig
from .diagnostics import ConfidenceLevel, EdgeAnalysisResult


class EdgeAnalyzer:
    """Evaluates edge strength, sharpness, contour continuity, thin lines, and small features."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def analyze(self, lab_img: np.ndarray, fg_mask: np.ndarray) -> EdgeAnalysisResult:
        h, w = lab_img.shape[:2]
        fg_count = max(1, int(np.count_nonzero(fg_mask)))

        # Compute perceptual LAB gradient magnitude via Scharr filter
        lab_f = lab_img.astype(np.float32)
        gx = cv2.Scharr(lab_f, cv2.CV_32F, 1, 0) / 16.0
        gy = cv2.Scharr(lab_f, cv2.CV_32F, 0, 1) / 16.0
        grad = np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))

        # Edge sharpness: compare 95th percentile gradient to transition width
        strong_edges = grad >= 8.0
        medium_edges = (grad >= 2.5) & (grad < 8.0)

        strong_fraction = float(np.count_nonzero(strong_edges)) / max(1, h * w)
        mean_edge_strength = float(np.mean(grad[strong_edges])) if np.any(strong_edges) else float(np.mean(grad))

        # Sharpness score: crisp artwork has strong step edges with narrow 1-2px transition zones
        # Blurred / low-res artwork has wide medium-gradient halos relative to strong edges
        strong_cnt = max(1, int(np.count_nonzero(strong_edges)))
        med_cnt = int(np.count_nonzero(medium_edges))
        blur_ratio = med_cnt / strong_cnt
        edge_sharpness = float(np.clip(1.0 - (blur_ratio - 1.2) / 6.0, 0.1, 1.0)) if np.any(strong_edges) else 0.35

        # Contour continuity: check fraction of strong edge pixels connected to >=2 other edge pixels
        edge_u8 = strong_edges.astype(np.uint8)
        if np.any(edge_u8):
            neighbor_kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
            neighbor_cnt = cv2.filter2D(edge_u8, ddepth=cv2.CV_16U, kernel=neighbor_kernel)
            connected_edges = np.count_nonzero((edge_u8 > 0) & (neighbor_cnt >= 2))
            contour_continuity = float(connected_edges / strong_cnt)
        else:
            contour_continuity = 0.5

        # Thin feature & small object detection using distance transform on foreground/quantized regions
        thin_feature_density = 0.0
        small_component_count = 0
        if np.any(fg_mask):
            fg_u8 = fg_mask.astype(np.uint8)
            dist = cv2.distanceTransform(fg_u8, cv2.DIST_L2, 3)
            # Thin foreground structures (radius <= 1.6 px -> stroke <= ~3px)
            thin_fg = fg_mask & (dist > 0.0) & (dist <= 1.6)
            thin_fg_density = float(np.count_nonzero(thin_fg)) / fg_count

            # Also check quantized color components for thin internal strokes/text
            q_rgb = cv2.cvtColor(np.clip(lab_img[..., 0], 0, 100).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            _ = q_rgb  # unused
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
            for idx in range(1, num_labels):
                area = int(stats[idx, cv2.CC_STAT_AREA])
                bw = int(stats[idx, cv2.CC_STAT_WIDTH])
                bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
                if 2 <= area <= 45 or min(bw, bh) <= 3:
                    small_component_count += 1

            # Also check internal thin color boundaries via gradient-separated non-edge pixels
            non_edge_fg = (fg_mask & (~strong_edges)).astype(np.uint8)
            if np.any(non_edge_fg):
                dist_in = cv2.distanceTransform(non_edge_fg, cv2.DIST_L2, 3)
                thin_internal = (non_edge_fg > 0) & (dist_in <= 1.5)
                thin_internal_density = float(np.count_nonzero(thin_internal)) / fg_count
            else:
                thin_internal_density = 0.0

            thin_feature_density = float(max(thin_fg_density, thin_internal_density * 0.7))

        # Ambiguous boundary fraction: medium gradients where edge transitions are soft/uncertain
        ambiguous_boundary_fraction = float(
            np.clip(med_cnt / max(1, strong_cnt + med_cnt), 0.0, 1.0)
        ) if (strong_cnt + med_cnt) > 0 else 0.0

        # Triggers for adaptive processing / upscaling
        triggers: List[str] = []
        min_dim = min(h, w)
        if min_dim < 96:
            triggers.append("small_image_dimensions")
        elif min_dim < 160 and (thin_feature_density > 0.12 or small_component_count >= 3):
            triggers.append("low_resolution_detailed_artwork")

        if thin_feature_density > 0.22:
            triggers.append("thin_lines_or_strokes")
        if small_component_count >= 4 or (min_dim < 128 and small_component_count >= 1):
            triggers.append("tiny_isolated_regions")
        if edge_sharpness < 0.55:
            triggers.append("poor_edge_definition")
        if ambiguous_boundary_fraction > 0.68:
            triggers.append("ambiguous_color_boundaries")

        # Overall edge confidence [0, 1]
        dim_factor = float(np.clip((min_dim - 32.0) / 96.0, 0.25, 1.0))
        thin_penalty = float(np.clip(thin_feature_density * 0.75, 0.0, 0.35))
        ambig_penalty = float(np.clip((ambiguous_boundary_fraction - 0.45) * 0.65, 0.0, 0.30))
        strength_factor = float(np.clip(mean_edge_strength / 18.0, 0.35, 1.0))

        raw_conf = (
            0.38 * edge_sharpness
            + 0.27 * contour_continuity
            + 0.20 * strength_factor
            + 0.15 * dim_factor
            - thin_penalty
            - ambig_penalty
        )
        overall_edge_confidence = float(np.clip(raw_conf, 0.05, 0.99))

        if overall_edge_confidence >= self.config.edge_confidence_high:
            level = ConfidenceLevel.HIGH
        elif overall_edge_confidence >= self.config.edge_confidence_medium:
            level = ConfidenceLevel.MEDIUM
        else:
            level = ConfidenceLevel.LOW

        return EdgeAnalysisResult(
            mean_edge_strength=mean_edge_strength,
            strong_edge_fraction=strong_fraction,
            edge_sharpness_score=edge_sharpness,
            contour_continuity_score=contour_continuity,
            thin_feature_density=thin_feature_density,
            small_component_count=small_component_count,
            ambiguous_boundary_fraction=ambiguous_boundary_fraction,
            overall_edge_confidence=overall_edge_confidence,
            confidence_level=level,
            triggers=triggers,
        )
