from __future__ import annotations

from typing import List

import numpy as np

from .config import PipelineConfig
from .diagnostics import ColorAnalysisResult, ColorClusterInfo, ConfidenceLevel


class ColorConfidenceEngine:
    """Assigns perceptual confidence scores to color clusters and the overall palette.

    Key principle:
    - Small regions that are perceptually distinct (high Delta E from neighbors) and have
      coherent pixels are preserved as intentional small details rather than discarded.
    - Intermediate clusters sitting predominantly on edge gradients between two larger
      clusters are flagged as anti-aliasing / transition candidates.
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def evaluate(self, analysis: ColorAnalysisResult) -> ColorAnalysisResult:
        clusters = analysis.clusters
        if not clusters:
            analysis.overall_color_confidence = 1.0
            analysis.confidence_level = ConfidenceLevel.HIGH
            return analysis

        total_pixels = sum(c.pixel_count for c in clusters)
        warnings: List[str] = list(analysis.warnings)

        weighted_conf_sum = 0.0
        weight_total = 0.0

        for c in clusters:
            # 1. Perceptual separation score (Delta E 2000):
            #    >= 18 is unmistakable; 6..15 is moderate/subtle; < 5 is overlapping/ambiguous
            sep_score = float(np.clip((c.nearest_cluster_delta_e - 2.0) / 16.0, 0.05, 1.0))

            # 2. Cluster tightness (low intra-cluster LAB std means clean solid fill)
            tightness = float(np.clip(1.0 - (c.intra_delta_e_std - 1.5) / 12.0, 0.1, 1.0))

            # 3. Interior vs edge support:
            #    If >72% of a small cluster's pixels lie on strong edges, it is likely an AA fringe
            is_small = c.pixel_fraction < 0.015 or c.pixel_count < 36
            is_aa_candidate = is_small and c.edge_overlap_ratio > 0.72 and c.nearest_cluster_delta_e < 22.0
            c.is_anti_aliased_candidate = is_aa_candidate

            # Preserve small intentional details: if distinct from neighbors (Delta E >= 12)
            # and not purely an AA edge fringe, do NOT penalize heavily for being small.
            is_intentional_detail = is_small and (not is_aa_candidate) and c.nearest_cluster_delta_e >= 10.0
            c.is_small_detail = is_intentional_detail

            edge_penalty = 0.35 if is_aa_candidate else (0.12 * c.edge_overlap_ratio)
            support_bonus = 0.08 if c.pixel_count >= 25 else (0.04 if is_intentional_detail else -0.08)

            score = float(np.clip(0.52 * sep_score + 0.36 * tightness + support_bonus - edge_penalty, 0.05, 0.99))
            c.confidence_score = score

            if score >= self.config.color_confidence_high:
                c.confidence_level = ConfidenceLevel.HIGH
            elif score >= self.config.color_confidence_medium:
                c.confidence_level = ConfidenceLevel.MEDIUM
            else:
                c.confidence_level = ConfidenceLevel.LOW

            # Weight overall palette confidence by pixel share, giving non-AA small details fair weight
            w = max(float(c.pixel_count), 0.02 * total_pixels if is_intentional_detail else 0.0)
            if not is_aa_candidate:
                weighted_conf_sum += score * w
                weight_total += w

        base_conf = weighted_conf_sum / max(1e-6, weight_total) if weight_total > 0 else 0.5

        # Image-level adjustments for AA prevalence, compression noise, and subtle separation
        aa_penalty = float(np.clip((analysis.aa_pixel_fraction - 0.06) * 0.7, 0.0, 0.22))
        noise_penalty = float(np.clip(analysis.compression_noise_score * 0.22, 0.0, 0.18))
        subtle_penalty = 0.15 if analysis.dominant_separation_delta_e < 10.0 else 0.0

        overall = float(np.clip(base_conf - aa_penalty - noise_penalty - subtle_penalty, 0.05, 0.99))
        analysis.overall_color_confidence = overall

        if overall >= self.config.color_confidence_high:
            analysis.confidence_level = ConfidenceLevel.HIGH
        elif overall >= self.config.color_confidence_medium:
            analysis.confidence_level = ConfidenceLevel.MEDIUM
        else:
            analysis.confidence_level = ConfidenceLevel.LOW

        if analysis.aa_pixel_fraction > 0.08:
            warnings.append(f"Anti-aliased boundaries detected ({analysis.aa_pixel_fraction:.1%} of foreground)")
        if analysis.compression_noise_score > 0.35:
            warnings.append(f"Compression jitter detected (score={analysis.compression_noise_score:.2f})")
        if analysis.dominant_separation_delta_e < 10.0:
            warnings.append(f"Subtle color separation (median Delta E={analysis.dominant_separation_delta_e:.1f})")

        analysis.warnings = warnings
        return analysis
