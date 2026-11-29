from __future__ import annotations

from typing import List

import cv2
import numpy as np

from .color_utils import delta_e_cie2000, srgb_to_lab
from .config import PipelineConfig
from .diagnostics import ValidationReport
from .svg_rasterizer import count_svg_stats, rasterize_svg


class TraceQualityValidator:
    """Validates generated SVG against the original raster image via rasterization."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def validate(
        self,
        orig_rgba: np.ndarray,
        svg: str,
        detected_colors: int,
    ) -> ValidationReport:
        h, w = orig_rgba.shape[:2]
        rendered = rasterize_svg(svg, width=w, height=h, supersample=2)

        # Normalize to RGBA
        if orig_rgba.shape[2] == 3:
            orig_alpha = np.full((h, w), 255, dtype=np.uint8)
            orig_rgb = orig_rgba
        else:
            orig_alpha = orig_rgba[:, :, 3]
            orig_rgb = orig_rgba[:, :, :3]

        rend_rgb = rendered[:, :, :3]
        rend_alpha = rendered[:, :, 3]

        # Alpha mask IoU
        orig_fg = orig_alpha >= self.config.alpha_threshold
        rend_fg = rend_alpha >= self.config.alpha_threshold
        inter = np.count_nonzero(orig_fg & rend_fg)
        union = np.count_nonzero(orig_fg | rend_fg)
        alpha_iou = float(inter / union) if union > 0 else 1.0

        # Composite both over white for fair perceptual RGB comparison when alpha exists
        orig_comp = self._composite_white(orig_rgb, orig_alpha)
        rend_comp = self._composite_white(rend_rgb, rend_alpha)

        orig_lab = srgb_to_lab(orig_comp)
        rend_lab = srgb_to_lab(rend_comp)

        eval_mask = orig_fg | rend_fg
        if np.any(eval_mask):
            de_map = delta_e_cie2000(orig_lab[eval_mask], rend_lab[eval_mask])
            mean_de = float(np.mean(de_map))
            p95_de = float(np.percentile(de_map, 95))
        else:
            mean_de = 0.0
            p95_de = 0.0

        # SSIM on luminance L* channel
        ssim_val = self._compute_ssim(orig_lab[:, :, 0], rend_lab[:, :, 0])

        # Edge F1 & boundary IoU
        edge_f1, boundary_iou = self._compute_edge_metrics(orig_lab, rend_lab)

        # Region preservation: fraction of significant original connected components covered by rendered fg
        region_pres = self._compute_region_preservation(orig_fg, rend_fg, orig_lab, rend_lab)

        path_count, total_cmds, total_anchors, color_count = count_svg_stats(svg)

        # Noise level proxy: excess paths relative to detected color clusters
        expected_paths = max(1, detected_colors * 3)
        excess_ratio = max(0.0, (path_count - expected_paths) / max(10.0, expected_paths * 2.0))
        noise_level = float(np.clip(excess_ratio, 0.0, 1.0))

        # Overall quality score [0, 1] prioritizing visual fidelity & color accuracy
        color_score = float(np.clip(1.0 - mean_de / 25.0, 0.0, 1.0))
        overall_score = float(
            np.clip(
                0.35 * ssim_val
                + 0.30 * color_score
                + 0.20 * edge_f1
                + 0.15 * alpha_iou,
                0.0,
                1.0,
            )
        )

        issues: List[str] = []
        if path_count == 0 and np.any(orig_fg):
            issues.append("Empty SVG output despite non-empty foreground")
        if path_count > max(300, detected_colors * 25):
            issues.append(f"Excessive path count ({path_count} paths for {detected_colors} colors)")
        if color_count > max(64, detected_colors * 3):
            issues.append(f"Excessive SVG colors ({color_count} vs {detected_colors} detected)")
        if region_pres < 0.75:
            issues.append(f"Missing small/medium regions (preservation={region_pres:.2f})")
        if mean_de > 12.0:
            issues.append(f"High color reconstruction error (mean Delta E={mean_de:.2f})")
        if edge_f1 < 0.50 and np.any(orig_fg):
            issues.append(f"Poor boundary reconstruction (edge F1={edge_f1:.2f})")
        if ssim_val < 0.72:
            issues.append(f"Low structural similarity (SSIM={ssim_val:.2f})")

        passed = (path_count > 0 or not np.any(orig_fg)) and ssim_val >= 0.70 and mean_de <= 15.0

        return ValidationReport(
            mean_delta_e=mean_de,
            p95_delta_e=p95_de,
            ssim=ssim_val,
            edge_f1=edge_f1,
            boundary_iou=boundary_iou,
            region_preservation=region_pres,
            alpha_iou=alpha_iou,
            path_count=path_count,
            total_commands=total_cmds,
            total_anchor_points=total_anchors,
            color_count=color_count,
            noise_level=noise_level,
            overall_quality_score=overall_score,
            issues=issues,
            passed=passed,
        )

    @staticmethod
    def _composite_white(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        a = (alpha.astype(np.float32) / 255.0)[..., None]
        comp = rgb.astype(np.float32) * a + 255.0 * (1.0 - a)
        return np.clip(np.round(comp), 0, 255).astype(np.uint8)

    @staticmethod
    def _compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
        a = img1.astype(np.float64)
        b = img2.astype(np.float64)
        c1 = (0.01 * 100.0) ** 2
        c2 = (0.03 * 100.0) ** 2
        ksize = (min(7, a.shape[0] | 1), min(7, a.shape[1] | 1))
        if ksize[0] < 3 or ksize[1] < 3:
            mse = float(np.mean((a - b) ** 2))
            return float(np.clip(1.0 - mse / (100.0 ** 2), 0.0, 1.0))

        mu1 = cv2.GaussianBlur(a, ksize, 1.5)
        mu2 = cv2.GaussianBlur(b, ksize, 1.5)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
        sig1_sq = np.maximum(cv2.GaussianBlur(a * a, ksize, 1.5) - mu1_sq, 0.0)
        sig2_sq = np.maximum(cv2.GaussianBlur(b * b, ksize, 1.5) - mu2_sq, 0.0)
        sig12 = cv2.GaussianBlur(a * b, ksize, 1.5) - mu1_mu2

        num = (2.0 * mu1_mu2 + c1) * (2.0 * sig12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2)
        ssim_map = num / (den + 1e-12)
        return float(np.clip(np.mean(ssim_map), 0.0, 1.0))

    @staticmethod
    def _compute_edge_metrics(orig_lab: np.ndarray, rend_lab: np.ndarray) -> tuple[float, float]:
        def get_edges(lab: np.ndarray) -> np.ndarray:
            gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.sqrt(np.sum(gx * gx + gy * gy, axis=-1)) / 4.0
            return mag >= 6.0

        e1 = get_edges(orig_lab)
        e2 = get_edges(rend_lab)
        n1 = int(np.count_nonzero(e1))
        n2 = int(np.count_nonzero(e2))
        if n1 == 0 and n2 == 0:
            return 1.0, 1.0
        if n1 == 0 or n2 == 0:
            return 0.0, 0.0

        # Allow 1-pixel spatial tolerance when computing edge F1
        kernel = np.ones((3, 3), dtype=np.uint8)
        e1_dil = cv2.dilate(e1.astype(np.uint8), kernel) > 0
        e2_dil = cv2.dilate(e2.astype(np.uint8), kernel) > 0

        tp_prec = int(np.count_nonzero(e2 & e1_dil))
        tp_rec = int(np.count_nonzero(e1 & e2_dil))
        prec = tp_prec / max(1, n2)
        rec = tp_rec / max(1, n1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        inter = int(np.count_nonzero(e1 & e2_dil))
        union = int(np.count_nonzero(e1 | e2))
        iou = inter / max(1, union)
        return float(f1), float(iou)

    @staticmethod
    def _compute_region_preservation(
        orig_fg: np.ndarray,
        rend_fg: np.ndarray,
        orig_lab: np.ndarray,
        rend_lab: np.ndarray,
    ) -> float:
        if not np.any(orig_fg):
            return 1.0
        num_c, comp_lbl, stats, _ = cv2.connectedComponentsWithStats(orig_fg.astype(np.uint8), connectivity=8)
        if num_c <= 1:
            return 1.0

        total = 0
        preserved = 0
        for cid in range(1, num_c):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < 2:
                continue
            total += 1
            m = comp_lbl == cid
            overlap = float(np.mean(rend_fg[m]))
            de = float(np.mean(delta_e_cie2000(orig_lab[m], rend_lab[m])))
            if overlap >= 0.45 and de <= 22.0:
                preserved += 1

        return float(preserved / max(1, total))
