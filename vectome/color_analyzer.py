from __future__ import annotations

from typing import Dict, List, Tuple
import math

import cv2
import numpy as np

from .color_utils import (
    delta_e_cie2000,
    delta_e_cie76,
    lab_to_srgb,
    pairwise_delta_e2000,
    rgb_to_hex,
    rgb_to_hsv_array,
    srgb_to_lab,
    unpremultiply_alpha_edges,
)
from .config import PipelineConfig
from .diagnostics import ColorAnalysisResult, ColorClusterInfo, ConfidenceLevel


class ColorAnalyzer:
    """Analyzes RGB, HSV, LAB, alpha, local variation, AA transitions, and dominant clusters."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def analyze(self, image_rgba: np.ndarray) -> Tuple[ColorAnalysisResult, np.ndarray, np.ndarray, np.ndarray]:
        """Run perceptual color analysis on an (H, W, 3|4) uint8 image.

        Returns:
            (ColorAnalysisResult, clean_rgb, fg_mask, lab_image)
        """
        h, w = image_rgba.shape[:2]
        has_alpha = image_rgba.shape[2] == 4 and int(image_rgba[:, :, 3].min()) < 255

        clean_rgb, fg_mask = unpremultiply_alpha_edges(
            image_rgba, alpha_threshold=self.config.alpha_threshold
        )
        if has_alpha:
            alpha = image_rgba[:, :, 3]
            opaque_fraction = float(np.mean(alpha >= 240))
            semi_transparent_fraction = float(np.mean((alpha >= self.config.alpha_threshold) & (alpha < 240)))
        else:
            opaque_fraction = 1.0
            semi_transparent_fraction = 0.0

        lab_img = srgb_to_lab(clean_rgb)

        # Fallback if image is completely transparent
        fg_count = int(np.count_nonzero(fg_mask))
        if fg_count == 0:
            res = ColorAnalysisResult(
                width=w,
                height=h,
                has_alpha=has_alpha,
                opaque_fraction=opaque_fraction,
                semi_transparent_fraction=semi_transparent_fraction,
                unique_quantized_colors=0,
                mean_local_lab_variation=0.0,
                edge_color_variation_ratio=0.0,
                aa_pixel_fraction=0.0,
                compression_noise_score=0.0,
                gradient_likelihood=0.0,
                dominant_separation_delta_e=0.0,
                clusters=[],
                overall_color_confidence=1.0,
                confidence_level=ConfidenceLevel.HIGH,
                warnings=["No foreground pixels above alpha threshold"],
            )
            return res, clean_rgb, fg_mask, lab_img

        # 1. Local LAB variation (3x3 local standard deviation)
        lab_f = lab_img.astype(np.float32)
        mean_box = cv2.boxFilter(lab_f, ddepth=-1, ksize=(3, 3), borderType=cv2.BORDER_REPLICATE)
        sq_box = cv2.boxFilter(lab_f * lab_f, ddepth=-1, ksize=(3, 3), borderType=cv2.BORDER_REPLICATE)
        var_box = np.maximum(sq_box - mean_box * mean_box, 0.0)
        local_lab_std = np.sqrt(np.sum(var_box, axis=-1))

        # Edge vs interior separation via LAB Sobel gradient
        gx = cv2.Sobel(lab_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab_f, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(np.sum(gx * gx + gy * gy, axis=-1)) / 4.0

        fg_std = local_lab_std[fg_mask]
        mean_local_lab_variation = float(np.mean(fg_std))

        edge_mask = fg_mask & (grad_mag >= 6.0)
        interior_mask = fg_mask & (grad_mag < 3.0)

        edge_var = float(np.mean(local_lab_std[edge_mask])) if np.any(edge_mask) else 0.0
        edge_color_variation_ratio = float(np.count_nonzero(edge_mask)) / max(1, fg_count)

        # Compression noise: subtle jitter inside flat interiors (std between 0.8 and 4.5 LAB)
        if np.any(interior_mask):
            int_std = local_lab_std[interior_mask]
            noisy_interior = np.mean((int_std > 0.7) & (int_std < 5.0))
            compression_noise_score = float(np.clip(noisy_interior * 1.5, 0.0, 1.0))
        else:
            compression_noise_score = 0.0

        # Anti-aliasing pixel estimate: pixels with moderate-to-high gradient whose color is
        # close to the midpoint of opposite 4-neighbors
        aa_fraction = self._estimate_aa_fraction(lab_f, grad_mag, fg_mask)

        # Gradient likelihood: significant fraction of pixels with gentle continuous slope (1.2 <= grad < 6.0)
        gentle_slope = fg_mask & (grad_mag >= 1.2) & (grad_mag < 6.0)
        gradient_likelihood = float(np.clip(np.count_nonzero(gentle_slope) / max(1, fg_count) * 1.8, 0.0, 1.0))

        # 2. Quantized unique colors (4-bit per channel proxy for color complexity)
        fg_rgb = clean_rgb[fg_mask]
        q_rgb = (fg_rgb >> 3).astype(np.uint32)
        packed = (q_rgb[:, 0] << 10) | (q_rgb[:, 1] << 5) | q_rgb[:, 2]
        unique_quantized_colors = int(np.unique(packed).size)

        # 3. Deterministic dominant color discovery in LAB space
        # If textured/noisy artwork (e.g. paper grain or JPEG ringing), cluster on lightly smoothed LAB
        # while keeping crisp small details via fallback outlier scan on unsmoothed foreground.
        cluster_lab_src = lab_img
        if (compression_noise_score > 0.25 or mean_local_lab_variation > 2.0) and min(h, w) >= 256:
            smooth_rgb = cv2.bilateralFilter(clean_rgb, d=5, sigmaColor=16, sigmaSpace=2.0)
            cluster_lab_src = srgb_to_lab(smooth_rgb)

        clusters, labels_map = self._discover_clusters(
            clean_rgb=clean_rgb,
            lab_img=cluster_lab_src,
            fg_mask=fg_mask,
            edge_mask=edge_mask,
            interior_mask=interior_mask,
        )

        # Dominant separation (median nearest-neighbor Delta E among top significant clusters)
        sig_clusters = [c for c in clusters if c.pixel_fraction >= 0.01]
        if len(sig_clusters) >= 2:
            dom_sep = float(np.median([c.nearest_cluster_delta_e for c in sig_clusters]))
        elif len(clusters) >= 2:
            dom_sep = float(np.median([c.nearest_cluster_delta_e for c in clusters]))
        else:
            dom_sep = 100.0

        # Note: overall_color_confidence will be finalized by ColorConfidenceEngine,
        # but we populate a preliminary estimate here.
        res = ColorAnalysisResult(
            width=w,
            height=h,
            has_alpha=has_alpha,
            opaque_fraction=opaque_fraction,
            semi_transparent_fraction=semi_transparent_fraction,
            unique_quantized_colors=unique_quantized_colors,
            mean_local_lab_variation=mean_local_lab_variation,
            edge_color_variation_ratio=edge_color_variation_ratio if edge_var >= 0.0 else 0.0,
            aa_pixel_fraction=aa_fraction,
            compression_noise_score=compression_noise_score,
            gradient_likelihood=gradient_likelihood,
            dominant_separation_delta_e=dom_sep,
            clusters=clusters,
        )
        return res, clean_rgb, fg_mask, lab_img

    def _estimate_aa_fraction(self, lab_f: np.ndarray, grad_mag: np.ndarray, fg_mask: np.ndarray) -> float:
        """Estimate fraction of foreground pixels exhibiting linear edge blending."""
        h, w = lab_f.shape[:2]
        if h < 3 or w < 3:
            return 0.0
        cand = fg_mask[1:-1, 1:-1] & (grad_mag[1:-1, 1:-1] >= 4.0)
        if not np.any(cand):
            return 0.0

        c = lab_f[1:-1, 1:-1]
        # Horizontal & vertical opposite pairs
        l_pt, r_pt = lab_f[1:-1, :-2], lab_f[1:-1, 2:]
        u_pt, d_pt = lab_f[:-2, 1:-1], lab_f[2:, 1:-1]

        def dist_to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            ab = b - a
            ab2 = np.sum(ab * ab, axis=-1) + 1e-6
            t = np.clip(np.sum((p - a) * ab, axis=-1) / ab2, 0.0, 1.0)
            proj = a + t[..., None] * ab
            d = np.sqrt(np.sum((p - proj) * (p - proj), axis=-1))
            span = np.sqrt(ab2)
            return d, (span > 10.0) & (t > 0.08) & (t < 0.92) & (d < span * 0.25)

        _, aa_h = dist_to_segment(c, l_pt, r_pt)
        _, aa_v = dist_to_segment(c, u_pt, d_pt)
        aa_count = int(np.count_nonzero(cand & (aa_h | aa_v)))
        fg_count = max(1, int(np.count_nonzero(fg_mask)))
        return float(aa_count / fg_count)

    def _discover_clusters(
        self,
        clean_rgb: np.ndarray,
        lab_img: np.ndarray,
        fg_mask: np.ndarray,
        edge_mask: np.ndarray,
        interior_mask: np.ndarray,
    ) -> Tuple[List[ColorClusterInfo], np.ndarray]:
        """Deterministic density-peak + farthest-point LAB clustering that preserves small distinct details."""
        fg_lab = lab_img[fg_mask]
        fg_rgb = clean_rgb[fg_mask]
        fg_is_edge = edge_mask[fg_mask]
        fg_is_interior = interior_mask[fg_mask]
        n_fg = fg_lab.shape[0]

        # Sensitivity controls LAB quantization bin width and max clusters
        sens = float(np.clip(self.config.color_clustering_sensitivity, 0.0, 1.0))
        bin_step = max(2.2, 7.0 - 4.5 * sens)
        max_k = max(2, int(self.config.max_palette_colors))

        # Prefer interior pixels for seed discovery so AA edge blends don't become dominant seeds
        seed_pool_mask = fg_is_interior if np.count_nonzero(fg_is_interior) >= max(20, int(0.1 * n_fg)) else np.ones(n_fg, dtype=bool)
        seed_lab = fg_lab[seed_pool_mask]
        seed_rgb = fg_rgb[seed_pool_mask]

        # Quantize into LAB bins deterministically (O(N log N) vectorized, no per-bin full-array scan!)
        q_lab = np.round(seed_lab / bin_step).astype(np.int32)
        q_shifted = q_lab + 200
        keys = (q_shifted[:, 0].astype(np.int64) << 24) | (q_shifted[:, 1].astype(np.int64) << 12) | q_shifted[:, 2].astype(np.int64)
        uniq_keys, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)

        # Compute mean LAB per unique bin in O(N) using bincount
        n_bins = uniq_keys.shape[0]
        bin_means = np.zeros((n_bins, 3), dtype=np.float32)
        for ch_i in range(3):
            bin_means[:, ch_i] = np.bincount(inv, weights=seed_lab[:, ch_i], minlength=n_bins) / np.maximum(1, counts)

        # Sort bins by descending frequency (tie-broken by key for strict determinism)
        order = np.lexsort((uniq_keys, -counts))

        centers_lab: List[np.ndarray] = []
        min_seed_sep = max(2.8, 9.5 - 6.0 * sens)
        density_cap = max(8, max_k - 6)

        for idx in order:
            if len(centers_lab) >= density_cap:
                break
            cand_lab = bin_means[idx]
            if not centers_lab:
                centers_lab.append(cand_lab)
                continue
            c_arr = np.asarray(centers_lab, dtype=np.float32)
            # Use perceptual CIEDE2000 for low-chroma / dark tones so duplicate navies/whites don't
            # exhaust slots, and standard CIE76 min_seed_sep elsewhere so AA/grain doesn't over-split.
            chroma = math.hypot(float(cand_lab[1]), float(cand_lab[2]))
            if cand_lab[0] < 28.0 or chroma < 20.0:
                dists = delta_e_cie2000(c_arr, cand_lab[None, :])
                eff_sep = max(min_seed_sep, 5.2 if cand_lab[0] < 18.0 else min_seed_sep)
            else:
                dists = delta_e_cie76(c_arr, cand_lab[None, :])
                eff_sep = min_seed_sep
            if float(np.min(dists)) >= eff_sep:
                centers_lab.append(cand_lab)

        def _is_aa_blend(cand: np.ndarray, c_arr: np.ndarray) -> bool:
            if len(c_arr) < 2:
                return False
            # Reject edge candidates lying on the segment between two already-discovered colors
            diffs = c_arr[None, :, :] - c_arr[:, None, :]
            lens2 = np.sum(diffs * diffs, axis=-1)
            for i in range(len(c_arr)):
                for j in range(i + 1, len(c_arr)):
                    l2 = float(lens2[i, j])
                    if l2 < 100.0:  # ignore close pairs (<10 dE)
                        continue
                    t = float(np.dot(cand - c_arr[i], diffs[i, j]) / l2)
                    if 0.08 < t < 0.92:
                        proj = c_arr[i] + t * diffs[i, j]
                        dist = float(np.linalg.norm(cand - proj))
                        if dist < max(5.5, 0.16 * math.sqrt(l2)):
                            return True
            return False

        # Pass 1: Farthest-point check on clean interior pixels first (captures distinct regions)
        if seed_lab.shape[0] > 0 and centers_lab:
            int_step = max(1, seed_lab.shape[0] // 20000)
            sub_int = seed_lab[::int_step]
            min_d_int = np.min(
                np.stack([delta_e_cie2000(sub_int, np.asarray(c, np.float32)[None, :]) for c in centers_lab], axis=1),
                axis=1,
            )
            int_floor = max(9.5, min_seed_sep * 1.65)
            while len(centers_lab) < max_k and sub_int.shape[0] > 0:
                best_idx = int(np.argmax(min_d_int))
                max_res = float(min_d_int[best_idx])
                if max_res < int_floor:
                    break
                cand = sub_int[best_idx]
                close_cnt = int(np.count_nonzero(np.sqrt(np.sum((seed_lab - cand) ** 2, axis=-1)) < 7.0))
                if close_cnt < max(2, self.config.preserve_high_contrast_min_pixels):
                    keep = min_d_int < max_res * 0.98
                    sub_int = sub_int[keep]
                    min_d_int = min_d_int[keep]
                    continue
                centers_lab.append(cand.copy())
                min_d_int = np.minimum(min_d_int, delta_e_cie2000(sub_int, cand[None, :]))

        # Pass 2: Farthest-point check on all fg pixels ONLY for rare high-contrast non-AA accents
        sample_step = max(1, n_fg // 25000)
        sub_lab = fg_lab[::sample_step]
        if centers_lab and sub_lab.shape[0] > 0:
            min_d = np.min(
                np.stack([delta_e_cie2000(sub_lab, np.asarray(c, np.float32)[None, :]) for c in centers_lab], axis=1),
                axis=1,
            )
        else:
            min_d = np.empty((0,), dtype=np.float32)

        outlier_floor = max(16.0, min_seed_sep * 2.5)
        while len(centers_lab) < max_k and sub_lab.shape[0] > 0:
            best_idx = int(np.argmax(min_d))
            max_residual = float(min_d[best_idx])
            if max_residual < outlier_floor:
                break
            cand = sub_lab[best_idx]
            c_arr = np.asarray(centers_lab, dtype=np.float32)
            close_count = int(np.count_nonzero(np.sqrt(np.sum((fg_lab - cand) ** 2, axis=-1)) < 7.0))
            if close_count < max(2, self.config.preserve_high_contrast_min_pixels) or _is_aa_blend(cand, c_arr):
                keep = min_d < max_residual * 0.98
                sub_lab = sub_lab[keep]
                min_d = min_d[keep]
                continue
            centers_lab.append(cand.copy())
            min_d = np.minimum(min_d, delta_e_cie2000(sub_lab, cand[None, :]))

        centers = np.asarray(centers_lab, dtype=np.float32)

        # Deterministic Lloyd refinement on bounded deterministic sample (up to 150k points) for speed
        fit_step = max(1, n_fg // 150000)
        fit_lab = fg_lab[::fit_step]
        fit_int = fg_is_interior[::fit_step]
        for _ in range(3):
            assign_fit = self._assign_nearest_chunked(fit_lab, centers)
            new_centers = []
            for k in range(centers.shape[0]):
                m = assign_fit == k
                if np.any(m):
                    m_int = m & fit_int
                    if np.count_nonzero(m_int) >= 3:
                        new_centers.append(np.mean(fit_lab[m_int], axis=0))
                    else:
                        new_centers.append(np.mean(fit_lab[m], axis=0))
            if not new_centers:
                break
            centers = np.asarray(new_centers, dtype=np.float32)

        assign = self._assign_nearest_chunked(fg_lab, centers)
        k_final = centers.shape[0]

        # Recompute canonical sRGB and LAB for each cluster using fast vectorized stats
        cluster_rgbs: List[Tuple[int, int, int]] = []
        cluster_labs: List[Tuple[float, float, float]] = []
        valid_ks: List[int] = []
        for k in range(k_final):
            m = assign == k
            if not np.any(m):
                continue
            m_int = m & fg_is_interior
            pts_rgb = fg_rgb[m_int] if np.any(m_int) else fg_rgb[m]
            pts_lab = fg_lab[m_int] if np.any(m_int) else fg_lab[m]
            if pts_rgb.shape[0] > 20000:
                step_p = pts_rgb.shape[0] // 20000
                pts_rgb = pts_rgb[::step_p]
                pts_lab = pts_lab[::step_p]
            med_rgb = np.median(pts_rgb, axis=0)
            rgb_t = (int(round(med_rgb[0])), int(round(med_rgb[1])), int(round(med_rgb[2])))
            med_lab = np.mean(pts_lab, axis=0)
            cluster_rgbs.append(rgb_t)
            cluster_labs.append((float(med_lab[0]), float(med_lab[1]), float(med_lab[2])))
            valid_ks.append(k)

        lab_arr = np.asarray(cluster_labs, dtype=np.float32)
        de_mat = pairwise_delta_e2000(lab_arr)
        hsv_arr = rgb_to_hsv_array(np.asarray(cluster_rgbs, dtype=np.uint8)) if cluster_rgbs else np.zeros((0, 3), dtype=np.float32)

        # Vectorized per-cluster counts & edge overlap via bincount
        px_counts = np.bincount(assign, minlength=k_final)
        edge_counts = np.bincount(assign, weights=fg_is_edge.astype(np.float64), minlength=k_final)

        clusters: List[ColorClusterInfo] = []
        for out_idx, k in enumerate(valid_ks):
            px_count = int(px_counts[k])
            m = assign == k
            pts_lab = fg_lab[m]
            if pts_lab.shape[0] > 30000:
                pts_lab = pts_lab[:: (pts_lab.shape[0] // 30000)]
            c_lab = lab_arr[out_idx]
            intra_dists = delta_e_cie76(pts_lab, c_lab[None, :])
            intra_std = float(np.std(intra_dists))
            edge_overlap = float(edge_counts[k] / max(1, px_count))

            if len(valid_ks) > 1:
                row = de_mat[out_idx].copy()
                row[out_idx] = 1e6
                nearest_de = float(np.min(row))
            else:
                nearest_de = 100.0

            clusters.append(
                ColorClusterInfo(
                    cluster_id=out_idx,
                    rgb=cluster_rgbs[out_idx],
                    lab=cluster_labs[out_idx],
                    hsv=(float(hsv_arr[out_idx, 0]), float(hsv_arr[out_idx, 1]), float(hsv_arr[out_idx, 2])),
                    hex_color=rgb_to_hex(cluster_rgbs[out_idx]),
                    pixel_count=px_count,
                    pixel_fraction=float(px_count / max(1, n_fg)),
                    intra_delta_e_std=intra_std,
                    nearest_cluster_delta_e=nearest_de,
                    edge_overlap_ratio=edge_overlap,
                    confidence_score=1.0,
                    confidence_level=ConfidenceLevel.HIGH,
                )
            )

        # Sort clusters deterministically by descending pixel_count, then hex_color
        clusters.sort(key=lambda c: (-c.pixel_count, c.hex_color))
        for idx, c in enumerate(clusters):
            c.cluster_id = idx

        # Build full-image label map (-1 = background)
        label_map = np.full(fg_mask.shape, -1, dtype=np.int32)
        if clusters:
            ordered_centers = np.asarray([c.lab for c in clusters], dtype=np.float32)
            final_assign = self._assign_nearest_chunked(fg_lab, ordered_centers)
            label_map[fg_mask] = final_assign

        return clusters, label_map

    @staticmethod
    def _assign_nearest_chunked(points: np.ndarray, centers: np.ndarray, chunk_size: int = 100_000) -> np.ndarray:
        n = points.shape[0]
        out = np.empty(n, dtype=np.int32)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            diff = points[start:end, None, :] - centers[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            out[start:end] = np.argmin(d2, axis=1).astype(np.int32)
        return out
