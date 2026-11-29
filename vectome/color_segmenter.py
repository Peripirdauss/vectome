from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .anti_aliasing import AntiAliasingDetector
from .color_utils import (
    delta_e_cie2000,
    pairwise_delta_e2000,
    rgb_to_hex,
    rgb_to_hsv_array,
    srgb_to_lab,
    unpremultiply_alpha_edges,
)
from .config import PipelineConfig
from .diagnostics import ColorAnalysisResult, ColorClusterInfo, ConfidenceLevel, PipelineDecision


@dataclass
class SegmentationResult:
    """Segmented label map and authoritative palette colors."""

    label_map: np.ndarray  # (H_work, W_work) int32, -1 = transparent background
    fg_mask: np.ndarray  # (H_work, W_work) bool
    clusters: List[ColorClusterInfo]
    cluster_rgb: Dict[int, Tuple[int, int, int]]
    cluster_hex: Dict[int, str]
    aa_pixels_reassigned: int
    scale_factor: int


class ColorSegmenter:
    """Confidence-guided, edge-aware, multi-resolution color segmenter."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.aa_detector = AntiAliasingDetector(config)

    def segment(
        self,
        orig_rgba: np.ndarray,
        work_rgba: np.ndarray,
        orig_analysis: ColorAnalysisResult,
        decision: PipelineDecision,
        scale_factor: int,
    ) -> SegmentationResult:
        """Segment working image using authoritative original palette & edge-aware cleanup."""
        wh, ww = work_rgba.shape[:2]
        orig_h, orig_w = orig_rgba.shape[:2]

        # 1. Clean RGB & foreground mask on working image
        clean_work_rgb, work_fg_mask = unpremultiply_alpha_edges(
            work_rgba, alpha_threshold=self.config.alpha_threshold
        )
        orig_clean_rgb, orig_fg_mask = unpremultiply_alpha_edges(
            orig_rgba, alpha_threshold=self.config.alpha_threshold
        )

        is_neural_sr = decision.upscale_method.startswith("real_esrgan")
        # Apply gradient-masked edge-preserving smoothing ONLY when genuine noise or texture exists
        # and Real-ESRGAN has not already cleaned the working image.
        if (
            not is_neural_sr
            and self.config.noise_filtering_strength > 0.05
            and (orig_analysis.compression_noise_score > 0.28 or orig_analysis.mean_local_lab_variation > 2.2)
        ):
            is_textured = orig_analysis.mean_local_lab_variation > 2.35
            d_val = 7 if is_textured else 5
            sigma_color = 14.0 + 20.0 * self.config.noise_filtering_strength
            filtered_rgb = cv2.bilateralFilter(clean_work_rgb, d=d_val, sigmaColor=sigma_color, sigmaSpace=2.5)
            if is_textured:
                filtered_rgb = cv2.bilateralFilter(filtered_rgb, d=7, sigmaColor=sigma_color, sigmaSpace=2.5)
            # Keep original pixels along strong high-contrast thin features/edges
            gray = cv2.cvtColor(clean_work_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            edge_mag = np.sqrt(gx * gx + gy * gy) / 4.0
            keep_orig = edge_mag >= 18.0
            clean_work_rgb = np.where(keep_orig[..., None], clean_work_rgb, filtered_rgb)

        work_lab = srgb_to_lab(clean_work_rgb)

        if not np.any(work_fg_mask) or not orig_analysis.clusters:
            return SegmentationResult(
                label_map=np.full((wh, ww), -1, dtype=np.int32),
                fg_mask=work_fg_mask,
                clusters=[],
                cluster_rgb={},
                cluster_hex={},
                aa_pixels_reassigned=0,
                scale_factor=scale_factor,
            )

        # 2. Conservative confidence-aware cluster merging on authoritative original clusters
        clusters = self._conservative_merge(orig_analysis.clusters, decision)

        # 3. Assign every working foreground pixel to nearest authoritative LAB cluster
        centers_lab = np.asarray([c.lab for c in clusters], dtype=np.float32)
        label_map = np.full((wh, ww), -1, dtype=np.int32)
        fg_pts = work_lab[work_fg_mask]
        assigned = self._assign_chunked(fg_pts, centers_lab)
        # Map compact index -> cluster_id
        id_lookup = np.asarray([c.cluster_id for c in clusters], dtype=np.int32)
        label_map[work_fg_mask] = id_lookup[assigned]

        # 4. Anti-aliasing boundary reconstruction & halo cluster removal
        aa_reassigned = 0
        if decision.recommended_aa_cleanup or orig_analysis.aa_pixel_fraction > 0.008:
            label_map, aa_reassigned, removed_ids = self.aa_detector.clean_anti_aliasing(
                label_map=label_map,
                lab_img=work_lab,
                fg_mask=work_fg_mask,
                clusters=clusters,
                gradient_likelihood=orig_analysis.gradient_likelihood,
                rgb_img=clean_work_rgb,
                scale_factor=scale_factor,
            )
            if removed_ids:
                clusters = [c for c in clusters if c.cluster_id not in removed_ids]

        # 4b. Boundary-contrast-aware spatial consolidation:
        #     Merge adjacent colors that only differ across weak/mottled boundaries (texture/shading jitter)
        #     while preserving colors separated by crisp edges.
        if min(wh, ww) >= 256 and len(clusters) > 2:
            label_map, clusters = self._consolidate_weak_boundaries(
                label_map=label_map,
                lab_img=work_lab,
                clusters=clusters,
                orig_analysis=orig_analysis,
            )

        # 5. Edge-aware spatial coherence, whisker cleanup & sliver/speckle filtering
        if min(wh, ww) >= 256:
            label_map = self._clean_boundary_whiskers(label_map, work_fg_mask)
        label_map = self._filter_speckles_preserving_details(
            label_map=label_map,
            work_fg_mask=work_fg_mask,
            clusters=clusters,
            scale_factor=scale_factor,
        )
        # Second cleanup pass eliminates multi-pixel speckle islands & 1px crust slivers
        if min(wh, ww) >= 256 or orig_analysis.compression_noise_score > 0.20:
            label_map = self._filter_speckles_preserving_details(
                label_map=label_map,
                work_fg_mask=work_fg_mask,
                clusters=clusters,
                scale_factor=scale_factor,
            )

        # 5b. Eliminate trapped backdrop-color AA/ringing gap slivers inside icons
        if min(wh, ww) >= 256 and len(clusters) >= 2:
            label_map = self._fill_trapped_backdrop_gaps(
                label_map=label_map,
                orig_clean_rgb=orig_clean_rgb,
                work_lab=work_lab,
                clusters=clusters,
                scale_factor=scale_factor,
            )

        # 6. Majority-mode smoothing on 3x3 label grid ONLY when upscaled >= 2x (never erode 1-2px lines at 1x)
        if scale_factor >= 2 and decision.recommended_edge_refinement:
            label_map = self._refine_upscaled_boundaries(label_map, work_fg_mask, clusters)

        # 7. Recompute authoritative RGB colors directly from the ORIGINAL image (never upscaled colors!)
        cluster_rgb, cluster_hex, active_clusters = self._recompute_authoritative_colors(
            label_map=label_map,
            orig_clean_rgb=orig_clean_rgb,
            orig_fg_mask=orig_fg_mask,
            clusters=clusters,
            scale_factor=scale_factor,
            orig_h=orig_h,
            orig_w=orig_w,
        )

        return SegmentationResult(
            label_map=label_map,
            fg_mask=work_fg_mask,
            clusters=active_clusters,
            cluster_rgb=cluster_rgb,
            cluster_hex=cluster_hex,
            aa_pixels_reassigned=aa_reassigned,
            scale_factor=scale_factor,
        )

    def _conservative_merge(
        self,
        clusters: List[ColorClusterInfo],
        decision: PipelineDecision,
    ) -> List[ColorClusterInfo]:
        """Merge only genuinely redundant clusters; stay conservative when confidence is low."""
        if len(clusters) <= 1:
            return [c for c in clusters]

        tol = self.config.color_merge_tolerance
        if decision.conservative_color_merging:
            tol *= self.config.low_confidence_merge_factor

        # Copy list sorted by pixel count descending (dominant anchors survive)
        ordered = sorted(clusters, key=lambda c: (-c.pixel_count, c.hex_color))
        kept: List[ColorClusterInfo] = []

        for c in ordered:
            if not kept:
                kept.append(c)
                continue

            # Never merge small intentional details unless nearly identical (Delta E < 3.5)
            c_lab = np.asarray(c.lab, dtype=np.float32)
            kept_labs = np.asarray([k.lab for k in kept], dtype=np.float32)
            des = delta_e_cie2000(kept_labs, c_lab[None, :])
            best_idx = int(np.argmin(des))
            min_de = float(des[best_idx])

            effective_tol = min(tol, 3.5) if c.is_small_detail else tol
            # Also protect low-confidence distinct regions from over-aggressive merging
            if c.confidence_level == ConfidenceLevel.LOW and not c.is_anti_aliased_candidate:
                effective_tol = min(effective_tol, tol * 0.7)
            # Protect pure white foreground details against off-white paper/backgrounds
            # and protect distinct chromatic hues (e.g. cyan vs lavender/pink neon cores)
            k_lab = kept[best_idx].lab
            c_chroma = float((c.lab[1] ** 2 + c.lab[2] ** 2) ** 0.5)
            k_chroma = float((k_lab[1] ** 2 + k_lab[2] ** 2) ** 0.5)
            is_both_dark_ink = c.lab[0] < 18.0 and k_lab[0] < 18.0 and c_chroma < 14.0 and k_chroma < 14.0
            if is_both_dark_ink:
                effective_tol = max(effective_tol, 6.2)
            elif (
                c.lab[0] > 90.0
                and k_lab[0] > 90.0
                and abs(c.lab[0] - k_lab[0]) >= 1.8
                and c_chroma < 10.0
                and k_chroma < 10.0
            ):
                effective_tol = min(effective_tol, 0.75)
            elif c_chroma >= 7.0 and k_chroma >= 7.0:
                hue_cos = (c.lab[1] * k_lab[1] + c.lab[2] * k_lab[2]) / (c_chroma * k_chroma)
                if hue_cos < 0.70:
                    effective_tol = min(effective_tol, 2.5)

            if min_de < effective_tol:
                # Merge pixel count into dominant anchor
                kept[best_idx].pixel_count += c.pixel_count
            else:
                kept.append(c)

        total_px = max(1, sum(k.pixel_count for k in kept))
        for k in kept:
            k.pixel_fraction = float(k.pixel_count / total_px)

        return kept

    def _consolidate_weak_boundaries(
        self,
        label_map: np.ndarray,
        lab_img: np.ndarray,
        clusters: List[ColorClusterInfo],
        orig_analysis: ColorAnalysisResult,
    ) -> Tuple[np.ndarray, List[ColorClusterInfo]]:
        """Merge touching clusters whose shared boundary has weak LAB gradient (mottling/texture/glow)."""
        if len(clusters) <= 2:
            return label_map, clusters

        # Compute LAB gradient magnitude once
        lab_f = lab_img.astype(np.float32)
        gx = cv2.Scharr(lab_f, cv2.CV_32F, 1, 0) / 16.0
        gy = cv2.Scharr(lab_f, cv2.CV_32F, 0, 1) / 16.0
        grad = np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))

        # Find horizontal & vertical touching label pairs
        h_diff = (label_map[:, :-1] != label_map[:, 1:]) & (label_map[:, :-1] >= 0) & (label_map[:, 1:] >= 0)
        v_diff = (label_map[:-1, :] != label_map[1:, :]) & (label_map[:-1, :] >= 0) & (label_map[1:, :] >= 0)

        a_h = label_map[:, :-1][h_diff]
        b_h = label_map[:, 1:][h_diff]
        g_h = 0.5 * (grad[:, :-1][h_diff] + grad[:, 1:][h_diff])

        a_v = label_map[:-1, :][v_diff]
        b_v = label_map[1:, :][v_diff]
        g_v = 0.5 * (grad[:-1, :][v_diff] + grad[1:, :][v_diff])

        if a_h.size == 0 and a_v.size == 0:
            return label_map, clusters

        pa = np.concatenate([a_h, a_v])
        pb = np.concatenate([b_h, b_v])
        pg = np.concatenate([g_h, g_v])

        # Canonicalize (min_id, max_id)
        p_lo = np.minimum(pa, pb)
        p_hi = np.maximum(pa, pb)
        pair_keys = (p_lo.astype(np.int64) << 20) | p_hi.astype(np.int64)
        uniq_pairs, inv, pair_cnts = np.unique(pair_keys, return_inverse=True, return_counts=True)

        # Compute mean boundary gradient per touching pair
        grad_sums = np.bincount(inv, weights=pg, minlength=uniq_pairs.shape[0])
        mean_grads = grad_sums / np.maximum(1, pair_cnts)

        # Current pixel counts and LAB centers
        id_to_c = {c.cluster_id: c for c in clusters}
        counts = {c.cluster_id: int(np.count_nonzero(label_map == c.cluster_id)) for c in clusters}

        # Union-find / parent mapping ordered by weakest boundary + lowest Delta E
        is_gradient_art = orig_analysis.gradient_likelihood >= 0.45
        max_de_merge = 5.8 if is_gradient_art else (9.5 if orig_analysis.mean_local_lab_variation > 2.0 else 8.2)
        candidates: List[Tuple[float, int, int]] = []

        for idx, pk in enumerate(uniq_pairs.tolist()):
            if pair_cnts[idx] < 8:
                continue
            cid_a = int(pk >> 20)
            cid_b = int(pk & ((1 << 20) - 1))
            if cid_a not in id_to_c or cid_b not in id_to_c:
                continue
            ca, cb = id_to_c[cid_a], id_to_c[cid_b]
            min_cnt = min(counts.get(cid_a, 0), counts.get(cid_b, 0))
            max_cnt = max(counts.get(cid_a, 0), counts.get(cid_b, 0))

            # Never merge crisp white/light-gray highlights or grid lines across distinct luminance steps
            ca_c = float((ca.lab[1] ** 2 + ca.lab[2] ** 2) ** 0.5)
            cb_c = float((cb.lab[1] ** 2 + cb.lab[2] ** 2) ** 0.5)
            if (
                ca_c < 12.0
                and cb_c < 12.0
                and abs(ca.lab[0] - cb.lab[0]) >= (1.8 if (ca.lab[0] > 90.0 and cb.lab[0] > 90.0) else 3.2)
                and (ca.lab[0] > 72.0 or cb.lab[0] > 72.0 or min_cnt >= 100)
            ):
                continue
            # Never merge distinct chromatic hues (e.g. cyan neon vs lavender/pink highlights)
            if ca_c >= 7.0 and cb_c >= 7.0:
                hue_cos = (ca.lab[1] * cb.lab[1] + ca.lab[2] * cb.lab[2]) / (ca_c * cb_c)
                if hue_cos < 0.72:
                    continue

            de = float(delta_e_cie2000(np.asarray(ca.lab, np.float32), np.asarray(cb.lab, np.float32)))
            m_grad = float(mean_grads[idx])
            smaller_c = ca if counts.get(cid_a, 0) <= counts.get(cid_b, 0) else cb
            if is_gradient_art:
                is_weak_mottle = m_grad < 6.8 and de < max_de_merge
                is_minor_halo = (
                    not smaller_c.is_small_detail
                    and min_cnt < 0.008 * label_map.size
                    and max_cnt >= 6 * max(1, min_cnt)
                    and m_grad < 7.2
                    and de < 6.8
                )
            else:
                is_weak_mottle = (m_grad < 8.5 and de < max_de_merge) or (de < 5.0 and m_grad < 11.5)
                is_minor_halo = (
                    not smaller_c.is_small_detail
                    and min_cnt < 0.012 * label_map.size
                    and max_cnt >= 5 * max(1, min_cnt)
                    and m_grad < 9.0
                    and de < 10.5
                )
            if is_weak_mottle or is_minor_halo:
                candidates.append((de + 0.4 * m_grad, cid_a, cid_b))

        if not candidates:
            return label_map, clusters

        candidates.sort()
        parent: Dict[int, int] = {c.cluster_id: c.cluster_id for c in clusters}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        max_pair_de = 7.2 if is_gradient_art else 12.5
        for _, cid_a, cid_b in candidates:
            ra, rb = find(cid_a), find(cid_b)
            if ra == rb:
                continue
            ca, cb = id_to_c[ra], id_to_c[rb]
            ra_c = float((ca.lab[1] ** 2 + ca.lab[2] ** 2) ** 0.5)
            rb_c = float((cb.lab[1] ** 2 + cb.lab[2] ** 2) ** 0.5)
            if ra_c >= 7.0 and rb_c >= 7.0:
                if (ca.lab[1] * cb.lab[1] + ca.lab[2] * cb.lab[2]) / (ra_c * rb_c) < 0.72:
                    continue
            anchor, child = (ra, rb) if counts.get(ra, 0) >= counts.get(rb, 0) else (rb, ra)
            pair_de = float(delta_e_cie2000(np.asarray(ca.lab, np.float32), np.asarray(cb.lab, np.float32)))
            if min(counts.get(ra, 0), counts.get(rb, 0)) >= 0.008 * label_map.size and pair_de >= 5.8:
                continue
            if pair_de <= max_pair_de:
                parent[child] = anchor
                counts[anchor] = counts.get(anchor, 0) + counts.get(child, 0)

        out = label_map.copy()
        remapped = False
        surviving_ids = set()
        for cid in list(parent.keys()):
            root = find(cid)
            surviving_ids.add(root)
            if root != cid:
                out[out == cid] = root
                remapped = True

        if not remapped:
            return label_map, clusters

        new_clusters = [c for c in clusters if c.cluster_id in surviving_ids]
        return out, new_clusters

    @staticmethod
    def _clean_boundary_whiskers(label_map: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
        """Remove single-pixel boundary whiskers (<=1 matching 4-neighbor, >=3 matching opposite label).

        Never erodes 2px-wide thin lines because thin-line pixels have 2 matching 4-neighbors.
        """
        h, w = label_map.shape
        if h < 3 or w < 3:
            return label_map
        out = label_map.copy()
        c = label_map[1:-1, 1:-1]
        u = label_map[:-2, 1:-1]
        d = label_map[2:, 1:-1]
        l = label_map[1:-1, :-2]
        r = label_map[1:-1, 2:]

        same_4 = (u == c).astype(np.int8) + (d == c).astype(np.int8) + (l == c).astype(np.int8) + (r == c).astype(np.int8)
        # Pixel is a 1px protrusion if same_4 <= 1 and at least 3 of 4 neighbors share one valid label
        protrusion = fg_mask[1:-1, 1:-1] & (c >= 0) & (same_4 <= 1)
        if not np.any(protrusion):
            return out

        ys, xs = np.where(protrusion)
        for yo, xo in zip(ys.tolist(), xs.tolist()):
            nbrs = [int(u[yo, xo]), int(d[yo, xo]), int(l[yo, xo]), int(r[yo, xo])]
            valid = [v for v in nbrs if v >= 0]
            if len(valid) < 3:
                continue
            # Check if any single neighbor occurs >= 3 times
            for v in set(valid):
                if valid.count(v) >= 3:
                    out[yo + 1, xo + 1] = v
                    break
        return out

    def _filter_speckles_preserving_details(
        self,
        label_map: np.ndarray,
        work_fg_mask: np.ndarray,
        clusters: List[ColorClusterInfo],
        scale_factor: int,
    ) -> np.ndarray:
        """Vectorized speckle removal that absorbs noisy speckles while preserving high-contrast details."""
        out = label_map.copy()
        h, w = out.shape
        area_scale = scale_factor * scale_factor
        # Scale minimum noise area cleanly with resolution so 1024px JPEG dust & boundary slivers are removed
        # while both compact high-contrast dots/beads AND delicate thin strokes (scales, feathers) survive.
        res_min = max(self.config.min_region_size, int(round(0.000038 * (h * w) / area_scale)))
        base_min = max(1, int(round(res_min * area_scale)))
        hc_min = max(1, int(round(max(self.config.preserve_high_contrast_min_pixels, 5 if min(h, w) >= 512 else 1) * area_scale)))

        lab_by_id = {c.cluster_id: np.asarray(c.lab, dtype=np.float32) for c in clusters}
        detail_ids = {c.cluster_id for c in clusters if c.is_small_detail}

        present_ids = [int(v) for v in np.unique(out) if v >= 0]
        if not present_ids:
            return out

        # Precompute 3x3 majority neighbor map for fast bulk absorption
        h, w = out.shape
        padded = np.pad(out, 1, mode="edge")
        nbr_stack = np.stack(
            [
                padded[:-2, :-2],
                padded[:-2, 1:-1],
                padded[:-2, 2:],
                padded[1:-1, :-2],
                padded[1:-1, 2:],
                padded[2:, :-2],
                padded[2:, 1:-1],
                padded[2:, 2:],
            ],
            axis=0,
        )

        for cid in present_ids:
            mask = (out == cid).astype(np.uint8)
            num_comp, comp_labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            if num_comp <= 1:
                continue

            min_keep = hc_min if cid in detail_ids else base_min
            areas = stats[:, cv2.CC_STAT_AREA]

            # Step A: Fast vectorized bulk removal of sub-hc_min dust (< hc_min px)
            dust_ids = np.where((np.arange(num_comp) > 0) & (areas < hc_min))[0]
            if dust_ids.size > 0:
                is_dust_lut = np.zeros(num_comp, dtype=bool)
                is_dust_lut[dust_ids] = True
                ys, xs = np.where(is_dust_lut[comp_labels])
                cands = nbr_stack[:, ys, xs]
                valid = (cands >= 0) & (cands != cid)
                has_valid = np.any(valid, axis=0)
                first_idx = np.argmax(valid, axis=0)
                out[ys, xs] = np.where(has_valid, cands[first_idx, np.arange(ys.size)], out[ys, xs])

            # Step B: Check medium-small components [hc_min, base_min) for high-contrast details/strokes
            mid_ids = np.where((np.arange(num_comp) > 0) & (areas >= hc_min) & (areas < base_min))[0]
            if mid_ids.size == 0:
                continue

            c_lab = lab_by_id.get(cid)
            if mid_ids.size <= 1500 and c_lab is not None:
                is_hi_res = min(h, w) >= 512
                for comp_id in mid_ids.tolist():
                    area = int(areas[comp_id])
                    bw_c = int(stats[comp_id, cv2.CC_STAT_WIDTH])
                    bh_c = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
                    x0 = max(0, int(stats[comp_id, cv2.CC_STAT_LEFT]) - 1)
                    y0 = max(0, int(stats[comp_id, cv2.CC_STAT_TOP]) - 1)
                    x1 = min(w, int(stats[comp_id, cv2.CC_STAT_LEFT] + bw_c) + 1)
                    y1 = min(h, int(stats[comp_id, cv2.CC_STAT_TOP] + bh_c) + 1)
                    patch_lbl = out[y0:y1, x0:x1]
                    patch_comp = comp_labels[y0:y1, x0:x1] == comp_id
                    nbr_vals = patch_lbl[(~patch_comp) & (patch_lbl >= 0)]
                    if nbr_vals.size == 0:
                        if area < hc_min:
                            out[y0:y1, x0:x1][patch_comp] = -1
                        continue
                    vals, cnts = np.unique(nbr_vals, return_counts=True)
                    dom_nbr = int(vals[int(np.argmax(cnts))])
                    fill_ratio = area / max(1, bw_c * bh_c)
                    is_valid_shape = (
                        (not is_hi_res)
                        or (min(bw_c, bh_c) >= 2 and fill_ratio >= 0.35)
                        or (max(bw_c, bh_c) >= 6 and area >= 8)
                    )
                    if dom_nbr in lab_by_id and area >= hc_min and is_valid_shape:
                        de = float(delta_e_cie2000(c_lab, lab_by_id[dom_nbr]))
                        if de >= 18.0 or (area >= min_keep and is_valid_shape):
                            continue
                    elif area >= min_keep and is_valid_shape:
                        continue
                    out[y0:y1, x0:x1][patch_comp] = dom_nbr
            else:
                bulk_ids = np.where((np.arange(num_comp) > 0) & (areas >= hc_min) & (areas < min_keep))[0]
                if bulk_ids.size == 0:
                    continue
                is_bulk_lut = np.zeros(num_comp, dtype=bool)
                is_bulk_lut[bulk_ids] = True
                ys, xs = np.where(is_bulk_lut[comp_labels])
                cands = nbr_stack[:, ys, xs]
                valid = (cands >= 0) & (cands != cid)
                has_valid = np.any(valid, axis=0)
                first_idx = np.argmax(valid, axis=0)
                out[ys, xs] = np.where(has_valid, cands[first_idx, np.arange(ys.size)], out[ys, xs])

        return out

    @staticmethod
    def _fill_trapped_backdrop_gaps(
        label_map: np.ndarray,
        orig_clean_rgb: np.ndarray,
        work_lab: np.ndarray,
        clusters: List[ColorClusterInfo],
        scale_factor: int,
    ) -> np.ndarray:
        """Eliminate thin trapped backdrop-color AA/ringing gap crevices between adjoining regions."""
        h, w = label_map.shape
        orig_h, orig_w = orig_clean_rgb.shape[:2]
        if h < 16 or w < 16:
            return label_map

        # Identify dominant border-touching canvas backdrop cluster (if any)
        valid_ids = [c.cluster_id for c in clusters]
        counts = {cid: int(np.count_nonzero(label_map == cid)) for cid in valid_ids}
        if not counts:
            return label_map
        bg_cid = max(counts.keys(), key=lambda cid: counts[cid])
        if counts[bg_cid] < 0.25 * (h * w):
            return label_map

        border_hits = (
            (int(np.mean(label_map[0, :] == bg_cid) >= 0.15))
            + (int(np.mean(label_map[-1, :] == bg_cid) >= 0.15))
            + (int(np.mean(label_map[:, 0] == bg_cid) >= 0.15))
            + (int(np.mean(label_map[:, -1] == bg_cid) >= 0.15))
        )
        if border_hits < 3:
            return label_map

        bg_cluster = next((c for c in clusters if c.cluster_id == bg_cid), None)
        if bg_cluster is None:
            return label_map
        bg_lab = np.asarray(bg_cluster.lab, dtype=np.float32)

        bg_mask = (label_map == bg_cid).astype(np.uint8)
        num_comp, comp_labels, stats, _ = cv2.connectedComponentsWithStats(bg_mask, connectivity=8)
        if num_comp <= 2:
            return label_map

        # Components touching outer image edges are genuine outer backdrop
        border_comp_ids = set(
            np.unique(
                np.concatenate(
                    [
                        comp_labels[0, :],
                        comp_labels[-1, :],
                        comp_labels[:, 0],
                        comp_labels[:, -1],
                    ]
                )
            ).tolist()
        )

        area_scale = float(max(1, scale_factor * scale_factor))
        max_gap_area_work = int(85.0 * area_scale)
        cand_ids = [
            cid
            for cid in range(1, num_comp)
            if cid not in border_comp_ids and int(stats[cid, cv2.CC_STAT_AREA]) <= max_gap_area_work
        ]
        if not cand_ids:
            return label_map

        dt_bg = cv2.distanceTransform(bg_mask, cv2.DIST_L2, 3)
        orig_lab = srgb_to_lab(orig_clean_rgb).astype(np.float32)
        lab_by_id = {c.cluster_id: np.asarray(c.lab, dtype=np.float32) for c in clusters if c.cluster_id != bg_cid}
        kernel3 = np.ones((3, 3), dtype=np.uint8)
        out = label_map.copy()

        for comp_id in cand_ids:
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            bw = int(stats[comp_id, cv2.CC_STAT_WIDTH])
            bh = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
            x_l = int(stats[comp_id, cv2.CC_STAT_LEFT])
            y_t = int(stats[comp_id, cv2.CC_STAT_TOP])
            x0, y0 = max(0, x_l - 1), max(0, y_t - 1)
            x1, y1 = min(w, x_l + bw + 1), min(h, y_t + bh + 1)

            patch_lbl = out[y0:y1, x0:x1]
            patch_comp = comp_labels[y0:y1, x0:x1] == comp_id
            dil = cv2.dilate(patch_comp.astype(np.uint8), kernel3) > 0
            ring_mask = dil & (~patch_comp)
            nbr_vals = patch_lbl[ring_mask]
            nbr_fg = [int(v) for v in np.unique(nbr_vals).tolist() if v >= 0 and v != bg_cid and v in lab_by_id]
            if not nbr_fg:
                continue

            area_orig = area / area_scale
            bw_orig = bw / float(scale_factor)
            bh_orig = bh / float(scale_factor)
            fill_ratio = area / max(1, bw * bh)
            max_dt_orig = float(np.max(dt_bg[y0:y1, x0:x1][patch_comp])) / float(scale_factor)

            # Sample authoritative original LAB values at this component's pixels
            # Use 20th-percentile distance (true core color) so anti-aliased perimeters of valid 3x3 dots aren't misjudged.
            ys_p, xs_p = np.where(patch_comp)
            gy = y0 + ys_p
            gx = x0 + xs_p
            oy = np.clip(gy // max(1, scale_factor), 0, orig_h - 1)
            ox = np.clip(gx // max(1, scale_factor), 0, orig_w - 1)
            orig_px_lab = orig_lab[oy, ox]
            px_bg_des = np.linalg.norm(orig_px_lab - bg_lab[None, :], axis=1)
            orig_de_med = float(np.median(px_bg_des))
            orig_de_core = float(np.percentile(px_bg_des, 20))

            # Genuine backdrop holes/dots inside a single foreground color must NEVER be removed unless
            # the original core pixels were clearly NOT backdrop (pure mid-tone AA dust).
            is_multi_seam_aa = (
                len(nbr_fg) >= 2
                and orig_de_med >= 6.5
                and (max_dt_orig <= 1.85 or area_orig <= 24.0 or fill_ratio < 0.55)
            )
            is_multi_seam_crack = (
                len(nbr_fg) >= 2
                and max_dt_orig <= 1.45
                and area_orig <= 32.0
                and (fill_ratio < 0.45 or min(bw_orig, bh_orig) <= 2.4)
            )
            is_single_aa_dust = (
                len(nbr_fg) == 1
                and orig_de_core >= 14.0
                and area_orig <= 10.0
                and max_dt_orig <= 1.25
            )
            if not (is_multi_seam_aa or is_multi_seam_crack or is_single_aa_dust):
                continue

            if len(nbr_fg) == 1:
                out[gy, gx] = nbr_fg[0]
            else:
                cand_arr = np.asarray([lab_by_id[v] for v in nbr_fg], dtype=np.float32)
                dists = np.linalg.norm(orig_px_lab[:, None, :] - cand_arr[None, :, :], axis=2)
                best_idx = np.argmin(dists, axis=1)
                out[gy, gx] = np.asarray(nbr_fg, dtype=np.int32)[best_idx]

        return out

    @staticmethod
    def _refine_upscaled_boundaries(
        label_map: np.ndarray,
        fg_mask: np.ndarray,
        clusters: List[ColorClusterInfo],
    ) -> np.ndarray:
        """Gentle 3x3 majority smoothing on interior label boundaries to eliminate stair-step artifacts."""
        h, w = label_map.shape
        if h < 3 or w < 3:
            return label_map

        # Only smooth pixels that differ from at least 5 of their 8 neighbors (strictly stair-step corners)
        out = label_map.copy()
        center = label_map[1:-1, 1:-1]
        nbrs = [
            label_map[:-2, :-2],
            label_map[:-2, 1:-1],
            label_map[:-2, 2:],
            label_map[1:-1, :-2],
            label_map[1:-1, 2:],
            label_map[2:, :-2],
            label_map[2:, 1:-1],
            label_map[2:, 2:],
        ]
        same_cnt = np.zeros_like(center, dtype=np.int32)
        for n in nbrs:
            same_cnt += (n == center).astype(np.int32)

        # A pixel with <= 2 matching neighbors out of 8 (but >= 0 foreground) is a jagged 1px tip/notch
        jagged = fg_mask[1:-1, 1:-1] & (center >= 0) & (same_cnt <= 2)
        ys, xs = np.where(jagged)
        for y_off, x_off in zip(ys, xs):
            y, x = int(y_off) + 1, int(x_off) + 1
            patch = label_map[y - 1 : y + 2, x - 1 : x + 2].ravel()
            valid = patch[patch >= 0]
            if valid.size == 0:
                continue
            vals, cnts = np.unique(valid, return_counts=True)
            best = int(vals[int(np.argmax(cnts))])
            if cnts.max() >= 5:
                out[y, x] = best
        return out

    @staticmethod
    def _recompute_authoritative_colors(
        label_map: np.ndarray,
        orig_clean_rgb: np.ndarray,
        orig_fg_mask: np.ndarray,
        clusters: List[ColorClusterInfo],
        scale_factor: int,
        orig_h: int,
        orig_w: int,
    ) -> Tuple[Dict[int, Tuple[int, int, int]], Dict[int, str], List[ColorClusterInfo]]:
        """Sample region colors back from the authoritative original image."""
        if scale_factor > 1:
            # Downsample label map back to original grid via nearest-center sampling
            ys = np.minimum(orig_h - 1, np.arange(orig_h))
            xs = np.minimum(orig_w - 1, np.arange(orig_w))
            sy = np.clip((ys * scale_factor + scale_factor // 2), 0, label_map.shape[0] - 1)
            sx = np.clip((xs * scale_factor + scale_factor // 2), 0, label_map.shape[1] - 1)
            orig_labels = label_map[np.ix_(sy, sx)]
        else:
            orig_labels = label_map

        present_ids = [int(v) for v in np.unique(label_map) if v >= 0]
        cluster_by_id = {c.cluster_id: c for c in clusters}
        cluster_rgb: Dict[int, Tuple[int, int, int]] = {}
        cluster_hex: Dict[int, str] = {}
        active: List[ColorClusterInfo] = []

        for cid in present_ids:
            c = cluster_by_id.get(cid)
            if c is None:
                continue
            m_orig = (orig_labels == cid) & orig_fg_mask
            if np.count_nonzero(m_orig) >= 3:
                med = np.median(orig_clean_rgb[m_orig], axis=0)
                rgb_t = (int(round(med[0])), int(round(med[1])), int(round(med[2])))
            else:
                rgb_t = c.rgb
            c.rgb = rgb_t
            c.hex_color = rgb_to_hex(rgb_t)
            c.pixel_count = int(np.count_nonzero(label_map == cid))
            cluster_rgb[cid] = rgb_t
            cluster_hex[cid] = c.hex_color
            active.append(c)

        active.sort(key=lambda c: (-c.pixel_count, c.hex_color))
        return cluster_rgb, cluster_hex, active

    @staticmethod
    def _assign_chunked(points: np.ndarray, centers: np.ndarray, chunk_size: int = 100_000) -> np.ndarray:
        n = points.shape[0]
        out = np.empty(n, dtype=np.int32)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            diff = points[start:end, None, :] - centers[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            out[start:end] = np.argmin(d2, axis=1).astype(np.int32)
        return out
