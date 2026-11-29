from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from .config import PipelineConfig, TracingMode
from .diagnostics import ColorClusterInfo


class AntiAliasingDetector:
    """Detects and resolves anti-aliased edge transition pixels without creating spurious color bands."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def clean_anti_aliasing(
        self,
        label_map: np.ndarray,
        lab_img: np.ndarray,
        fg_mask: np.ndarray,
        clusters: List[ColorClusterInfo],
        gradient_likelihood: float = 0.0,
        rgb_img: Optional[np.ndarray] = None,
        scale_factor: int = 1,
    ) -> Tuple[np.ndarray, int, Set[int]]:
        """Reassign anti-aliased boundary pixels & halo clusters to neighboring solid regions.

        Returns:
            (cleaned_label_map, aa_pixels_reassigned, removed_halo_cluster_ids)
        """
        if len(clusters) <= 1 or self.config.anti_aliasing_sensitivity <= 0.05:
            return label_map, 0, set()

        # Respect intentional shadows, neon glows, and soft gradients across modes
        if self.config.preserve_intentional_gradients and gradient_likelihood > 0.45:
            sensitivity_scale = 0.45 if self.config.mode in (TracingMode.COLOR_FIDELITY, TracingMode.PRECISION) else 0.60
        else:
            sensitivity_scale = 1.0

        sens = float(np.clip(self.config.anti_aliasing_sensitivity * sensitivity_scale, 0.0, 1.0))
        out_labels = label_map.copy()
        reassigned = 0
        removed_clusters: Set[int] = set()

        cluster_by_id: Dict[int, ColorClusterInfo] = {c.cluster_id: c for c in clusters}
        lab_centers: Dict[int, np.ndarray] = {
            c.cluster_id: np.asarray(c.lab, dtype=np.float32) for c in clusters
        }
        rgb_centers: Dict[int, np.ndarray] = {
            c.cluster_id: np.asarray(c.rgb, dtype=np.float32) for c in clusters
        }

        # Step 1: Identify AA halo clusters disjoint from solid anchor clusters
        halo_candidates = {
            c.cluster_id
            for c in clusters
            if c.is_anti_aliased_candidate
            or (c.pixel_fraction < 0.035 and c.edge_overlap_ratio > 0.76 and c.nearest_cluster_delta_e < 32.0)
            or (c.pixel_fraction < 0.020 and c.edge_overlap_ratio > 0.70 and c.nearest_cluster_delta_e < 28.0)
        }
        solid_ids = [
            c.cluster_id
            for c in clusters
            if c.cluster_id not in halo_candidates
            and (
                c.pixel_fraction >= 0.008
                or (c.edge_overlap_ratio < 0.35 and c.pixel_count >= max(300, self.config.min_region_size * 10))
            )
            and c.pixel_count >= max(16, self.config.min_region_size)
        ]
        direct_remap: Dict[int, int] = {}
        mid_halo_clusters: Set[int] = set()

        if len(solid_ids) >= 2:
            k_er = min(5, 2 * max(1, int(scale_factor)) + 1)
            er_kernel = np.ones((k_er, k_er), dtype=np.uint8)
            for c in clusters:
                if c.cluster_id not in halo_candidates:
                    continue
                # Protect genuine thin stripes, eyes, or shadow bands whose interior core ratio is high
                if c.edge_overlap_ratio < 0.88:
                    m_c = (out_labels == c.cluster_id).astype(np.uint8)
                    px_c = int(np.count_nonzero(m_c))
                    if px_c > 0:
                        er3 = cv2.erode(m_c, er_kernel)
                        core_ratio = float(np.count_nonzero(er3)) / px_c
                        if core_ratio >= (0.14 if gradient_likelihood > 0.45 else 0.22):
                            continue
                # On gradient/shadow/glow artwork, never erase shadows/glows with real interior core
                if gradient_likelihood > 0.45 and c.pixel_fraction >= 0.004:
                    m_c = (out_labels == c.cluster_id).astype(np.uint8)
                    px_c = int(np.count_nonzero(m_c))
                    if px_c > 0 and (float(np.count_nonzero(cv2.erode(m_c, er_kernel))) / px_c) >= 0.08:
                        continue
                match = self._find_collinear_blend_pair(c, solid_ids, lab_centers, rgb_centers, sens)
                if match is not None:
                    a_id, b_id, t = match
                    # Only collapse larger edge-blend clusters (>3% fg) when strongly supported by larger anchors
                    a_px = cluster_by_id[a_id].pixel_count
                    b_px = cluster_by_id[b_id].pixel_count
                    if c.pixel_fraction >= 0.035 and max(a_px, b_px) < 2.2 * c.pixel_count:
                        continue
                    # Protect truly disjoint neutral/contrasting standalone lines (e.g. gray grid on white)
                    ys_c, xs_c = np.where(out_labels == c.cluster_id)
                    c_chroma = float((c.lab[1] ** 2 + c.lab[2] ** 2) ** 0.5)
                    if ys_c.size > 0 and (c.nearest_cluster_delta_e >= 8.0 or c_chroma < 10.0):
                        pad = max(2, int(scale_factor) + 1)
                        y0 = max(0, int(ys_c.min()) - pad)
                        y1 = min(out_labels.shape[0], int(ys_c.max()) + pad + 1)
                        x0 = max(0, int(xs_c.min()) - pad)
                        x1 = min(out_labels.shape[1], int(xs_c.max()) + pad + 1)
                        sub_lbl = out_labels[y0:y1, x0:x1]
                        dil_k = np.ones((2 * pad + 1, 2 * pad + 1), dtype=np.uint8)
                        m_sub = sub_lbl == c.cluster_id
                        dil_a = cv2.dilate((sub_lbl == a_id).astype(np.uint8), dil_k) > 0
                        dil_b = cv2.dilate((sub_lbl == b_id).astype(np.uint8), dil_k) > 0
                        both_frac = float(np.count_nonzero(m_sub & dil_a & dil_b)) / float(ys_c.size)
                        if both_frac < 0.12:
                            continue
                    removed_clusters.add(c.cluster_id)
                    if t < 0.18:
                        direct_remap[c.cluster_id] = a_id
                    elif t > 0.82:
                        direct_remap[c.cluster_id] = b_id
                    else:
                        mid_halo_clusters.add(c.cluster_id)
                elif (
                    c.edge_overlap_ratio >= 0.90
                    and c.pixel_fraction < 0.005
                    and not c.is_small_detail
                    and not (gradient_likelihood > 0.45 and c.nearest_cluster_delta_e >= 6.0)
                ):
                    # Pure 3-way corner edge blend (90-100% edge overlap, <0.5% area)
                    removed_clusters.add(c.cluster_id)
                    mid_halo_clusters.add(c.cluster_id)
                elif (
                    scale_factor >= 2
                    and c.edge_overlap_ratio >= 0.84
                    and c.pixel_fraction < 0.018
                    and c.nearest_cluster_delta_e < 30.0
                    and not c.is_small_detail
                    and not (gradient_likelihood > 0.45 and c.nearest_cluster_delta_e >= 6.0)
                ):
                    # Zero-core 1px AA transition halo on 2x+ upscaled sharp edges
                    m_c = (out_labels == c.cluster_id).astype(np.uint8)
                    px_c = int(np.count_nonzero(m_c))
                    if px_c > 0:
                        core_r = float(np.count_nonzero(cv2.erode(m_c, er_kernel))) / px_c
                        if core_r < 0.06:
                            removed_clusters.add(c.cluster_id)
                            mid_halo_clusters.add(c.cluster_id)

        # Direct remap near-endpoint clusters first (preserves 100% of thin lines & removes pale halos)
        for src_id, dst_id in direct_remap.items():
            m = out_labels == src_id
            cnt = int(np.count_nonzero(m))
            if cnt > 0:
                out_labels[m] = dst_id
                reassigned += cnt

        # Reassign mid-blend halo clusters to nearest spatial+perceptual solid neighbor
        if mid_halo_clusters:
            halo_mask = np.isin(out_labels, list(mid_halo_clusters))
            if np.any(halo_mask):
                out_labels, n_halo = self._reassign_pixels_to_solid_neighbors(
                    out_labels, lab_img, halo_mask, removed_clusters, lab_centers
                )
                reassigned += n_halo

        # Step 2: Reassign spurious wrong-hue 1px AA filaments sitting on A/B transitions without a core,
        #         then clean isolated 1-pixel edge-blend dots (same_4 == 0).
        h, w = out_labels.shape
        if h >= 3 and w >= 3 and sens >= 0.3:
            reassigned += self._clean_spurious_edge_filaments(
                out_labels, lab_img, rgb_img, fg_mask, lab_centers, rgb_centers, sens, scale_factor=scale_factor
            )
            reassigned_edge = self._clean_thin_edge_blends(out_labels, lab_img, fg_mask, lab_centers, sens)
            reassigned += reassigned_edge

        return out_labels, reassigned, removed_clusters

    @staticmethod
    def _find_collinear_blend_pair(
        cand: ColorClusterInfo,
        solid_ids: List[int],
        lab_centers: Dict[int, np.ndarray],
        rgb_centers: Dict[int, np.ndarray],
        sens: float,
    ) -> Optional[Tuple[int, int, float]]:
        """Return (a_id, b_id, t) if candidate cluster lies on sRGB or LAB linear blend [A, B]."""
        p_lab = lab_centers[cand.cluster_id]
        p_rgb = rgb_centers[cand.cluster_id]
        tol_lab = 6.5 + 7.5 * sens
        tol_rgb = 14.0 + 12.0 * sens
        n = len(solid_ids)
        best_match: Optional[Tuple[int, int, float]] = None
        best_score = 1e9

        for i in range(n):
            a_id = solid_ids[i]
            if a_id == cand.cluster_id:
                continue
            a_lab = lab_centers[a_id]
            a_rgb = rgb_centers[a_id]
            for j in range(i + 1, n):
                b_id = solid_ids[j]
                if b_id == cand.cluster_id:
                    continue
                b_lab = lab_centers[b_id]
                b_rgb = rgb_centers[b_id]

                # 1. Check LAB collinearity
                ab_lab = b_lab - a_lab
                ab2_lab = float(np.dot(ab_lab, ab_lab))
                if ab2_lab < 100.0:  # Require at least Delta E >= 10 between A and B
                    continue
                t_lab = float(np.dot(p_lab - a_lab, ab_lab) / ab2_lab)
                min_t = 0.01 if cand.edge_overlap_ratio >= 0.55 else 0.04
                dist_lab = float(np.linalg.norm(p_lab - (a_lab + t_lab * ab_lab)))
                lab_ok = (min_t < t_lab < (1.0 - min_t)) and (dist_lab <= tol_lab)

                # 2. Check sRGB collinearity (raster anti-aliasing blends linearly in sRGB, curving in LAB!)
                ab_rgb = b_rgb - a_rgb
                ab2_rgb = float(np.dot(ab_rgb, ab_rgb))
                rgb_ok = False
                dist_rgb = 1e9
                t_rgb = t_lab
                if ab2_rgb >= 1600.0:  # >= 40 RGB units span
                    t_rgb = float(np.dot(p_rgb - a_rgb, ab_rgb) / ab2_rgb)
                    dist_rgb = float(np.linalg.norm(p_rgb - (a_rgb + t_rgb * ab_rgb)))
                    rgb_ok = (min_t < t_rgb < (1.0 - min_t)) and (dist_rgb <= tol_rgb)

                if lab_ok or rgb_ok:
                    # Prefer tighter match (normalized by tolerance)
                    norm_score = min(dist_lab / tol_lab, dist_rgb / tol_rgb)
                    if norm_score < best_score:
                        best_score = norm_score
                        t_use = t_rgb if (rgb_ok and not lab_ok) else t_lab
                        best_match = (a_id, b_id, t_use)
        return best_match

    @staticmethod
    def _reassign_pixels_to_solid_neighbors(
        labels: np.ndarray,
        lab_img: np.ndarray,
        target_mask: np.ndarray,
        excluded_ids: Set[int],
        lab_centers: Dict[int, np.ndarray],
    ) -> Tuple[np.ndarray, int]:
        """Assign masked pixels to the perceptually closest valid adjacent label."""
        h, w = labels.shape
        out = labels.copy()
        ys, xs = np.where(target_mask)
        count = 0

        # Iterative propagation (up to 3 passes for 2-3px wide AA ramps)
        remaining = np.ones(len(ys), dtype=bool)
        for _ in range(3):
            if not np.any(remaining):
                break
            changed_this_pass = False
            next_labels = out.copy()
            for idx in np.where(remaining)[0]:
                y, x = int(ys[idx]), int(xs[idx])
                y0, y1 = max(0, y - 2), min(h, y + 3)
                x0, x1 = max(0, x - 2), min(w, x + 3)
                patch = out[y0:y1, x0:x1]
                valid = [int(v) for v in np.unique(patch) if v >= 0 and v not in excluded_ids]
                if not valid:
                    continue
                px_lab = lab_img[y, x]
                best_lbl = min(valid, key=lambda v: float(np.linalg.norm(px_lab - lab_centers[v])))
                best_d = float(np.linalg.norm(px_lab - lab_centers[best_lbl]))
                # Never jump across huge color gap (>25 LAB) if another global solid cluster is much closer
                if best_d > 25.0:
                    continue
                next_labels[y, x] = best_lbl
                remaining[idx] = False
                count += 1
                changed_this_pass = True
            out = next_labels
            if not changed_this_pass:
                break

        # Any leftover still in excluded_ids -> snap globally in LAB to nearest non-excluded cluster
        valid_global = [cid for cid in lab_centers if cid not in excluded_ids]
        if valid_global and np.any(remaining):
            c_arr = np.asarray([lab_centers[cid] for cid in valid_global], dtype=np.float32)
            for idx in np.where(remaining)[0]:
                y, x = int(ys[idx]), int(xs[idx])
                px_lab = lab_img[y, x]
                dists = np.linalg.norm(c_arr - px_lab[None, :], axis=1)
                out[y, x] = valid_global[int(np.argmin(dists))]
                count += 1

        return out, count

    @staticmethod
    def _clean_spurious_edge_filaments(
        labels: np.ndarray,
        lab_img: np.ndarray,
        rgb_img: Optional[np.ndarray],
        fg_mask: np.ndarray,
        lab_centers: Dict[int, np.ndarray],
        rgb_centers: Dict[int, np.ndarray],
        sens: float,
        scale_factor: int = 1,
    ) -> int:
        """Reassign wrong-hue AA boundary filaments (lacking a solid core block) back to A/B neighbors."""
        h, w = labels.shape
        core_k = min(4, max(3, int(scale_factor) + 2))
        if h < core_k + 3 or w < core_k + 3:
            return 0

        # Fast vectorized detection of pixels belonging to any (core_k x core_k) uniform block of their own label
        base = labels[: h - core_k + 1, : w - core_k + 1]
        same_blk = base >= 0
        for dy in range(core_k):
            for dx in range(core_k):
                if dy == 0 and dx == 0:
                    continue
                same_blk &= labels[dy : h - core_k + 1 + dy, dx : w - core_k + 1 + dx] == base
        has_core = np.zeros_like(fg_mask, dtype=bool)
        for dy in range(core_k):
            for dx in range(core_k):
                has_core[dy : h - core_k + 1 + dy, dx : w - core_k + 1 + dx] |= same_blk

        # Candidate boundary pixels: foreground, no solid core block, and adjacent to a different label,
        # PLUS vectorized 3-label check (at least 2 distinct other valid labels among ±win_r neighbors)
        # so simple 2-color curves never enter the Python loop!
        win_r = max(3, int(scale_factor) + 2)
        pad_l = np.pad(labels, win_r, mode="edge")
        c = pad_l[win_r:-win_r, win_r:-win_r]
        offsets = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-win_r, 0), (win_r, 0), (0, -win_r), (0, win_r),
            (-win_r, -win_r), (-win_r, win_r), (win_r, -win_r), (win_r, win_r),
        ]
        # Track first other label seen at each pixel; check if any second neighbor differs from both c and first_other
        first_other = np.full_like(c, -1)
        has_two_others = np.zeros_like(fg_mask, dtype=bool)
        for dy, dx in offsets:
            nb = pad_l[win_r + dy : pad_l.shape[0] - win_r + dy, win_r + dx : pad_l.shape[1] - win_r + dx]
            is_diff = (nb >= 0) & (nb != c)
            has_two_others |= is_diff & (first_other >= 0) & (nb != first_other)
            first_other = np.where((first_other < 0) & is_diff, nb, first_other)

        cand = fg_mask & (c >= 0) & (~has_core) & has_two_others
        if not np.any(cand):
            return 0

        ys, xs = np.where(cand)
        tol_lab = 9.0 + 5.0 * sens
        tol_rgb = 18.0 + 10.0 * sens
        reassigned = 0
        out = labels.copy()

        for y, x in zip(ys.tolist(), xs.tolist()):
            if y <= 0 or y >= h - 1 or x <= 0 or x >= w - 1:
                continue
            cid = int(labels[y, x])
            y0, y1 = max(0, y - win_r), min(h, y + win_r + 1)
            x0, x1 = max(0, x - win_r), min(w, x + win_r + 1)
            patch = labels[y0:y1, x0:x1]
            # Require other labels that have spatial presence (>= 2px in 5x5) and differ from cid
            vals, cnts = np.unique(patch, return_counts=True)
            others = [int(v) for v, cnt in zip(vals.tolist(), cnts.tolist()) if v >= 0 and v != cid and cnt >= 2]
            if len(others) < 2:
                continue

            px_lab = lab_img[y, x]
            self_lab = lab_centers.get(cid)
            if self_lab is None:
                continue
            d_self_lab = float(np.linalg.norm(px_lab - self_lab))
            px_rgb = rgb_img[y, x].astype(np.float32) if rgb_img is not None else None
            self_rgb = rgb_centers.get(cid) if rgb_img is not None else None
            d_self_rgb = float(np.linalg.norm(px_rgb - self_rgb)) if (px_rgb is not None and self_rgb is not None) else 0.0

            best_target = -1
            best_chord_score = 1e9
            n_oth = len(others)
            for i in range(n_oth):
                a_id = others[i]
                a_lab = lab_centers.get(a_id)
                if a_lab is None:
                    continue
                for j in range(i + 1, n_oth):
                    b_id = others[j]
                    b_lab = lab_centers.get(b_id)
                    if b_lab is None:
                        continue
                    ab_lab = b_lab - a_lab
                    ab2_lab = float(np.dot(ab_lab, ab_lab))
                    if ab2_lab < 324.0:  # Require Delta E >= 18 between A and B
                        continue
                    t_lab = float(np.dot(px_lab - a_lab, ab_lab) / ab2_lab)
                    lab_hit = False
                    d_lab = 1e9
                    if 0.04 <= t_lab <= 0.96:
                        d_lab = float(np.linalg.norm(px_lab - (a_lab + t_lab * ab_lab)))
                        if d_lab <= tol_lab and d_lab < d_self_lab * 0.72:
                            lab_hit = True

                    rgb_hit = False
                    d_rgb = 1e9
                    if px_rgb is not None:
                        a_rgb = rgb_centers.get(a_id)
                        b_rgb = rgb_centers.get(b_id)
                        if a_rgb is not None and b_rgb is not None:
                            ab_rgb = b_rgb - a_rgb
                            ab2_rgb = float(np.dot(ab_rgb, ab_rgb))
                            if ab2_rgb >= 2500.0:
                                t_rgb = float(np.dot(px_rgb - a_rgb, ab_rgb) / ab2_rgb)
                                if 0.04 <= t_rgb <= 0.96:
                                    d_rgb = float(np.linalg.norm(px_rgb - (a_rgb + t_rgb * ab_rgb)))
                                    if d_rgb <= tol_rgb and d_rgb < d_self_rgb * 0.65:
                                        rgb_hit = True

                    if lab_hit or rgb_hit:
                        score = min(d_lab / tol_lab, d_rgb / tol_rgb)
                        if score < best_chord_score:
                            best_chord_score = score
                            da = float(np.linalg.norm(px_lab - a_lab))
                            db = float(np.linalg.norm(px_lab - b_lab))
                            best_target = a_id if da <= db else b_id

            if best_target >= 0 and best_target != cid:
                out[y, x] = best_target
                reassigned += 1

        if reassigned > 0:
            labels[:] = out
        return reassigned

    @staticmethod
    def _clean_thin_edge_blends(
        labels: np.ndarray,
        lab_img: np.ndarray,
        fg_mask: np.ndarray,
        lab_centers: Dict[int, np.ndarray],
        sens: float,
    ) -> int:
        """Replace isolated 1-pixel edge-blend pixels sitting between two different solid neighbors."""
        h, w = labels.shape
        center = labels[1:-1, 1:-1]
        up = labels[:-2, 1:-1]
        down = labels[2:, 1:-1]
        left = labels[1:-1, :-2]
        right = labels[1:-1, 2:]

        # Count 4-neighbors matching center
        same_4 = (
            (up == center).astype(np.int32)
            + (down == center).astype(np.int32)
            + (left == center).astype(np.int32)
            + (right == center).astype(np.int32)
        )
        # Pixel is completely isolated or 1px thin filament of a different color strictly between two solid regions
        # Be very conservative so genuine 1px thin lines (which have 2 opposite same-label neighbors) are PRESERVED!
        # Only target pixels with 0 same-label 4-neighbors where opposite neighbors are valid solid regions.
        isolated = fg_mask[1:-1, 1:-1] & (center >= 0) & (same_4 == 0)
        if not np.any(isolated):
            return 0

        ys, xs = np.where(isolated)
        reassigned = 0
        for y_off, x_off in zip(ys, xs):
            y, x = int(y_off) + 1, int(x_off) + 1
            nbrs = [int(labels[y - 1, x]), int(labels[y + 1, x]), int(labels[y, x - 1]), int(labels[y, x + 1])]
            valid_nbrs = [v for v in nbrs if v >= 0]
            if not valid_nbrs:
                continue
            # Pick most frequent neighbor, tie-broken by LAB proximity
            px_lab = lab_img[y, x]
            counts: Dict[int, int] = {}
            for v in valid_nbrs:
                counts[v] = counts.get(v, 0) + 1
            best_v = max(
                counts.keys(),
                key=lambda v: (counts[v], -float(np.linalg.norm(px_lab - lab_centers[v]))),
            )
            if best_v != labels[y, x]:
                labels[y, x] = best_v
                reassigned += 1

        return reassigned
