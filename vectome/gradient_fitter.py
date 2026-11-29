from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .color_segmenter import SegmentationResult
from .color_utils import rgb_to_hex, rgb_to_hsv_array, srgb_to_lab
from .config import PipelineConfig
from .diagnostics import ColorAnalysisResult, ColorClusterInfo, ConfidenceLevel


@dataclass
class SVGGradient:
    """SVG linear or radial gradient definition in 1x canvas coordinates."""

    grad_id: str
    kind: str  # "linear" or "radial"
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 1.0
    y2: float = 0.0
    cx: float = 0.5
    cy: float = 0.5
    r: float = 0.5
    stops: List[Tuple[float, str]] = field(default_factory=list)


class GradientFitter:
    """Detects smooth shaded / metallic / neon components and replaces staircase bands with SVG gradients."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def fit(
        self,
        seg: SegmentationResult,
        work_rgba: np.ndarray,
        orig_analysis: ColorAnalysisResult,
    ) -> Tuple[SegmentationResult, Dict[int, SVGGradient]]:
        if (
            not self.config.preserve_intentional_gradients
            or orig_analysis.gradient_likelihood < 0.42
            or len(seg.clusters) < 3
        ):
            return seg, {}

        try:
            from sklearn.linear_model import Ridge  # type: ignore
        except Exception:
            return seg, {}

        lbl = seg.label_map
        h, w = lbl.shape
        scale = float(max(1, seg.scale_factor))
        work_rgb = work_rgba[:, :, :3]
        work_lab = srgb_to_lab(work_rgb)

        # Compute boundary gradients across touching label pairs
        gx = cv2.Scharr(work_lab, cv2.CV_32F, 1, 0) / 16.0
        gy = cv2.Scharr(work_lab, cv2.CV_32F, 0, 1) / 16.0
        gmag = np.sqrt(np.sum(gx * gx + gy * gy, axis=-1))

        h_diff = (lbl[:, :-1] != lbl[:, 1:]) & (lbl[:, :-1] >= 0) & (lbl[:, 1:] >= 0)
        v_diff = (lbl[:-1, :] != lbl[1:, :]) & (lbl[:-1, :] >= 0) & (lbl[1:, :] >= 0)
        if not np.any(h_diff) and not np.any(v_diff):
            return seg, {}

        pa = np.concatenate([lbl[:, :-1][h_diff], lbl[:-1, :][v_diff]])
        pb = np.concatenate([lbl[:, 1:][h_diff], lbl[1:, :][v_diff]])
        pg = np.concatenate(
            [
                0.5 * (gmag[:, :-1][h_diff] + gmag[:, 1:][h_diff]),
                0.5 * (gmag[:-1, :][v_diff] + gmag[1:, :][v_diff]),
            ]
        )

        p_lo = np.minimum(pa, pb)
        p_hi = np.maximum(pa, pb)
        keys = (p_lo.astype(np.int64) << 20) | p_hi.astype(np.int64)
        uniq_keys, inv, pair_cnts = np.unique(keys, return_inverse=True, return_counts=True)
        mean_grads = np.bincount(inv, weights=pg, minlength=len(uniq_keys)) / np.maximum(1, pair_cnts)

        # Exclude dominant canvas backdrop so independent shaded shapes never glue through white paper
        cluster_counts = {c.cluster_id: int(np.count_nonzero(lbl == c.cluster_id)) for c in seg.clusters}
        total_px = float(max(1, h * w))
        neighbor_deg: Dict[int, int] = {c.cluster_id: 0 for c in seg.clusters}
        min_pair_px = max(8, int(10 * scale))
        for k, cnt in zip(uniq_keys.tolist(), pair_cnts.tolist()):
            if cnt >= min_pair_px:
                a, b = int(k >> 20), int(k & ((1 << 20) - 1))
                if a in neighbor_deg and b in neighbor_deg:
                    neighbor_deg[a] += 1
                    neighbor_deg[b] += 1

        excluded_cids = {
            cid
            for cid, cnt in cluster_counts.items()
            if cnt >= 0.25 * total_px and neighbor_deg.get(cid, 0) >= 3
        }

        c_lab = {c.cluster_id: np.asarray(c.lab, dtype=np.float32) for c in seg.clusters}
        parent = {c.cluster_id: c.cluster_id for c in seg.clusters}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for k, m_g, cnt in zip(uniq_keys.tolist(), mean_grads.tolist(), pair_cnts.tolist()):
            if cnt < min_pair_px or m_g >= 10.5:
                continue
            a, b = int(k >> 20), int(k & ((1 << 20) - 1))
            if a in excluded_cids or b in excluded_cids:
                continue
            if a not in c_lab or b not in c_lab:
                continue
            la, lb = c_lab[a], c_lab[b]
            de76 = float(np.linalg.norm(la - lb))
            if de76 > 20.0:
                continue
            ca_c = float(np.hypot(float(la[1]), float(la[2])))
            cb_c = float(np.hypot(float(lb[1]), float(lb[2])))
            if ca_c >= 8.0 and cb_c >= 8.0:
                hue_cos = (float(la[1]) * float(lb[1]) + float(la[2]) * float(lb[2])) / (ca_c * cb_c)
                if hue_cos < 0.65:
                    continue
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        groups: Dict[int, List[int]] = {}
        for c in seg.clusters:
            groups.setdefault(find(c.cluster_id), []).append(c.cluster_id)

        out_lbl = lbl.copy()
        new_cluster_rgb = dict(seg.cluster_rgb)
        new_cluster_hex = dict(seg.cluster_hex)
        gradient_map: Dict[int, SVGGradient] = {}
        next_cid = max((c.cluster_id for c in seg.clusters), default=0) + 1
        grad_seq = 0
        min_cc_area = int(180 * scale * scale)
        stops_t = [0.0, 0.25, 0.50, 0.75, 1.0]

        for members in groups.values():
            if len(members) < 2:
                continue
            mask = np.isin(out_lbl, members).astype(np.uint8)
            n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for ci in range(1, n_cc):
                area_work = int(stats[ci, cv2.CC_STAT_AREA])
                if area_work < min_cc_area:
                    continue
                x0, y0, bw, bh = int(stats[ci, 0]), int(stats[ci, 1]), int(stats[ci, 2]), int(stats[ci, 3])
                if bw < 6 or bh < 6:
                    continue
                sub_cc = cc[y0 : y0 + bh, x0 : x0 + bw] == ci
                sub_lbl = out_lbl[y0 : y0 + bh, x0 : x0 + bw]
                u_members = [int(v) for v in np.unique(sub_lbl[sub_cc]) if v >= 0]
                if len(u_members) < 2:
                    continue

                # Erode 1px so boundary AA does not pull gradient endpoints
                er_k = np.ones((3, 3), dtype=np.uint8)
                interior = cv2.erode(sub_cc.astype(np.uint8), er_k) > 0
                sample_mask = interior if int(np.count_nonzero(interior)) >= 64 else sub_cc
                ys, xs = np.where(sample_mask)
                if ys.size < 32:
                    continue

                step = max(1, ys.size // 8000)
                sy = ys[::step]
                sx = xs[::step]
                X_norm = np.column_stack([sx.astype(np.float32) / float(bw), sy.astype(np.float32) / float(bh)])
                Y_rgb = work_rgb[y0 + sy, x0 + sx].astype(np.float32)

                # Current flat-band error on exact same interior sample
                seg_pred = np.zeros_like(Y_rgb)
                s_lbls = sub_lbl[sy, sx]
                for mid in u_members:
                    mm = s_lbls == mid
                    if np.any(mm):
                        seg_pred[mm] = new_cluster_rgb[mid]
                abs_flat = np.abs(Y_rgb - seg_pred)
                mae_flat = float(np.mean(abs_flat))
                p90_flat = float(np.percentile(np.max(abs_flat, axis=1), 90))

                # 1. Fit Linear Gradient via sklearn Ridge + SVD principal color direction
                reg = Ridge(alpha=1.0).fit(X_norm, Y_rgb)
                _, _, vt = np.linalg.svd(reg.coef_, full_matrices=False)
                dir_v = vt[0]
                proj = X_norm @ dir_v
                p0 = float(np.percentile(proj, 2))
                p1 = float(np.percentile(proj, 98))
                if abs(p1 - p0) < 1e-4:
                    continue

                t_lin = np.clip((proj - p0) / (p1 - p0), 0.0, 1.0)
                lin_stops_rgb = self._sample_stops(t_lin, Y_rgb, stops_t)
                lin_pred = np.column_stack([np.interp(t_lin, stops_t, lin_stops_rgb[:, ch]) for ch in range(3)])
                abs_lin = np.abs(Y_rgb - lin_pred)
                mae_lin = float(np.mean(abs_lin))
                p90_lin = float(np.percentile(np.max(abs_lin, axis=1), 90))

                # 2. Fit Radial Gradient around brightest/darkest core extremum
                luma = 0.299 * Y_rgb[:, 0] + 0.587 * Y_rgb[:, 1] + 0.114 * Y_rgb[:, 2]
                bright_q = float(np.percentile(luma, 85))
                dark_q = float(np.percentile(luma, 15))
                med_luma = float(np.median(luma))
                if (bright_q - med_luma) >= (med_luma - dark_q):
                    ext_mask = luma >= bright_q
                else:
                    ext_mask = luma <= dark_q
                cx_px = float(np.median(sx[ext_mask]))
                cy_px = float(np.median(sy[ext_mask]))
                d_rad = np.hypot(sx.astype(np.float32) - cx_px, sy.astype(np.float32) - cy_px)
                r_px = max(2.0, float(np.percentile(d_rad, 98)))
                t_rad = np.clip(d_rad / r_px, 0.0, 1.0)
                rad_stops_rgb = self._sample_stops(t_rad, Y_rgb, stops_t)
                rad_pred = np.column_stack([np.interp(t_rad, stops_t, rad_stops_rgb[:, ch]) for ch in range(3)])
                abs_rad = np.abs(Y_rgb - rad_pred)
                mae_rad = float(np.mean(abs_rad))
                p90_rad = float(np.percentile(np.max(abs_rad, axis=1), 90))

                if mae_lin <= mae_rad:
                    best_kind = "linear"
                    best_mae, best_p90, best_stops = mae_lin, p90_lin, lin_stops_rgb
                else:
                    best_kind = "radial"
                    best_mae, best_p90, best_stops = mae_rad, p90_rad, rad_stops_rgb

                span_rgb = float(np.linalg.norm(best_stops[-1] - best_stops[0]))
                rel_limit = 0.95 if len(u_members) >= 3 else 0.92
                if (
                    span_rgb < 16.0
                    or best_mae >= 12.5
                    or best_mae > mae_flat * rel_limit
                    or best_p90 > p90_flat + 6.0
                ):
                    continue

                pruned = self._prune_stops(stops_t, best_stops)
                gid = f"vectome_grad_{grad_seq}"
                grad_seq += 1

                if best_kind == "linear":
                    mx = float(np.mean(X_norm[:, 0]))
                    my = float(np.mean(X_norm[:, 1]))
                    pm = mx * float(dir_v[0]) + my * float(dir_v[1])
                    gx1 = (x0 + (mx + (p0 - pm) * float(dir_v[0])) * bw) / scale
                    gy1 = (y0 + (my + (p0 - pm) * float(dir_v[1])) * bh) / scale
                    gx2 = (x0 + (mx + (p1 - pm) * float(dir_v[0])) * bw) / scale
                    gy2 = (y0 + (my + (p1 - pm) * float(dir_v[1])) * bh) / scale
                    grad_obj = SVGGradient(
                        grad_id=gid,
                        kind="linear",
                        x1=gx1,
                        y1=gy1,
                        x2=gx2,
                        y2=gy2,
                        stops=pruned,
                    )
                else:
                    grad_obj = SVGGradient(
                        grad_id=gid,
                        kind="radial",
                        cx=(x0 + cx_px) / scale,
                        cy=(y0 + cy_px) / scale,
                        r=r_px / scale,
                        stops=pruned,
                    )

                avg_rgb_arr = np.clip(np.round(np.mean(Y_rgb, axis=0)), 0, 255).astype(np.uint8)
                avg_rgb = (int(avg_rgb_arr[0]), int(avg_rgb_arr[1]), int(avg_rgb_arr[2]))
                out_lbl[y0 : y0 + bh, x0 : x0 + bw][sub_cc] = next_cid
                new_cluster_rgb[next_cid] = avg_rgb
                new_cluster_hex[next_cid] = rgb_to_hex(avg_rgb)
                gradient_map[next_cid] = grad_obj
                next_cid += 1

        if not gradient_map:
            return seg, {}

        # Rebuild cluster list strictly for labels still present
        surviving_clusters: List[ColorClusterInfo] = []
        fg_total = max(1, int(np.count_nonzero(out_lbl >= 0)))
        old_by_id = {c.cluster_id: c for c in seg.clusters}
        counts_final: Dict[int, int] = {}
        u_final, c_final = np.unique(out_lbl, return_counts=True)
        for uv, cv_cnt in zip(u_final.tolist(), c_final.tolist()):
            if uv >= 0:
                counts_final[uv] = cv_cnt

        for cid, cnt in counts_final.items():
            if cid in old_by_id:
                c_old = old_by_id[cid]
                surviving_clusters.append(
                    ColorClusterInfo(
                        cluster_id=cid,
                        rgb=c_old.rgb,
                        lab=c_old.lab,
                        hsv=c_old.hsv,
                        hex_color=c_old.hex_color,
                        pixel_count=cnt,
                        pixel_fraction=cnt / fg_total,
                        intra_delta_e_std=c_old.intra_delta_e_std,
                        nearest_cluster_delta_e=c_old.nearest_cluster_delta_e,
                        edge_overlap_ratio=c_old.edge_overlap_ratio,
                        confidence_score=c_old.confidence_score,
                        confidence_level=c_old.confidence_level,
                        is_small_detail=c_old.is_small_detail,
                        is_anti_aliased_candidate=False,
                    )
                )
            elif cid in gradient_map:
                rgb_t = new_cluster_rgb[cid]
                rgb_arr = np.array([[rgb_t]], dtype=np.uint8)
                lab_t = tuple(float(v) for v in srgb_to_lab(rgb_arr)[0, 0])
                hsv_t = tuple(float(v) for v in rgb_to_hsv_array(rgb_arr)[0, 0])
                surviving_clusters.append(
                    ColorClusterInfo(
                        cluster_id=cid,
                        rgb=rgb_t,
                        lab=lab_t,
                        hsv=hsv_t,
                        hex_color=new_cluster_hex[cid],
                        pixel_count=cnt,
                        pixel_fraction=cnt / fg_total,
                        intra_delta_e_std=2.0,
                        nearest_cluster_delta_e=10.0,
                        edge_overlap_ratio=0.1,
                        confidence_score=0.95,
                        confidence_level=ConfidenceLevel.HIGH,
                        is_small_detail=False,
                        is_anti_aliased_candidate=False,
                    )
                )

        surviving_clusters.sort(key=lambda c: -c.pixel_count)
        cleaned_rgb_map = {c.cluster_id: c.rgb for c in surviving_clusters}
        cleaned_hex_map = {c.cluster_id: c.hex_color for c in surviving_clusters}
        new_seg = SegmentationResult(
            label_map=out_lbl,
            fg_mask=seg.fg_mask,
            clusters=surviving_clusters,
            cluster_rgb=cleaned_rgb_map,
            cluster_hex=cleaned_hex_map,
            aa_pixels_reassigned=seg.aa_pixels_reassigned,
            scale_factor=seg.scale_factor,
        )
        return new_seg, gradient_map

    @staticmethod
    def _sample_stops(t_vals: np.ndarray, rgb_vals: np.ndarray, stops_t: List[float]) -> np.ndarray:
        fallback = np.median(rgb_vals, axis=0)
        out = []
        for st in stops_t:
            m = np.abs(t_vals - st) <= 0.16
            if np.any(m):
                out.append(np.median(rgb_vals[m], axis=0))
            else:
                # Nearest 16 points to st
                k_near = min(16, len(t_vals))
                idx = np.argpartition(np.abs(t_vals - st), k_near - 1)[:k_near]
                out.append(np.median(rgb_vals[idx], axis=0) if k_near > 0 else fallback)
        return np.asarray(out, dtype=np.float32)

    @staticmethod
    def _prune_stops(stops_t: List[float], stops_rgb: np.ndarray) -> List[Tuple[float, str]]:
        # Keep endpoints; drop interior stops that deviate < 3.0 RGB per channel from linear blend
        kept: List[int] = [0]
        last_idx = len(stops_t) - 1
        for i in range(1, last_idx):
            a_idx = kept[-1]
            span = max(1e-6, stops_t[last_idx] - stops_t[a_idx])
            alpha = (stops_t[i] - stops_t[a_idx]) / span
            interp = stops_rgb[a_idx] * (1.0 - alpha) + stops_rgb[last_idx] * alpha
            if float(np.max(np.abs(stops_rgb[i] - interp))) >= 3.0:
                kept.append(i)
        kept.append(last_idx)

        result: List[Tuple[float, str]] = []
        for idx in kept:
            rgb_u8 = np.clip(np.round(stops_rgb[idx]), 0, 255).astype(int)
            result.append((round(stops_t[idx], 3), rgb_to_hex((int(rgb_u8[0]), int(rgb_u8[1]), int(rgb_u8[2])))))
        return result
