from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .color_segmenter import SegmentationResult
from .config import PipelineConfig
from .gradient_fitter import SVGGradient


@dataclass
class Segment:
    """A single geometric segment: either a line ('L') or cubic Bezier ('C')."""

    kind: str  # 'L' or 'C'
    start: Tuple[float, float]
    end: Tuple[float, float]
    c1: Optional[Tuple[float, float]] = None
    c2: Optional[Tuple[float, float]] = None

    def reversed(self) -> "Segment":
        if self.kind == "L":
            return Segment(kind="L", start=self.end, end=self.start)
        return Segment(kind="C", start=self.end, end=self.start, c1=self.c2, c2=self.c1)


@dataclass
class Subpath:
    """Closed subpath made of connected line and cubic Bezier segments."""

    segments: List[Segment]
    is_hole: bool = False
    area: float = 0.0
    arc_runs: Optional[List[Tuple[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], int], bool, int, int]]] = None


@dataclass
class ReconstructedShape:
    """A vector shape for a single region/color (may contain outer boundary + holes)."""

    cluster_id: int
    hex_color: str
    rgb: Tuple[int, int, int]
    subpaths: List[Subpath] = field(default_factory=list)
    total_area: float = 0.0
    is_small_detail: bool = False
    layer_depth: int = 0
    gradient: Optional[SVGGradient] = None


class ShapeReconstructor:
    """Topological crack-grid contour extractor with corner-aware adaptive Bezier fitting.

    Guarantees:
    - Adjacent regions share identical simplified boundary arcs (zero unintended gaps or overlaps).
    - Sharp corners are detected via multi-scale turning angles and preserved without rounding.
    - Curved spans are fitted with smooth cubic Beziers; straight spans become compact lines.
    - Coordinates are emitted in exact original image space [0, orig_W] x [0, orig_H].
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def reconstruct(
        self,
        seg: SegmentationResult,
        gradient_map: Optional[Dict[int, SVGGradient]] = None,
    ) -> List[ReconstructedShape]:
        grad_lookup = gradient_map or {}
        label_map = seg.label_map
        h, w = label_map.shape
        if h == 0 or w == 0 or not seg.clusters:
            return []

        scale = float(max(1, seg.scale_factor))
        detail_ids = {c.cluster_id for c in seg.clusters if c.is_small_detail}
        res_min_area = max(self.config.min_path_area, 0.000006 * (h * w) / (scale * scale))

        # Absorb sub-threshold multi-neighbor edge slivers BEFORE crack extraction so tiny AA fragments
        # never chop smooth curves/dots into fake junctions or leave unfilled holes.
        label_map = self._absorb_edge_slivers(label_map, seg.clusters, scale, detail_ids, res_min_area)

        # 1. Extract all closed crack-grid loops and global junction vertices
        loops_by_label, edge_partner, junction_vertices = self._extract_crack_loops(label_map)

        # 2. Cache canonical fitted arcs keyed by (u, v, mid_pt, len) so touching regions share exact geometry
        arc_cache: Dict[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], int], List[Segment]] = {}

        shapes: List[ReconstructedShape] = []
        # Process shapes ordered by descending cluster pixel area so larger backdrop shapes render first
        for cluster in seg.clusters:
            cid = cluster.cluster_id
            raw_loops = loops_by_label.get(cid, [])
            if not raw_loops:
                continue

            # Group outer loops and hole loops into connected shape(s)
            # With fill-rule="evenodd", all subpaths of a connected component (or same color) can live cleanly
            # in a shape, or we separate distinct outer components for cleaner editing in Illustrator/Figma.
            outer_subpaths: List[Subpath] = []
            hole_subpaths: List[Subpath] = []

            for loop_pts in raw_loops:
                if len(loop_pts) < 4:
                    continue
                signed_area_work = self._polygon_signed_area(loop_pts)
                area_orig = abs(signed_area_work) / (scale * scale)
                is_hole = signed_area_work < 0.0

                # Skip microscopic sub-threshold paths; keep small crisp details (>= 6px^2 on 1024px)
                res_min_area = max(self.config.min_path_area, 0.000006 * (h * w) / (scale * scale))
                min_area = res_min_area * (0.45 if cid in detail_ids else 1.0)
                if area_orig < min_area:
                    continue

                # Adaptive tolerance: keep small details and icon structures razor-sharp, while allowing
                # large smooth shapes to fit into clean minimalist human-like cubic Beziers.
                img_min_dim = min(h, w) / scale
                if area_orig < 48.0 or cid in detail_ids:
                    size_factor = 0.60
                elif area_orig < 450.0:
                    size_factor = 0.90
                elif area_orig < 3500.0:
                    size_factor = 1.15
                else:
                    size_factor = 1.40 if img_min_dim >= 512 else 1.25

                segs, arc_runs = self._fit_loop_topological(
                    loop_pts=loop_pts,
                    cid=cid,
                    junction_vertices=junction_vertices,
                    edge_partner=edge_partner,
                    arc_cache=arc_cache,
                    scale=scale,
                    size_factor=size_factor,
                    img_min_dim=img_min_dim,
                )
                if not segs:
                    continue

                sp = Subpath(segments=segs, is_hole=is_hole, area=area_orig, arc_runs=arc_runs)
                if is_hole:
                    hole_subpaths.append(sp)
                else:
                    outer_subpaths.append(sp)

            if not outer_subpaths:
                continue

            # Assign each hole ONLY to a strictly enclosing outer subpath using point-in-polygon.
            # Never fall back to index 0 (which renders orphan holes as inverted solid blobs on top!).
            shape_groups: List[List[Subpath]] = [[o] for o in outer_subpaths]
            if hole_subpaths:
                import cv2 as _cv2

                outer_bboxes = [self._subpath_bbox(o) for o in outer_subpaths]
                outer_polys = [self._flatten_subpath_poly(o) for o in outer_subpaths]
                for hole in hole_subpaths:
                    h_poly = self._flatten_subpath_poly(hole)
                    if len(h_poly) == 0:
                        continue
                    test_pts = [
                        (float(h_poly[0, 0]), float(h_poly[0, 1])),
                        (float(h_poly[len(h_poly) // 2, 0]), float(h_poly[len(h_poly) // 2, 1])),
                        (float(np.mean(h_poly[:, 0])), float(np.mean(h_poly[:, 1]))),
                    ]
                    best_idx: Optional[int] = None
                    best_area = float("inf")
                    for idx, (ox0, oy0, ox1, oy1) in enumerate(outer_bboxes):
                        if outer_subpaths[idx].area <= hole.area or outer_subpaths[idx].area >= best_area:
                            continue
                        for px, py in test_pts:
                            if ox0 - 0.5 <= px <= ox1 + 0.5 and oy0 - 0.5 <= py <= oy1 + 0.5:
                                if _cv2.pointPolygonTest(outer_polys[idx], (px, py), True) >= -0.75:
                                    best_area = outer_subpaths[idx].area
                                    best_idx = idx
                                    break
                    if best_idx is not None:
                        shape_groups[best_idx].append(hole)

            for grp in shape_groups:
                total_a = sum(sp.area if not sp.is_hole else -sp.area for sp in grp)
                shapes.append(
                    ReconstructedShape(
                        cluster_id=cid,
                        hex_color=seg.cluster_hex[cid],
                        rgb=seg.cluster_rgb[cid],
                        subpaths=grp,
                        total_area=max(0.0, total_a),
                        is_small_detail=(cid in detail_ids),
                        gradient=grad_lookup.get(cid),
                    )
                )

        # Compute human-style stacked containment depths and elide redundant holes covered by deeper layers
        shapes = self._apply_stacked_layering(shapes, seg)

        # Sort shapes deterministically: depth layer ascending, then larger area first, then cluster_id
        shapes.sort(key=lambda s: (s.layer_depth, -s.total_area, s.cluster_id))
        return shapes

    @staticmethod
    def _absorb_edge_slivers(
        label_map: np.ndarray,
        clusters: List[object],
        scale: float,
        detail_ids: Set[int],
        res_min_area: float,
    ) -> np.ndarray:
        """Absorb tiny multi-neighbor edge slivers before crack extraction so smooth contours stay whole."""
        import cv2 as _cv2

        out = label_map.copy()
        h, w = out.shape
        s2 = scale * scale
        sliver_lim_px = max(res_min_area * 1.4, 8.5) * s2
        ribbon_lim_px = max(res_min_area * 5.0, 32.0) * s2
        isolated_lim_px = max(2.2, res_min_area) * s2

        rgb_by_cid: Dict[int, np.ndarray] = {}
        for c in clusters:
            cid_k = getattr(c, "cluster_id", -1)
            rgb_k = getattr(c, "rgb", None)
            if cid_k >= 0 and rgb_k is not None:
                rgb_by_cid[cid_k] = np.asarray(rgb_k, dtype=np.float32)

        erode_r = max(1, int(round(scale)))
        erode_kern = np.ones((2 * erode_r + 1, 2 * erode_r + 1), dtype=np.uint8)
        nbr_kern = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)

        # Process smaller/secondary clusters first so 1px shading/AA fringes heal into dominant fills
        for c in reversed(clusters):
            cid = getattr(c, "cluster_id", -1)
            if cid < 0:
                continue
            mask = (out == cid).astype(np.uint8)
            n_cc, cc, stats, _ = _cv2.connectedComponentsWithStats(mask, connectivity=4)
            if n_cc <= 1:
                continue
            iso_lim = isolated_lim_px * (0.45 if cid in detail_ids else 1.0)
            max_check = iso_lim if cid in detail_ids else ribbon_lim_px
            c_rgb = rgb_by_cid.get(cid)
            for ci in range(1, n_cc):
                area = int(stats[ci, _cv2.CC_STAT_AREA])
                if area >= max_check:
                    continue
                x0 = max(0, int(stats[ci, 0]) - 1)
                y0 = max(0, int(stats[ci, 1]) - 1)
                x1 = min(w, int(stats[ci, 0]) + int(stats[ci, 2]) + 1)
                y1 = min(h, int(stats[ci, 1]) + int(stats[ci, 3]) + 1)
                sub_lbl = out[y0:y1, x0:x1]
                sub_m = cc[y0:y1, x0:x1] == ci
                sub_m_u8 = sub_m.astype(np.uint8)
                dil = _cv2.dilate(sub_m_u8, nbr_kern) > 0
                nbrs = sub_lbl[dil & ~sub_m]
                valid_nbrs = nbrs[nbrs >= 0]
                if valid_nbrs.size == 0:
                    continue
                u_nbrs, cnts = np.unique(valid_nbrs, return_counts=True)

                is_tiny_sliver = area < sliver_lim_px and (len(u_nbrs) >= 2 or area < iso_lim)
                is_thin_fringe = False
                if (
                    not is_tiny_sliver
                    and cid not in detail_ids
                    and area < ribbon_lim_px
                    and len(u_nbrs) >= 2
                    and c_rgb is not None
                ):
                    # 1-2px narrow boundary strip with zero interior thickness and similar neighbor color
                    eroded = _cv2.erode(sub_m_u8, erode_kern)
                    if not np.any(eroded):
                        min_rgb_d = min(
                            (
                                float(np.linalg.norm(c_rgb - rgb_by_cid[int(nb)]))
                                for nb in u_nbrs
                                if int(nb) in rgb_by_cid
                            ),
                            default=999.0,
                        )
                        is_thin_fringe = min_rgb_d <= 62.0

                if not (is_tiny_sliver or is_thin_fringe):
                    continue

                if is_thin_fringe and c_rgb is not None:
                    max_cnt = int(np.max(cnts))
                    cand_nbrs = [
                        (int(nb), int(ct))
                        for nb, ct in zip(u_nbrs, cnts)
                        if int(nb) in rgb_by_cid and ct >= 0.30 * max_cnt
                    ]
                    if cand_nbrs:
                        best_nbr = min(
                            cand_nbrs,
                            key=lambda nc: (
                                float(np.linalg.norm(c_rgb - rgb_by_cid[nc[0]])),
                                -nc[1],
                            ),
                        )[0]
                        sub_lbl[sub_m] = best_nbr
                        continue

                best_nbr = int(u_nbrs[int(np.argmax(cnts))])
                sub_lbl[sub_m] = best_nbr
        return out

    @classmethod
    def _apply_stacked_layering(
        cls,
        shapes: List[ReconstructedShape],
        seg: SegmentationResult,
    ) -> List[ReconstructedShape]:
        """Compute containment layer_depth and elide interior holes covered by strictly deeper layers."""
        if len(shapes) <= 1:
            return shapes

        import cv2 as _cv2

        lm = seg.label_map
        h, w = lm.shape
        scale = float(max(1, seg.scale_factor))

        # Identify dominant canvas backdrop cluster (never treat canvas backdrop as a parent layer!)
        valid_ids = [c.cluster_id for c in seg.clusters]
        counts = {cid: int(np.count_nonzero(lm == cid)) for cid in valid_ids}
        bg_cid = max(counts.keys(), key=lambda cid: counts[cid]) if counts else -1
        is_canvas_bg = False
        if bg_cid >= 0 and counts.get(bg_cid, 0) >= 0.30 * (h * w):
            border_hits = (
                int(np.mean(lm[0, :] == bg_cid) >= 0.15)
                + int(np.mean(lm[-1, :] == bg_cid) >= 0.15)
                + int(np.mean(lm[:, 0] == bg_cid) >= 0.15)
                + int(np.mean(lm[:, -1] == bg_cid) >= 0.15)
            )
            is_canvas_bg = border_hits >= 3

        # Identify which shapes represent the giant border-touching canvas backdrop
        fg_indices: List[int] = []
        bboxes: List[Tuple[float, float, float, float]] = []
        outer_polys: List[np.ndarray] = []
        outer_areas: List[float] = []
        sample_pts: List[Tuple[float, float]] = []

        for idx, s in enumerate(shapes):
            sp0 = s.subpaths[0]
            poly = cls._flatten_subpath_poly(sp0)
            outer_polys.append(poly)
            bboxes.append(cls._subpath_bbox(sp0))
            outer_areas.append(sp0.area)
            # Reliable sample point inside outer boundary (centroid if inside, else first vertex)
            cx = float(np.mean(poly[:, 0])) if len(poly) > 0 else 0.0
            cy = float(np.mean(poly[:, 1])) if len(poly) > 0 else 0.0
            if len(poly) >= 3 and _cv2.pointPolygonTest(poly, (cx, cy), False) >= 0:
                sample_pts.append((cx, cy))
            elif len(poly) > 0:
                sample_pts.append((float(poly[0, 0]), float(poly[0, 1])))
            else:
                sample_pts.append((0.0, 0.0))

            x0, y0, x1, y1 = bboxes[-1]
            touches_canvas = (
                is_canvas_bg
                and s.cluster_id == bg_cid
                and s.total_area >= 0.30 * (h * w / (scale * scale))
                and x0 <= 1.0 and y0 <= 1.0 and x1 >= (w / scale) - 1.0 and y1 >= (h / scale) - 1.0
            )
            if not touches_canvas:
                fg_indices.append(idx)

        # Sort foreground shape indices by outer area descending so parents always resolve before children
        fg_sorted = sorted(fg_indices, key=lambda i: (-outer_areas[i], shapes[i].cluster_id))
        for pos, child_idx in enumerate(fg_sorted):
            cx, cy = sample_pts[child_idx]
            ca = outer_areas[child_idx]
            max_parent_depth = -1
            for parent_idx in fg_sorted[:pos]:
                if outer_areas[parent_idx] <= ca * 1.04:
                    continue
                px0, py0, px1, py1 = bboxes[parent_idx]
                if not (px0 <= cx <= px1 and py0 <= cy <= py1):
                    continue
                if _cv2.pointPolygonTest(outer_polys[parent_idx], (cx, cy), False) >= 0:
                    d_p = shapes[parent_idx].layer_depth
                    if d_p > max_parent_depth:
                        max_parent_depth = d_p
            shapes[child_idx].layer_depth = max_parent_depth + 1

        # Drop holes covered strictly by deeper foreground layers (stacked human layering)
        for s_idx in fg_sorted:
            s = shapes[s_idx]
            if len(s.subpaths) <= 1:
                continue
            kept_subs = [s.subpaths[0]]
            for hole in s.subpaths[1:]:
                h_poly = cls._flatten_subpath_poly(hole)
                hx0, hy0, hx1, hy1 = cls._subpath_bbox(hole)
                # Find sample point strictly inside hole
                hcx = float(np.mean(h_poly[:, 0])) if len(h_poly) > 0 else 0.0
                hcy = float(np.mean(h_poly[:, 1])) if len(h_poly) > 0 else 0.0
                inside_lbl = -1
                if len(h_poly) >= 3 and _cv2.pointPolygonTest(h_poly, (hcx, hcy), False) >= 0:
                    wy = min(h - 1, max(0, int(round(hcy * scale))))
                    wx = min(w - 1, max(0, int(round(hcx * scale))))
                    inside_lbl = int(lm[wy, wx])
                else:
                    # Fallback for crescent holes: check deeper child centroids lying inside hole
                    for c_idx in fg_sorted:
                        if shapes[c_idx].layer_depth <= s.layer_depth:
                            continue
                        pt = sample_pts[c_idx]
                        if hx0 <= pt[0] <= hx1 and hy0 <= pt[1] <= hy1:
                            if len(h_poly) >= 3 and _cv2.pointPolygonTest(h_poly, pt, False) >= 0:
                                inside_lbl = shapes[c_idx].cluster_id
                                break

                # Keep transparent holes (-1) and large canvas-backdrop cutouts (wreaths/handles >= 300px^2)
                if inside_lbl == -1:
                    kept_subs.append(hole)
                    continue
                if is_canvas_bg and inside_lbl == bg_cid and hole.area >= 300.0:
                    kept_subs.append(hole)
                    continue

                # Elide hole if covered by any deeper child shape OR if tiny non-bg remnant (<= 20px^2)
                has_deeper_child = False
                for c_idx in fg_sorted:
                    if shapes[c_idx].layer_depth <= s.layer_depth or outer_areas[c_idx] >= hole.area * 1.15:
                        continue
                    pt = sample_pts[c_idx]
                    if hx0 - 1.0 <= pt[0] <= hx1 + 1.0 and hy0 - 1.0 <= pt[1] <= hy1 + 1.0:
                        if len(h_poly) >= 3 and _cv2.pointPolygonTest(h_poly, pt, True) >= -1.0:
                            has_deeper_child = True
                            break

                if has_deeper_child or hole.area <= 20.0:
                    continue
                kept_subs.append(hole)

            if len(kept_subs) != len(s.subpaths):
                s.subpaths = kept_subs
                s.total_area = max(0.0, sum(sp.area if not sp.is_hole else -sp.area for sp in kept_subs))

        return shapes

    def _extract_crack_loops(
        self,
        label_map: np.ndarray,
    ) -> Tuple[
        Dict[int, List[List[Tuple[int, int]]]],
        Dict[Tuple[int, Tuple[int, int], Tuple[int, int]], int],
        Set[Tuple[int, int]],
    ]:
        """Extract exact pixel-boundary loops for every label on the integer corner grid."""
        h, w = label_map.shape
        padded = np.full((h + 2, w + 2), -1, dtype=np.int32)
        padded[1:-1, 1:-1] = label_map

        # Collect directed half-edges per label: adj[label][u] = list of outgoing v
        # Also track partner label across each directed edge: edge_partner[(label, u, v)] = other_label
        adj: Dict[int, Dict[Tuple[int, int], List[Tuple[int, int]]]] = {}
        edge_partner: Dict[Tuple[int, Tuple[int, int], Tuple[int, int]], int] = {}
        vertex_labels: Dict[Tuple[int, int], Set[int]] = {}

        def add_edge(lbl: int, other: int, u: Tuple[int, int], v: Tuple[int, int]) -> None:
            d = adj.setdefault(lbl, {})
            d.setdefault(u, []).append(v)
            edge_partner[(lbl, u, v)] = other
            vertex_labels.setdefault(u, set()).add(lbl)
            vertex_labels.setdefault(u, set()).add(other)
            vertex_labels.setdefault(v, set()).add(lbl)
            vertex_labels.setdefault(v, set()).add(other)

        # Horizontal cracks: between row r (padded r+1) and row r+1 (padded r+2)
        top_lbl = padded[:-1, 1:-1]
        bot_lbl = padded[1:, 1:-1]
        hr, hc = np.where(top_lbl != bot_lbl)
        for r_i, c_i in zip(hr.tolist(), hc.tolist()):
            t_l = int(top_lbl[r_i, c_i])
            b_l = int(bot_lbl[r_i, c_i])
            y = r_i
            x0, x1 = c_i, c_i + 1
            if t_l >= 0:
                add_edge(t_l, b_l, (x1, y), (x0, y))
            if b_l >= 0:
                add_edge(b_l, t_l, (x0, y), (x1, y))

        # Vertical cracks: between col c (padded c+1) and col c+1 (padded c+2)
        left_lbl = padded[1:-1, :-1]
        right_lbl = padded[1:-1, 1:]
        vr, vc = np.where(left_lbl != right_lbl)
        for r_i, c_i in zip(vr.tolist(), vc.tolist()):
            l_l = int(left_lbl[r_i, c_i])
            r_l = int(right_lbl[r_i, c_i])
            x = c_i
            y0, y1 = r_i, r_i + 1
            if l_l >= 0:
                add_edge(l_l, r_l, (x, y0), (x, y1))
            if r_l >= 0:
                add_edge(r_l, l_l, (x, y1), (x, y0))

        # Junction vertices are points where >= 3 distinct labels meet (including -1 background)
        junction_vertices: Set[Tuple[int, int]] = {
            pt for pt, lbls in vertex_labels.items() if len(lbls) >= 3
        }

        # Trace closed loops for each label using sharpest-left turn at saddle vertices
        loops_by_label: Dict[int, List[List[Tuple[int, int]]]] = {}
        for lbl, edges_dict in adj.items():
            # Build mutable outgoing edge pool sorted deterministically
            pool: Dict[Tuple[int, int], List[Tuple[int, int]]] = {
                u: sorted(vs) for u, vs in edges_dict.items()
            }
            loops: List[List[Tuple[int, int]]] = []

            for start_u in sorted(pool.keys()):
                while pool[start_u]:
                    v0 = pool[start_u].pop(0)
                    loop = [start_u]
                    prev = start_u
                    curr = v0
                    while curr != start_u:
                        loop.append(curr)
                        cands = pool.get(curr)
                        if not cands:
                            break
                        if len(cands) == 1:
                            nxt = cands.pop(0)
                        else:
                            # Saddle point: choose sharpest left turn in screen coords (+y down)
                            dx_in = curr[0] - prev[0]
                            dy_in = curr[1] - prev[1]
                            best_i = 0
                            best_score = -1e9
                            for idx, cand in enumerate(cands):
                                dx_out = cand[0] - curr[0]
                                dy_out = cand[1] - curr[1]
                                # Cross product in screen coords: left turn has negative cross, right has positive
                                # Prefer turning inward (right in clockwise CW outer = keeping interior to right)
                                # Wait: CW outer boundary has interior on right (+cross = right turn)
                                cross = dx_in * dy_out - dy_in * dx_out
                                dot = dx_in * dx_out + dy_in * dy_out
                                score = math.atan2(cross, dot)
                                if score > best_score:
                                    best_score = score
                                    best_i = idx
                            nxt = cands.pop(best_i)
                        prev, curr = curr, nxt
                    if len(loop) >= 4:
                        loops.append(loop)

            if loops:
                loops_by_label[lbl] = loops

        return loops_by_label, edge_partner, junction_vertices

    def _fit_loop_topological(
        self,
        loop_pts: List[Tuple[int, int]],
        cid: int,
        junction_vertices: Set[Tuple[int, int]],
        edge_partner: Dict[Tuple[int, Tuple[int, int], Tuple[int, int]], int],
        arc_cache: Dict[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], int], List[Segment]],
        scale: float,
        size_factor: float,
        img_min_dim: float = 256.0,
    ) -> Tuple[List[Segment], Optional[List[Tuple[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], int], bool, int, int]]]]:
        """Split loop at topological junctions (if any) and fit curves with shared-arc caching."""
        if not self.config.snap_shared_boundaries:
            j_indices: List[int] = []
        else:
            j_indices = [i for i, pt in enumerate(loop_pts) if pt in junction_vertices]

        # Closed standalone loop (no junction vertices)
        if len(j_indices) < 2:
            pts_f = [(pt[0] / scale, pt[1] / scale) for pt in loop_pts]
            return self._fit_closed_contour(pts_f, scale=scale, size_factor=size_factor, img_min_dim=img_min_dim), None

        # Split loop into open arcs between consecutive junction indices
        segments: List[Segment] = []
        arc_runs: List[Tuple[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], int], bool, int, int]] = []
        m = len(j_indices)
        for idx in range(m):
            i0 = j_indices[idx]
            i1 = j_indices[(idx + 1) % m]
            if i1 > i0:
                arc_grid = loop_pts[i0 : i1 + 1]
            else:
                arc_grid = loop_pts[i0:] + loop_pts[: i1 + 1]

            if len(arc_grid) < 2:
                continue

            u_pt = arc_grid[0]
            v_pt = arc_grid[-1]

            # Canonicalize direction BEFORE picking midpoint so even-length shared arcs always hit cache!
            if u_pt <= v_pt:
                is_reversed = False
                ordered_grid = arc_grid
            else:
                is_reversed = True
                ordered_grid = list(reversed(arc_grid))

            mid_pt = ordered_grid[len(ordered_grid) // 2]
            key = (ordered_grid[0], ordered_grid[-1], mid_pt, len(ordered_grid))

            cached = arc_cache.get(key)
            if cached is None:
                pts_f = [(pt[0] / scale, pt[1] / scale) for pt in ordered_grid]
                # Use arc-intrinsic scale factor so both sides always share the exact same tolerance
                arc_len_orig = len(ordered_grid) / max(1.0, scale)
                if arc_len_orig < 20.0:
                    arc_sf = 0.70
                elif arc_len_orig < 65.0:
                    arc_sf = 0.90
                elif arc_len_orig < 180.0:
                    arc_sf = 1.05
                else:
                    arc_sf = 1.22
                cached = self._fit_open_arc(pts_f, scale=scale, size_factor=arc_sf, img_min_dim=img_min_dim)
                arc_cache[key] = cached

            start_idx = len(segments)
            if is_reversed:
                segments.extend(seg.reversed() for seg in reversed(cached))
            else:
                segments.extend(cached)
            end_idx = len(segments)
            arc_runs.append((key, is_reversed, start_idx, end_idx))

        return segments, arc_runs

    @classmethod
    def _try_fit_geometric_primitive(
        cls,
        pts: List[Tuple[float, float]],
        tol: float,
    ) -> Optional[List[Segment]]:
        """Recognize clean human geometric primitives (4-node ellipse/circle or 4-side rectangle)."""
        n = len(pts)
        if n < 6:
            return None
        arr = np.asarray(pts, dtype=np.float64)
        # Signed area & centroid via uniform perimeter resampling (avoids vertex-density bias)
        diffs = np.diff(np.vstack([arr, arr[0]]), axis=0)
        lens = np.sqrt(np.sum(diffs * diffs, axis=1))
        perim = float(np.sum(lens))
        if perim < 10.0:
            return None

        # Polygon signed area (screen coords)
        x, y = arr[:, 0], arr[:, 1]
        signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        abs_area = abs(signed_area)
        if abs_area < 8.0:
            return None

        x0, y0 = float(np.min(x)), float(np.min(y))
        x1, y1 = float(np.max(x)), float(np.max(y))
        bw, bh = x1 - x0, y1 - y0
        if bw < 3.0 or bh < 3.0:
            return None

        # Resample 48 uniformly spaced points along closed boundary
        cum = np.concatenate([[0.0], np.cumsum(lens)])
        s_grid = np.linspace(0.0, perim, 49)[:-1]
        closed_arr = np.vstack([arr, arr[0]])
        rx_pts = np.interp(s_grid, cum, closed_arr[:, 0])
        ry_pts = np.interp(s_grid, cum, closed_arr[:, 1])
        uni = np.column_stack([rx_pts, ry_pts])

        # 1. Exact axis-aligned 4-corner rectangle test
        if bw >= 5.0 and bh >= 5.0 and abs_area / (bw * bh) >= 0.945:
            d_edge = np.minimum(
                np.minimum(np.abs(uni[:, 0] - x0), np.abs(x1 - uni[:, 0])),
                np.minimum(np.abs(uni[:, 1] - y0), np.abs(y1 - uni[:, 1])),
            )
            if float(np.max(d_edge)) <= max(0.85, tol * 0.90):
                corners_rect = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                if signed_area < 0.0:
                    corners_rect.reverse()
                return [
                    Segment(kind="L", start=corners_rect[i], end=corners_rect[(i + 1) % 4])
                    for i in range(4)
                ]

        # 2. Circle / Ellipse test (human 4-anchor Bezier oval)
        cx, cy = float(np.mean(uni[:, 0])), float(np.mean(uni[:, 1]))
        rel = uni - np.array([cx, cy], dtype=np.float64)
        cov = np.cov(rel.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        if eigvals[0] > 0.5 and eigvals[1] > 0.5:
            # Semi-axes for uniform ellipse: sqrt(2 * eigenvalue)
            ry_e = math.sqrt(2.0 * float(eigvals[0]))
            rx_e = math.sqrt(2.0 * float(eigvals[1]))
            ux = eigvecs[:, 1]
            uy = eigvecs[:, 0]
            # Snap nearly axis-aligned ellipses cleanly to horizontal/vertical axes
            if abs(ux[1]) < 0.12 or abs(ux[0]) < 0.12 or (abs(rx_e - ry_e) / max(1e-6, rx_e) < 0.08):
                r_x = 0.5 * bw
                r_y = 0.5 * bh
                if abs(r_x - r_y) / max(1e-6, max(r_x, r_y)) < 0.06:
                    r_avg = 0.5 * (r_x + r_y)
                    r_x = r_y = r_avg
                c_x = 0.5 * (x0 + x1)
                c_y = 0.5 * (y0 + y1)
                ux = np.array([1.0, 0.0], dtype=np.float64)
                uy = np.array([0.0, 1.0], dtype=np.float64)
                rel2 = uni - np.array([c_x, c_y], dtype=np.float64)
            else:
                r_x, r_y = rx_e, ry_e
                c_x, c_y = cx, cy
                rel2 = rel

            if min(r_x, r_y) >= 2.0 and max(r_x, r_y) / min(r_x, r_y) <= 3.5:
                u_proj = rel2 @ ux
                v_proj = rel2 @ uy
                norm_r = np.sqrt((u_proj / r_x) ** 2 + (v_proj / r_y) ** 2)
                radial_err = float(np.max(np.abs(norm_r - 1.0))) * min(r_x, r_y)
                ell_area = math.pi * r_x * r_y
                area_err = abs(abs_area - ell_area) / max(1.0, ell_area)
                err_lim = max(0.95, min(2.20, tol * 1.15, 0.085 * min(r_x, r_y)))
                if radial_err <= err_lim and area_err <= 0.10:
                    kappa = 0.5522847498307936
                    center_v = np.array([c_x, c_y], dtype=np.float64)
                    ax = ux * r_x
                    ay = uy * r_y
                    p0 = center_v + ax
                    p1 = center_v + ay
                    p2 = center_v - ax
                    p3 = center_v - ay
                    segs = [
                        Segment(
                            kind="C",
                            start=(float(p0[0]), float(p0[1])),
                            c1=(float((p0 + kappa * ay)[0]), float((p0 + kappa * ay)[1])),
                            c2=(float((p1 + kappa * ax)[0]), float((p1 + kappa * ax)[1])),
                            end=(float(p1[0]), float(p1[1])),
                        ),
                        Segment(
                            kind="C",
                            start=(float(p1[0]), float(p1[1])),
                            c1=(float((p1 - kappa * ax)[0]), float((p1 - kappa * ax)[1])),
                            c2=(float((p2 + kappa * ay)[0]), float((p2 + kappa * ay)[1])),
                            end=(float(p2[0]), float(p2[1])),
                        ),
                        Segment(
                            kind="C",
                            start=(float(p2[0]), float(p2[1])),
                            c1=(float((p2 - kappa * ay)[0]), float((p2 - kappa * ay)[1])),
                            c2=(float((p3 - kappa * ax)[0]), float((p3 - kappa * ax)[1])),
                            end=(float(p3[0]), float(p3[1])),
                        ),
                        Segment(
                            kind="C",
                            start=(float(p3[0]), float(p3[1])),
                            c1=(float((p3 + kappa * ax)[0]), float((p3 + kappa * ax)[1])),
                            c2=(float((p0 - kappa * ay)[0]), float((p0 - kappa * ay)[1])),
                            end=(float(p0[0]), float(p0[1])),
                        ),
                    ]
                    if (signed_area < 0.0) != ((ux[0] * uy[1] - ux[1] * uy[0]) < 0.0):
                        segs = [s.reversed() for s in reversed(segs)]
                    return segs

        # 3. Clean crisp polygon snapping (triangles, diamonds, rotated boxes, stars)
        isoperimetric = 4.0 * math.pi * abs_area / max(1.0, perim * perim)
        if perim >= 16.0 and n >= 6:
            rot_idx = int(np.argmin(x + y))
            ordered = np.vstack([arr[rot_idx:], arr[:rot_idx], arr[rot_idx : rot_idx + 1]])
            poly_tol = max(0.50, tol * 0.85)
            poly = cls._douglas_peucker(ordered, poly_tol)
            if len(poly) >= 4 and np.allclose(poly[0], poly[-1], atol=1e-4):
                verts = poly[:-1]
                k_sides = len(verts)
                if 3 <= k_sides <= 12 and (k_sides <= 5 or isoperimetric < 0.86):
                    side_lens = np.sqrt(np.sum(np.diff(np.vstack([verts, verts[0]]), axis=0) ** 2, axis=1))
                    if float(np.min(side_lens)) >= 4.0:
                        # Measure exact max point-to-polygon-edge distance over uniform perimeter samples
                        e_starts = verts
                        e_ends = np.roll(verts, -1, axis=0)
                        e_vecs = e_ends - e_starts
                        e_len2 = np.maximum(1e-9, np.sum(e_vecs * e_vecs, axis=1))
                        # uni: (48, 2), e_starts: (K, 2) -> (48, K)
                        diff_u = uni[:, None, :] - e_starts[None, :, :]
                        t_u = np.clip(np.sum(diff_u * e_vecs[None, :, :], axis=-1) / e_len2[None, :], 0.0, 1.0)
                        proj_u = e_starts[None, :, :] + t_u[..., None] * e_vecs[None, :, :]
                        d_poly = np.min(np.sqrt(np.sum((uni[:, None, :] - proj_u) ** 2, axis=-1)), axis=1)
                        px_v, py_v = verts[:, 0], verts[:, 1]
                        poly_area = abs(0.5 * float(np.sum(px_v * np.roll(py_v, -1) - np.roll(px_v, -1) * py_v)))
                        if float(np.max(d_poly)) <= max(0.62, tol * 0.88) and abs(abs_area - poly_area) / max(1.0, abs_area) <= 0.06:
                            return [
                                Segment(
                                    kind="L",
                                    start=(float(verts[i, 0]), float(verts[i, 1])),
                                    end=(float(verts[(i + 1) % k_sides, 0]), float(verts[(i + 1) % k_sides, 1])),
                                )
                                for i in range(k_sides)
                            ]

        return None

    @classmethod
    def _centered_tangent(cls, arr: np.ndarray, idx: int, closed: bool, target_dist: float = 5.5) -> np.ndarray:
        """Compute a symmetric G1 tangent across vertex idx so closed seams & splits join smoothly."""
        n = arr.shape[0]
        if n < 3:
            return np.array([1.0, 0.0], dtype=np.float64)
        b_i, d_b = idx, 0.0
        for _ in range(min(8, n // 2)):
            nb = (b_i - 1) % n
            if not closed and b_i == 0:
                break
            d_b += float(np.linalg.norm(arr[nb] - arr[b_i]))
            b_i = nb
            if d_b >= target_dist:
                break
        f_i, d_f = idx, 0.0
        for _ in range(min(8, n // 2)):
            nf = (f_i + 1) % n
            if not closed and f_i == n - 1:
                break
            d_f += float(np.linalg.norm(arr[nf] - arr[f_i]))
            f_i = nf
            if d_f >= target_dist:
                break
        return cls._unit_tangent(arr[f_i] - arr[b_i])

    def _fit_closed_contour(
        self,
        pts: List[Tuple[float, float]],
        scale: float,
        size_factor: float,
        img_min_dim: float = 256.0,
    ) -> List[Segment]:
        """Smooth staircases, recognize clean circles/rects/polygons, detect corners, and fit G1 Beziers."""
        smoothed = self._smooth_staircases(pts, closed=True, scale=scale, img_min_dim=img_min_dim)
        n = len(smoothed)
        if n < 3:
            return []

        prim = self._try_fit_geometric_primitive(
            smoothed,
            tol=max(0.45, self.config.curve_fitting_tolerance * size_factor),
        )
        if prim is not None:
            return prim

        corners = self._detect_corners(smoothed, closed=True, scale=scale, img_min_dim=img_min_dim)
        arr_s = np.asarray(smoothed, dtype=np.float64)
        smooth_splits: Set[int] = set()
        if not corners:
            # Place anchors at geometric axis extrema (top/right/bottom/left) rather than arbitrary start index
            ext_candidates = [
                int(np.argmin(arr_s[:, 1])),
                int(np.argmax(arr_s[:, 0])),
                int(np.argmax(arr_s[:, 1])),
                int(np.argmin(arr_s[:, 0])),
            ]
            chosen: List[int] = []
            min_sep = max(3.0, float(np.sum(np.sqrt(np.sum(np.diff(np.vstack([arr_s, arr_s[0]]), axis=0) ** 2, axis=1)))) * 0.08)
            for c_idx in ext_candidates:
                if all(float(np.linalg.norm(arr_s[c_idx] - arr_s[k])) >= min_sep for k in chosen):
                    chosen.append(c_idx)
            if len(chosen) < 2:
                step = max(1, n // 4)
                chosen = sorted({0, step % n, (2 * step) % n, (3 * step) % n})
            corners = sorted(set(chosen))
            smooth_splits.update(corners)
        elif len(corners) == 1:
            c0 = corners[0]
            c_opp = (c0 + n // 2) % n
            corners = sorted({c0, c_opp})
            if c_opp != c0:
                smooth_splits.add(c_opp)
        else:
            # Split >55% sweeping lobes cleanly at farthest point from chord and mark smooth G1 split
            extra: List[int] = list(corners)
            m_c = len(corners)
            for idx in range(m_c):
                i0 = corners[idx]
                i1 = corners[(idx + 1) % m_c]
                span_len = (i1 - i0) if i1 > i0 else (n - i0 + i1)
                if span_len > max(8, int(0.55 * n)):
                    span_indices = [((i0 + k) % n) for k in range(span_len + 1)]
                    span_pts = arr_s[span_indices]
                    _, far_local = self._max_line_deviation(span_pts)
                    if 2 <= far_local <= span_len - 2:
                        sp_idx = span_indices[far_local]
                        extra.append(sp_idx)
                        smooth_splits.add(sp_idx)
            corners = sorted(set(extra))

        split_tangents: Dict[int, np.ndarray] = {
            s_idx: self._centered_tangent(arr_s, s_idx, closed=True) for s_idx in smooth_splits
        }

        segments: List[Segment] = []
        m = len(corners)
        for idx in range(m):
            i0 = corners[idx]
            i1 = corners[(idx + 1) % m]
            if i1 > i0:
                span = smoothed[i0 : i1 + 1]
            else:
                span = smoothed[i0:] + smoothed[: i1 + 1]
            if len(span) >= 2:
                t_start = split_tangents.get(i0)
                t_end = -split_tangents[i1] if i1 in split_tangents else None
                segments.extend(
                    self._fit_span(span, size_factor=size_factor, tan_start=t_start, tan_end=t_end)
                )
        return segments

    def _fit_open_arc(
        self,
        pts: List[Tuple[float, float]],
        scale: float,
        size_factor: float,
        img_min_dim: float = 256.0,
    ) -> List[Segment]:
        """Smooth staircases, preserve sharp interior corners, and fit lines/Beziers on an open arc."""
        if len(pts) <= 2:
            return [Segment(kind="L", start=pts[0], end=pts[-1])]

        smoothed = self._smooth_staircases(pts, closed=False, scale=scale, img_min_dim=img_min_dim)
        n = len(smoothed)
        corners = self._detect_corners(smoothed, closed=False, scale=scale, img_min_dim=img_min_dim)
        anchors = sorted({0, n - 1, *corners})

        segments: List[Segment] = []
        for idx in range(len(anchors) - 1):
            span = smoothed[anchors[idx] : anchors[idx + 1] + 1]
            if len(span) >= 2:
                segments.extend(self._fit_span(span, size_factor=size_factor))
        return segments

    @staticmethod
    def _suppress_circular_arc_turns(
        arr: np.ndarray,
        angles: np.ndarray,
        signs: np.ndarray,
        closed: bool,
    ) -> np.ndarray:
        """Zero out moderate same-sign turns (32..65 deg) clustered along circular/curved arcs."""
        n = arr.shape[0]
        out = angles.copy()
        lo_rad = math.radians(32.0)
        hi_rad = math.radians(65.0)
        for idx in range(n):
            a = angles[idx]
            if a < lo_rad or a >= hi_rad or signs[idx] == 0:
                continue
            sgn = signs[idx]
            found_peer = False
            for step_dir in (-1, 1):
                dist = 0.0
                cur_i = idx
                for _ in range(min(10, n // 2)):
                    nxt_i = (cur_i + step_dir) % n
                    if not closed and ((step_dir < 0 and cur_i == 0) or (step_dir > 0 and cur_i == n - 1)):
                        break
                    dist += float(np.linalg.norm(arr[nxt_i] - arr[cur_i]))
                    cur_i = nxt_i
                    if dist > 8.5:
                        break
                    na = angles[cur_i]
                    if lo_rad <= na < hi_rad and signs[cur_i] == sgn:
                        found_peer = True
                        break
                if found_peer:
                    break
            if found_peer:
                out[idx] = 0.0
        return out

    @classmethod
    def _smooth_staircases(
        cls,
        pts: List[Tuple[float, float]],
        closed: bool,
        scale: float,
        img_min_dim: float = 256.0,
    ) -> List[Tuple[float, float]]:
        """Collapse pixel staircases into clean midpoints while locking long straight runs and endpoints."""
        n = len(pts)
        if n <= 3:
            return list(pts)

        # Scale straight-run lock length with resolution so 2-10px horizontal/vertical raster steps
        # on diagonal lines & shallow curves smooth cleanly into sloped lines/curves instead of stair-steps.
        arr = np.asarray(pts, dtype=np.float64)
        min_straight_len = max(7.0, min(15.0, img_min_dim * 0.014))

        locked = np.zeros(n, dtype=bool)
        if not closed:
            locked[0] = True
            locked[-1] = True

        # Find collinear runs
        i = 0
        limit = n if closed else n - 1
        visited_runs = 0
        while i < n and visited_runs < n + 2:
            visited_runs += 1
            p0 = arr[i]
            p1 = arr[(i + 1) % n]
            dx0, dy0 = p1[0] - p0[0], p1[1] - p0[1]
            j = i + 1
            while (j < n - 1 if not closed else (j - i) < n):
                pa = arr[j % n]
                pb = arr[(j + 1) % n]
                dx1, dy1 = pb[0] - pa[0], pb[1] - pa[1]
                if abs(dx0 * dy1 - dy0 * dx1) < 1e-6 and (dx0 * dx1 + dy0 * dy1) > 0:
                    j += 1
                else:
                    break
            run_len = float(np.linalg.norm(arr[j % n] - p0))
            if run_len >= min_straight_len:
                locked[i % n] = True
                locked[j % n] = True
                for k in range(i, j + 1):
                    locked[k % n] = True
            if j == i:
                i += 1
            else:
                i = j
            if not closed and i >= limit:
                break

        # Remove collinear interior points first
        dedup: List[Tuple[float, float]] = []
        dedup_locked: List[bool] = []
        for idx in range(n):
            p_prev = arr[(idx - 1) % n]
            p_curr = arr[idx]
            p_next = arr[(idx + 1) % n]
            if not closed and (idx == 0 or idx == n - 1):
                dedup.append((float(p_curr[0]), float(p_curr[1])))
                dedup_locked.append(True)
                continue
            v1 = p_curr - p_prev
            v2 = p_next - p_curr
            if abs(v1[0] * v2[1] - v1[1] * v2[0]) < 1e-7 and (v1[0] * v2[0] + v1[1] * v2[1]) > 0:
                continue
            dedup.append((float(p_curr[0]), float(p_curr[1])))
            dedup_locked.append(bool(locked[idx]))

        m = len(dedup)
        if m <= 3:
            return dedup

        # Pre-lock peak macro sharp corners (>= 40 deg over >= 2.2px local chord) with local NMS
        # BEFORE Laplacian passes so sharp corners stay crisp without locking adjacent micro-steps.
        cur = np.asarray(dedup, dtype=np.float64)
        lock_arr = np.asarray(dedup_locked, dtype=bool)
        if m >= 6:
            pre_chord = max(1.8, min(3.2, img_min_dim * 0.0032))
            pre_cos_thresh = math.cos(math.radians(40.0))
            max_step = max(1, (m - 1) // 2) if closed else (m - 1)
            turn_angles = np.zeros(m, dtype=np.float64)
            for idx in range(0 if closed else 1, m if closed else m - 1):
                b_i, db = idx, 0.0
                steps = 0
                while steps < min(6, max_step):
                    nb = (b_i - 1) % m
                    if not closed and b_i == 0:
                        break
                    db += float(np.linalg.norm(cur[nb] - cur[b_i]))
                    b_i = nb
                    steps += 1
                    if db >= pre_chord:
                        break
                f_i, df = idx, 0.0
                steps = 0
                while steps < min(6, max_step):
                    nf = (f_i + 1) % m
                    if not closed and f_i == m - 1:
                        break
                    df += float(np.linalg.norm(cur[nf] - cur[f_i]))
                    f_i = nf
                    steps += 1
                    if df >= pre_chord:
                        break
                if db >= pre_chord * 0.8 and df >= pre_chord * 0.8 and b_i != f_i:
                    v1 = cur[idx] - cur[b_i]
                    v2 = cur[f_i] - cur[idx]
                    n1 = float(np.linalg.norm(v1))
                    n2 = float(np.linalg.norm(v2))
                    if n1 > 1e-6 and n2 > 1e-6:
                        cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                        if cos_t <= pre_cos_thresh:
                            turn_angles[idx] = math.acos(cos_t)

            # Suppress same-direction circular arc steps (32..65 deg turns spaced <= 8.5px apart)
            # so small/medium raster circles fit as smooth 4-Bezier circles instead of octagons!
            turn_signs = np.zeros(m, dtype=np.int8)
            for idx in range(0 if closed else 1, m if closed else m - 1):
                if turn_angles[idx] <= 0.0:
                    continue
                b_i = (idx - 1) % m
                f_i = (idx + 1) % m
                v1 = cur[idx] - cur[b_i]
                v2 = cur[f_i] - cur[idx]
                cross_z = v1[0] * v2[1] - v1[1] * v2[0]
                turn_signs[idx] = 1 if cross_z >= 0.0 else -1

            cls_filtered = cls._suppress_circular_arc_turns(cur, turn_angles, turn_signs, closed=closed)

            # Lock only local peak turning vertices within 2.5px
            for idx in range(0 if closed else 1, m if closed else m - 1):
                if cls_filtered[idx] <= 0.0 or lock_arr[idx]:
                    continue
                p_i = (idx - 1) % m
                n_i = (idx + 1) % m
                pa = cls_filtered[p_i] if ((closed or idx > 0) and float(np.linalg.norm(cur[idx] - cur[p_i])) < 2.5) else 0.0
                na = cls_filtered[n_i] if ((closed or idx < m - 1) and float(np.linalg.norm(cur[n_i] - cur[idx])) < 2.5) else 0.0
                if cls_filtered[idx] >= pa and cls_filtered[idx] > na:
                    lock_arr[idx] = True

        # Clamped Laplacian relaxation: melts discrete pixel stair-stepping into sub-pixel smooth curves
        # while capping vertex drift cleanly.
        orig_cur = cur.copy()
        max_drift = min(0.85, 1.35 / max(1.0, scale))
        passes = 8 if img_min_dim >= 512 else 6
        for _ in range(passes):
            nxt = cur.copy()
            for idx in range(m):
                if lock_arr[idx]:
                    continue
                p_prev = cur[(idx - 1) % m]
                p_next = cur[(idx + 1) % m]
                cand = 0.5 * cur[idx] + 0.25 * (p_prev + p_next)
                delta = cand - orig_cur[idx]
                d_norm = float(np.linalg.norm(delta))
                if d_norm > max_drift:
                    cand = orig_cur[idx] + delta * (max_drift / d_norm)
                nxt[idx] = cand
            cur = nxt

        return [(float(p[0]), float(p[1])) for p in cur]

    def _detect_corners(
        self,
        pts: List[Tuple[float, float]],
        closed: bool,
        scale: float,
        img_min_dim: float = 256.0,
    ) -> List[int]:
        """Multi-scale curvature / turning-angle corner detector that avoids false corners on curve steps."""
        n = len(pts)
        if n < 3:
            return []

        arr = np.asarray(pts, dtype=np.float64)
        thresh_rad = math.radians(self.config.corner_threshold_deg)
        # Scale immediate edge-length & chord window with resolution so 1-2px stair-steps on
        # 1024px curves are NOT classified as corners, while 3-4px borders/corners ARE preserved.
        imm_edge_min = max(2.2, min(4.0, img_min_dim * 0.0040))
        chord_target = max(1.8, min(4.8, img_min_dim * 0.0048))
        max_step_limit = max(1, (n - 1) // 2) if closed else (n - 1)

        corners: List[int] = []
        angles = np.zeros(n, dtype=np.float64)

        start_idx = 0 if closed else 1
        end_idx = n if closed else n - 1

        for idx in range(start_idx, end_idx):
            p = arr[idx]
            p_prev1 = arr[(idx - 1) % n]
            p_next1 = arr[(idx + 1) % n]
            sv1 = p - p_prev1
            sv2 = p_next1 - p
            sn1 = float(np.linalg.norm(sv1))
            sn2 = float(np.linalg.norm(sv2))

            if sn1 >= imm_edge_min and sn2 >= imm_edge_min:
                cos_imm = float(np.clip(np.dot(sv1, sv2) / (sn1 * sn2), -1.0, 1.0))
                imm_turn = math.acos(cos_imm)
                if imm_turn >= thresh_rad:
                    angles[idx] = imm_turn
                    continue

            b_idx = idx
            dist_b = 0.0
            steps = 0
            while steps < min(6, max_step_limit):
                nb = (b_idx - 1) % n
                if not closed and b_idx == 0:
                    break
                d = float(np.linalg.norm(arr[nb] - arr[b_idx]))
                dist_b += d
                b_idx = nb
                steps += 1
                if dist_b >= chord_target:
                    break

            f_idx = idx
            dist_f = 0.0
            steps = 0
            while steps < min(6, max_step_limit):
                nf = (f_idx + 1) % n
                if not closed and f_idx == n - 1:
                    break
                d = float(np.linalg.norm(arr[nf] - arr[f_idx]))
                dist_f += d
                f_idx = nf
                steps += 1
                if dist_f >= chord_target:
                    break

            if b_idx == f_idx:
                continue

            v1 = p - arr[b_idx]
            v2 = arr[f_idx] - p
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 < 1e-6 or n2 < 1e-6:
                continue
            cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            angles[idx] = math.acos(cos_a)

        # Suppress moderate same-sign circular arc steps before NMS so dots stay round curves
        signs = np.zeros(n, dtype=np.int8)
        for idx in range(start_idx, end_idx):
            if angles[idx] <= 0.0:
                continue
            v1 = arr[idx] - arr[(idx - 1) % n]
            v2 = arr[(idx + 1) % n] - arr[idx]
            signs[idx] = 1 if (v1[0] * v2[1] - v1[1] * v2[0]) >= 0.0 else -1
        angles = self._suppress_circular_arc_turns(arr, angles, signs, closed=closed)

        # Non-maximum suppression ONLY among spatially nearby vertices
        # Use wider NMS on moderate turns (<70 deg) so smooth contours never get packed anchor nodes
        nms_tight = max(3.2, chord_target * 1.15)
        nms_wide = max(6.5, img_min_dim * 0.0075)
        hi_corner_rad = math.radians(70.0)
        for idx in range(start_idx, end_idx):
            if angles[idx] >= thresh_rad:
                r_chk = nms_tight if angles[idx] >= hi_corner_rad else nms_wide
                prev_idx = (idx - 1) % n
                next_idx = (idx + 1) % n
                has_prev = closed or idx > 0
                has_next = closed or idx < n - 1
                prev_a = angles[prev_idx] if (has_prev and float(np.linalg.norm(arr[idx] - arr[prev_idx])) < r_chk) else 0.0
                next_a = angles[next_idx] if (has_next and float(np.linalg.norm(arr[next_idx] - arr[idx])) < r_chk) else 0.0
                if angles[idx] >= prev_a and angles[idx] >= next_a:
                    if corners:
                        dist_prev = float(np.linalg.norm(arr[idx] - arr[corners[-1]]))
                        if dist_prev < r_chk and angles[idx] < hi_corner_rad:
                            if angles[idx] > angles[corners[-1]]:
                                corners[-1] = idx
                            continue
                        if (idx - corners[-1]) <= 1 and dist_prev < nms_tight and abs(angles[idx] - angles[corners[-1]]) < 1e-4:
                            continue
                    corners.append(idx)

        return corners

    def _fit_span(
        self,
        span: List[Tuple[float, float]],
        size_factor: float,
        tan_start: Optional[np.ndarray] = None,
        tan_end: Optional[np.ndarray] = None,
    ) -> List[Segment]:
        """Fit either a straight line or recursive cubic Bezier curves with smooth chord tangents."""
        n = len(span)
        if n <= 2:
            return [Segment(kind="L", start=span[0], end=span[-1])]

        arr = np.asarray(span, dtype=np.float64)
        simp_tol = max(0.15, self.config.path_simplification_tolerance * size_factor)
        curve_tol = max(0.15, self.config.curve_fitting_tolerance * size_factor)

        # Check if span is straight within tolerance
        max_dev, _ = self._max_line_deviation(arr)
        if max_dev <= simp_tol * 1.12:
            return [Segment(kind="L", start=span[0], end=span[-1])]

        if not self.config.enable_bezier_curves:
            simplified = self._douglas_peucker(arr, simp_tol)
            return [
                Segment(kind="L", start=(float(simplified[i][0]), float(simplified[i][1])), end=(float(simplified[i + 1][0]), float(simplified[i + 1][1])))
                for i in range(len(simplified) - 1)
            ]

        # Ensure dense error sampling along any long chord spans (> 8px) so sparse vertices
        # never allow a Bezier to bow into empty space between endpoints.
        if any(
            float(np.linalg.norm(arr[i + 1] - arr[i])) > 8.0
            for i in range(n - 1)
        ):
            dense_list: List[np.ndarray] = [arr[0]]
            for idx_s in range(n - 1):
                seg_v = arr[idx_s + 1] - arr[idx_s]
                seg_l = float(np.linalg.norm(seg_v))
                if seg_l > 8.0:
                    steps = min(16, int(math.ceil(seg_l / 4.0)))
                    for s_i in range(1, steps):
                        dense_list.append(arr[idx_s] + seg_v * (s_i / steps))
                dense_list.append(arr[idx_s + 1])
            arr = np.asarray(dense_list, dtype=np.float64)

        # Pre-split high-sweep U-shaped arcs (> 150 deg / chord < 0.45 * arc_len) at max chord deviation
        # so neither half requires oversized handles > 2x chord.
        arc_len0 = float(np.sum(np.sqrt(np.sum(np.diff(arr, axis=0) ** 2, axis=1))))
        chord0 = float(np.linalg.norm(arr[-1] - arr[0]))
        t1 = tan_start if tan_start is not None else self._endpoint_tangent(arr, from_start=True)
        t2 = tan_end if tan_end is not None else self._endpoint_tangent(arr, from_start=False)
        if arc_len0 > 12.0 and chord0 < arc_len0 * 0.45 and arr.shape[0] >= 8:
            _, split0 = self._max_line_deviation(arr)
            if 2 <= split0 <= arr.shape[0] - 3:
                mid_tan = self._centered_tangent(arr, split0, closed=False)
                return (
                    self._fit_cubic_recursive(arr[: split0 + 1], t1, -mid_tan, curve_tol, depth=0)
                    + self._fit_cubic_recursive(arr[split0:], mid_tan, t2, curve_tol, depth=0)
                )

        # Fit cubic Beziers directly on dense smoothed points so error evaluation never hides bowing
        return self._fit_cubic_recursive(arr, t1, t2, curve_tol, depth=0)

    @classmethod
    def _endpoint_tangent(cls, arr: np.ndarray, from_start: bool) -> np.ndarray:
        n = arr.shape[0]
        if n <= 2:
            return cls._unit_tangent((arr[1] - arr[0]) if from_start else (arr[-2] - arr[-1]))
        chord = float(np.linalg.norm(arr[-1] - arr[0]))
        target_dist = min(9.5, max(2.0, chord * 0.20))
        max_steps = max(1, min(10, n // 3))
        if from_start:
            p0 = arr[0]
            k = 1
            while k < min(n - 1, max_steps):
                if float(np.linalg.norm(arr[k] - p0)) >= target_dist:
                    break
                k += 1
            return cls._unit_tangent(arr[k] - p0)
        else:
            p0 = arr[-1]
            k = n - 2
            min_k = max(0, n - 1 - max_steps)
            while k > min_k:
                if float(np.linalg.norm(arr[k] - p0)) >= target_dist:
                    break
                k -= 1
            return cls._unit_tangent(arr[k] - p0)

    @classmethod
    def _clean_cubic_segment(cls, pts: np.ndarray, bez: np.ndarray, tol: float) -> Tuple[Segment, bool]:
        """Return (Segment, is_spurious_s_wiggle). Collapses flat cubics into crisp L segments."""
        p0, p3 = bez[0], bez[3]
        v = p3 - p0
        chord = float(np.linalg.norm(v))
        if chord < 1e-6:
            return Segment(kind="L", start=(float(p0[0]), float(p0[1])), end=(float(p3[0]), float(p3[1]))), False
        u_perp = np.array([-v[1] / chord, v[0] / chord], dtype=np.float64)
        s1 = float(np.dot(bez[1] - p0, u_perp))
        s2 = float(np.dot(bez[2] - p3, u_perp))
        # Straighten cubics whose handles lie cleanly along the chord
        if max(abs(s1), abs(s2)) <= max(0.45, tol * 0.48):
            line_dev, _ = cls._max_line_deviation(pts)
            if line_dev <= tol * 1.08:
                return Segment(kind="L", start=(float(p0[0]), float(p0[1])), end=(float(p3[0]), float(p3[1]))), False

        # Detect false S-inflections where handles oppose each other on a single-sided convex curve
        is_spurious_s = False
        if s1 * s2 < -0.20 * max(1.0, chord * 0.04):
            lat = (pts - p0) @ u_perp
            min_lat, max_lat = float(np.min(lat)), float(np.max(lat))
            if min(-min_lat, max_lat) <= max(0.50, tol * 0.72):
                is_spurious_s = True

        return (
            Segment(
                kind="C",
                start=(float(bez[0, 0]), float(bez[0, 1])),
                c1=(float(bez[1, 0]), float(bez[1, 1])),
                c2=(float(bez[2, 0]), float(bez[2, 1])),
                end=(float(bez[3, 0]), float(bez[3, 1])),
            ),
            is_spurious_s,
        )

    def _fit_cubic_recursive(
        self,
        pts: np.ndarray,
        t1: np.ndarray,
        t2: np.ndarray,
        tol: float,
        depth: int,
    ) -> List[Segment]:
        n = pts.shape[0]
        if n == 2:
            dist = float(np.linalg.norm(pts[1] - pts[0])) / 3.0
            c1 = pts[0] + t1 * dist
            c2 = pts[1] + t2 * dist
            return [
                Segment(
                    kind="C",
                    start=(float(pts[0, 0]), float(pts[0, 1])),
                    end=(float(pts[1, 0]), float(pts[1, 1])),
                    c1=(float(c1[0]), float(c1[1])),
                    c2=(float(c2[0]), float(c2[1])),
                )
            ]

        # Chord-length parameterization
        u = self._chord_length_params(pts)
        bez = self._generate_bezier(pts, u, t1, t2)
        max_err, split_idx = self._max_bezier_error(pts, bez, u)
        arc_len = float(np.sum(np.sqrt(np.sum(np.diff(pts, axis=0) ** 2, axis=1))))

        if max_err <= tol or (arc_len <= 5.5 and max_err <= tol * 1.5):
            bez = self._clamp_handles(bez, arc_len=arc_len)
            clamp_err, split_c = self._max_bezier_error(pts, bez, u)
            if clamp_err <= tol * 1.15 or n <= 4 or arc_len <= 6.5:
                seg_clean, bad_s = self._clean_cubic_segment(pts, bez, tol)
                if not bad_s or depth >= 3 or n <= 5 or arc_len <= 10.0:
                    if bad_s:
                        # Clamp opposing wiggle handle cleanly onto chord direction instead of emitting S-wiggle
                        p0, p3 = bez[0], bez[3]
                        v = p3 - p0
                        ch = float(np.linalg.norm(v))
                        if ch > 1e-6:
                            lat = (pts - p0) @ np.array([-v[1] / ch, v[0] / ch])
                            dom_sign = 1.0 if abs(float(np.max(lat))) >= abs(float(np.min(lat))) else -1.0
                            u_p = np.array([-v[1] / ch, v[0] / ch])
                            b_fix = bez.copy()
                            for ci, anc in ((1, 0), (2, 3)):
                                s_val = float(np.dot(b_fix[ci] - b_fix[anc], u_p))
                                if s_val * dom_sign < 0.0:
                                    b_fix[ci] = b_fix[ci] - s_val * u_p
                            seg_clean, _ = self._clean_cubic_segment(pts, b_fix, tol)
                    return [seg_clean]
            else:
                split_idx = split_c
                max_err = clamp_err

        if depth >= 4 or n <= 5 or arc_len <= 6.5:
            # Never fragment short tail spans into 1-3px micro-segments
            line_dev, _ = self._max_line_deviation(pts)
            if (line_dev <= tol * 1.30 or n <= 3 or arc_len <= 3.0) and max_err <= tol * 2.0:
                return [
                    Segment(
                        kind="L",
                        start=(float(pts[0, 0]), float(pts[0, 1])),
                        end=(float(pts[-1, 0]), float(pts[-1, 1])),
                    )
                ]
            if max_err > tol * 2.2 and n >= 6:
                simplified = self._douglas_peucker(pts, tol * 0.95)
                return [
                    Segment(
                        kind="L",
                        start=(float(simplified[i, 0]), float(simplified[i, 1])),
                        end=(float(simplified[i + 1, 0]), float(simplified[i + 1, 1])),
                    )
                    for i in range(len(simplified) - 1)
                ]
            bez = self._clamp_handles(bez, arc_len=arc_len)
            return [
                Segment(
                    kind="C",
                    start=(float(bez[0, 0]), float(bez[0, 1])),
                    c1=(float(bez[1, 0]), float(bez[1, 1])),
                    c2=(float(bez[2, 0]), float(bez[2, 1])),
                    end=(float(bez[3, 0]), float(bez[3, 1])),
                )
            ]

        # Newton-Raphson reparameterization pass before splitting
        if max_err < tol * 5.0:
            for _ in range(4):
                u = self._reparameterize(pts, bez, u)
                bez = self._generate_bezier(pts, u, t1, t2)
                max_err, split_idx = self._max_bezier_error(pts, bez, u)
                if max_err <= tol:
                    bez = self._clamp_handles(bez, arc_len=arc_len)
                    clamp_err, _ = self._max_bezier_error(pts, bez, u)
                    if clamp_err <= tol * 1.15:
                        seg_clean, bad_s = self._clean_cubic_segment(pts, bez, tol)
                        if not bad_s:
                            return [seg_clean]

        # Split at worst error point while avoiding short stub sub-spans on gentle curves
        split_idx = max(2, min(n - 3, split_idx)) if n >= 6 else max(1, min(n - 2, split_idx))
        min_half = 4.5 if tol >= 0.7 else 2.2
        c_left = float(np.linalg.norm(pts[split_idx] - pts[0]))
        c_right = float(np.linalg.norm(pts[-1] - pts[split_idx]))
        if (c_left < min_half or c_right < min_half) and arc_len >= 2.0 * min_half:
            mid = n // 2
            a_left = float(np.sum(np.sqrt(np.sum(np.diff(pts[: mid + 1], axis=0) ** 2, axis=1))))
            a_right = arc_len - a_left
            if a_left >= min_half and a_right >= min_half:
                split_idx = mid
            elif max_err <= tol * 1.8:
                bez = self._clamp_handles(bez, arc_len=arc_len)
                return [
                    Segment(
                        kind="C",
                        start=(float(bez[0, 0]), float(bez[0, 1])),
                        c1=(float(bez[1, 0]), float(bez[1, 1])),
                        c2=(float(bez[2, 0]), float(bez[2, 1])),
                        end=(float(bez[3, 0]), float(bez[3, 1])),
                    )
                ]
        center_tan = self._unit_tangent(pts[split_idx + 1] - pts[split_idx - 1])
        left = self._fit_cubic_recursive(pts[: split_idx + 1], t1, -center_tan, tol, depth + 1)
        right = self._fit_cubic_recursive(pts[split_idx:], center_tan, t2, tol, depth + 1)
        return left + right

    @staticmethod
    def _unit_tangent(v: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(v))
        if norm < 1e-9:
            return np.array([1.0, 0.0], dtype=np.float64)
        return v / norm

    @staticmethod
    def _chord_length_params(pts: np.ndarray) -> np.ndarray:
        diffs = np.diff(pts, axis=0)
        seg_lens = np.sqrt(np.sum(diffs * diffs, axis=1))
        cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total = cum[-1]
        if total < 1e-9:
            return np.linspace(0.0, 1.0, pts.shape[0])
        return cum / total

    @staticmethod
    def _generate_bezier(pts: np.ndarray, u: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
        p0, p3 = pts[0], pts[-1]
        b0 = (1.0 - u) ** 3
        b1 = 3.0 * ((1.0 - u) ** 2) * u
        b2 = 3.0 * (1.0 - u) * (u ** 2)
        b3 = u ** 3

        a1 = b1[:, None] * t1[None, :]
        a2 = b2[:, None] * t2[None, :]

        c00 = float(np.sum(a1 * a1))
        c01 = float(np.sum(a1 * a2))
        c11 = float(np.sum(a2 * a2))

        rhs = pts - (b0[:, None] * p0 + b1[:, None] * p0 + b2[:, None] * p3 + b3[:, None] * p3)
        x0 = float(np.sum(a1 * rhs))
        x1 = float(np.sum(a2 * rhs))

        det = c00 * c11 - c01 * c01
        chord = float(np.linalg.norm(p3 - p0))
        if abs(det) > 1e-9:
            alpha1 = (x0 * c11 - x1 * c01) / det
            alpha2 = (c00 * x1 - c01 * x0) / det
        else:
            alpha1 = alpha2 = chord / 3.0

        # Wu/Barsky heuristic fallback if negative or degenerate alpha
        seg_len = max(chord, 1e-6)
        if alpha1 < 1e-6 * seg_len or alpha2 < 1e-6 * seg_len:
            alpha1 = alpha2 = seg_len / 3.0

        return np.array([p0, p0 + t1 * alpha1, p3 + t2 * alpha2, p3], dtype=np.float64)

    @staticmethod
    def _eval_bezier(bez: np.ndarray, u: np.ndarray) -> np.ndarray:
        om = 1.0 - u
        return (
            (om ** 3)[:, None] * bez[0]
            + (3.0 * (om ** 2) * u)[:, None] * bez[1]
            + (3.0 * om * (u ** 2))[:, None] * bez[2]
            + (u ** 3)[:, None] * bez[3]
        )

    @classmethod
    def _max_bezier_error(cls, pts: np.ndarray, bez: np.ndarray, u: np.ndarray) -> Tuple[float, int]:
        eval_pts = cls._eval_bezier(bez, u)
        dists = np.sqrt(np.sum((pts - eval_pts) ** 2, axis=1))
        idx = int(np.argmax(dists))
        return float(dists[idx]), idx

    @classmethod
    def _reparameterize(cls, pts: np.ndarray, bez: np.ndarray, u: np.ndarray) -> np.ndarray:
        om = 1.0 - u
        q = cls._eval_bezier(bez, u)
        q1 = (
            3.0 * (om ** 2)[:, None] * (bez[1] - bez[0])
            + 6.0 * (om * u)[:, None] * (bez[2] - bez[1])
            + 3.0 * (u ** 2)[:, None] * (bez[3] - bez[2])
        )
        q2 = 6.0 * om[:, None] * (bez[2] - 2.0 * bez[1] + bez[0]) + 6.0 * u[:, None] * (bez[3] - 2.0 * bez[2] + bez[1])
        diff = q - pts
        num = np.sum(diff * q1, axis=1)
        den = np.sum(q1 * q1, axis=1) + np.sum(diff * q2, axis=1)
        u_new = np.where(np.abs(den) > 1e-9, u - num / den, u)
        u_new = np.clip(u_new, 0.0, 1.0)
        u_new[0] = 0.0
        u_new[-1] = 1.0
        return u_new

    @staticmethod
    def _clamp_handles(bez: np.ndarray, arc_len: Optional[float] = None) -> np.ndarray:
        """Prevent runaway ill-conditioned Bezier handles without crushing legitimate U-arcs."""
        out = bez.copy()
        chord = float(np.linalg.norm(bez[3] - bez[0]))
        base_arc = float(arc_len) if arc_len is not None else chord * 1.25
        max_handle = max(1.0, min(base_arc * 0.68, max(chord * 2.5, base_arc * 0.55)))
        if chord < 8.0:
            max_handle = min(max_handle, max(1.2, chord * 0.78))
        for ci, anchor in ((1, 0), (2, 3)):
            vec = bez[ci] - bez[anchor]
            d = float(np.linalg.norm(vec))
            if d > max_handle:
                out[ci] = bez[anchor] + vec * (max_handle / d)
        return out

    @staticmethod
    def _max_line_deviation(pts: np.ndarray) -> Tuple[float, int]:
        p0, p1 = pts[0], pts[-1]
        v = p1 - p0
        length = float(np.linalg.norm(v))
        if length < 1e-9:
            d = np.sqrt(np.sum((pts - p0) ** 2, axis=1))
            idx = int(np.argmax(d))
            return float(d[idx]), idx
        cross = np.abs(v[0] * (p0[1] - pts[:, 1]) - (p0[0] - pts[:, 0]) * v[1]) / length
        idx = int(np.argmax(cross))
        return float(cross[idx]), idx

    @classmethod
    def _douglas_peucker(cls, pts: np.ndarray, tol: float) -> np.ndarray:
        if pts.shape[0] <= 2:
            return pts
        max_d, idx = cls._max_line_deviation(pts)
        if max_d <= tol:
            return np.vstack([pts[0], pts[-1]])
        left = cls._douglas_peucker(pts[: idx + 1], tol)
        right = cls._douglas_peucker(pts[idx:], tol)
        return np.vstack([left[:-1], right])

    @staticmethod
    def _polygon_signed_area(pts: List[Tuple[int, int]]) -> float:
        arr = np.asarray(pts, dtype=np.float64)
        x = arr[:, 0]
        y = arr[:, 1]
        return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

    @staticmethod
    def _flatten_subpath_poly(sp: Subpath) -> np.ndarray:
        """Flatten cubic Beziers in a subpath to a dense polyline for accurate pointPolygonTest."""
        pts: List[Tuple[float, float]] = []
        for s in sp.segments:
            pts.append(s.start)
            if s.kind == "C" and s.c1 is not None and s.c2 is not None:
                for t in (0.25, 0.5, 0.75):
                    om = 1.0 - t
                    x = (om ** 3) * s.start[0] + 3 * (om ** 2) * t * s.c1[0] + 3 * om * (t ** 2) * s.c2[0] + (t ** 3) * s.end[0]
                    y = (om ** 3) * s.start[1] + 3 * (om ** 2) * t * s.c1[1] + 3 * om * (t ** 2) * s.c2[1] + (t ** 3) * s.end[1]
                    pts.append((x, y))
        return np.asarray(pts, dtype=np.float32)

    @staticmethod
    def _subpath_bbox(sp: Subpath) -> Tuple[float, float, float, float]:
        xs: List[float] = []
        ys: List[float] = []
        for s in sp.segments:
            xs.append(s.start[0])
            xs.append(s.end[0])
            ys.append(s.start[1])
            ys.append(s.end[1])
            if s.kind == "C" and s.c1 is not None and s.c2 is not None:
                for t in (0.25, 0.5, 0.75):
                    om = 1.0 - t
                    xs.append((om ** 3) * s.start[0] + 3 * (om ** 2) * t * s.c1[0] + 3 * om * (t ** 2) * s.c2[0] + (t ** 3) * s.end[0])
                    ys.append((om ** 3) * s.start[1] + 3 * (om ** 2) * t * s.c1[1] + 3 * om * (t ** 2) * s.c2[1] + (t ** 3) * s.end[1])
        return min(xs), min(ys), max(xs), max(ys)
