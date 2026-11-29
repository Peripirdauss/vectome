from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from .config import PipelineConfig
from .shape_reconstructor import ReconstructedShape, Segment, Subpath


class PathOptimizer:
    """Optimizes vector segments: flattens linear Beziers, merges collinear lines & smooth Bezier pairs."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def optimize(self, shapes: List[ReconstructedShape]) -> List[ReconstructedShape]:
        optimized: List[ReconstructedShape] = []
        shared_arc_cache: Dict[Any, List[Segment]] = {}
        for shape in shapes:
            new_subpaths: List[Subpath] = []
            for sp in shape.subpaths:
                if sp.arc_runs:
                    segs: List[Segment] = []
                    for key, is_rev, i0, i1 in sp.arc_runs:
                        raw_arc = sp.segments[i0:i1]
                        if not raw_arc:
                            continue
                        opt_arc = shared_arc_cache.get(key)
                        if opt_arc is None:
                            canon = [s.reversed() for s in reversed(raw_arc)] if is_rev else list(raw_arc)
                            arc_len = sum(math.hypot(s.end[0] - s.start[0], s.end[1] - s.start[1]) for s in canon)
                            opt_arc = self._optimize_segments(
                                canon,
                                is_small=(arc_len < 28.0),
                                large_shape=(arc_len >= 120.0),
                                sp_area=sp.area,
                                closed=False,
                            )
                            shared_arc_cache[key] = opt_arc
                        if is_rev:
                            segs.extend(s.reversed() for s in reversed(opt_arc))
                        else:
                            segs.extend(opt_arc)
                else:
                    segs = self._optimize_segments(
                        sp.segments,
                        is_small=shape.is_small_detail or shape.total_area < 90.0,
                        large_shape=(shape.total_area >= 600.0),
                        sp_area=sp.area,
                        closed=True,
                    )
                if len(segs) >= 2 and not self._is_collapsed_sliver(segs):
                    new_subpaths.append(Subpath(segments=segs, is_hole=sp.is_hole, area=sp.area, arc_runs=sp.arc_runs))
            if new_subpaths and any(not s.is_hole for s in new_subpaths):
                optimized.append(
                    ReconstructedShape(
                        cluster_id=shape.cluster_id,
                        hex_color=shape.hex_color,
                        rgb=shape.rgb,
                        subpaths=new_subpaths,
                        total_area=shape.total_area,
                        is_small_detail=shape.is_small_detail,
                        layer_depth=shape.layer_depth,
                        gradient=shape.gradient,
                    )
                )
        return optimized

    @staticmethod
    def _is_collapsed_sliver(segs: List[Segment]) -> bool:
        """Drop subpaths that simplified down to zero/sub-pixel invisible slivers."""
        pts: List[Tuple[float, float]] = []
        for s in segs:
            pts.append(s.start)
            if s.kind == "C" and s.c1 is not None and s.c2 is not None:
                pts.append((0.125 * s.start[0] + 0.375 * s.c1[0] + 0.375 * s.c2[0] + 0.125 * s.end[0],
                            0.125 * s.start[1] + 0.375 * s.c1[1] + 0.375 * s.c2[1] + 0.125 * s.end[1]))
        if len(pts) < 3:
            return True
        arr = np.asarray(pts, dtype=np.float64)
        bw = float(np.max(arr[:, 0]) - np.min(arr[:, 0]))
        bh = float(np.max(arr[:, 1]) - np.min(arr[:, 1]))
        if bw < 0.6 or bh < 0.6:
            return True
        x = arr[:, 0]
        y = arr[:, 1]
        vec_area = 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
        return vec_area < 0.35 or (vec_area < 1.1 and max(bw, bh) < 2.2)

    def _optimize_segments(
        self,
        segments: List[Segment],
        is_small: bool,
        large_shape: bool = False,
        sp_area: float = 0.0,
        closed: bool = True,
    ) -> List[Segment]:
        if not segments:
            return []

        eps = 0.14 if is_small else (0.34 if large_shape else 0.26)
        # 1. Convert flat Beziers (whose control points lie collinearly on start->end) into crisp 'L' segments
        flat_pass: List[Segment] = []
        for seg in segments:
            if seg.kind == "C" and seg.c1 is not None and seg.c2 is not None:
                d1 = self._point_line_dist(seg.c1, seg.start, seg.end)
                d2 = self._point_line_dist(seg.c2, seg.start, seg.end)
                if d1 <= eps and d2 <= eps:
                    flat_pass.append(Segment(kind="L", start=seg.start, end=seg.end))
                    continue
            flat_pass.append(seg)

        # 2. Drop tiny degenerate segments (< 0.05 px) while keeping connectivity
        non_degen: List[Segment] = []
        for seg in flat_pass:
            dist = math.hypot(seg.end[0] - seg.start[0], seg.end[1] - seg.start[1])
            if dist < 0.04 and seg.kind == "L":
                if non_degen:
                    prev = non_degen[-1]
                    non_degen[-1] = Segment(kind=prev.kind, start=prev.start, end=seg.end, c1=prev.c1, c2=prev.c2)
                continue
            non_degen.append(seg)

        if not non_degen:
            return flat_pass

        # 3. Merge consecutive collinear 'L' segments
        merged: List[Segment] = [non_degen[0]]
        for seg in non_degen[1:]:
            prev = merged[-1]
            if prev.kind == "L" and seg.kind == "L" and self._are_collinear(prev.start, prev.end, seg.end, eps):
                merged[-1] = Segment(kind="L", start=prev.start, end=seg.end)
            else:
                merged.append(seg)

        if (
            closed
            and len(merged) >= 3
            and merged[0].kind == "L"
            and merged[-1].kind == "L"
            and self._are_collinear(merged[-1].start, merged[-1].end, merged[0].end, eps)
        ):
            merged[0] = Segment(kind="L", start=merged[-1].start, end=merged[0].end)
            merged.pop()

        # 4. Consolidate consecutive smooth G1 pairs (C+C, L+C, C+L) into clean human cubics
        min_pair_req = 3 if closed else 2
        if len(merged) >= min_pair_req:
            if is_small:
                merge_tol = max(0.45, self.config.curve_fitting_tolerance * 0.65)
            elif large_shape:
                merge_tol = max(1.28, self.config.curve_fitting_tolerance * 1.55)
            else:
                merge_tol = max(0.95, self.config.curve_fitting_tolerance * 1.25)

            for _ in range(6):
                merged, changed = self._merge_smooth_bezier_pairs(merged, merge_tol, min_cos=0.88, closed=closed)
                if not changed or len(merged) < min_pair_req:
                    break

            # 5. Enforce human minimum node spacing so contours have spaced, sweeping anchors
            eff_area = sp_area if sp_area > 0.0 else (1000.0 if large_shape else (60.0 if is_small else 250.0))
            if eff_area >= 600.0:
                min_node_dist = 11.8
            elif eff_area >= 120.0 and not is_small:
                min_node_dist = 7.2
            else:
                min_node_dist = 2.8
            if not closed:
                min_node_dist = min(min_node_dist, 9.5)
            merged = self._enforce_min_node_distance(merged, min_node_dist, merge_tol * 1.15, closed=closed)

            # 6. Re-consolidate exposed smooth Bezier pairs after notch absorption, flatten near-straight cubics,
            #    damp 3-segment micro-wiggles, and fuse collinear lines
            for _ in range(4):
                merged, changed = self._merge_smooth_bezier_pairs(merged, merge_tol, min_cos=0.88, closed=closed)
                if not changed or len(merged) < min_pair_req:
                    break

            eps_flat_post = 0.42 if is_small else (0.68 if large_shape else 0.55)
            cleaned_post: List[Segment] = []
            for seg in merged:
                if seg.kind == "C" and seg.c1 is not None and seg.c2 is not None:
                    d1 = self._point_line_dist(seg.c1, seg.start, seg.end)
                    d2 = self._point_line_dist(seg.c2, seg.start, seg.end)
                    if d1 <= eps_flat_post and d2 <= eps_flat_post:
                        cleaned_post.append(Segment(kind="L", start=seg.start, end=seg.end))
                        continue
                cleaned_post.append(seg)
            merged = self._suppress_zigzag_wiggles(cleaned_post, tol=merge_tol * 0.90, closed=closed)

            eps_post = max(eps, 0.52 if large_shape else (0.36 if not is_small else eps))
            if len(merged) >= min_pair_req:
                post_l: List[Segment] = [merged[0]]
                for seg in merged[1:]:
                    prev = post_l[-1]
                    if prev.kind == "L" and seg.kind == "L" and self._are_collinear(prev.start, prev.end, seg.end, eps_post):
                        post_l[-1] = Segment(kind="L", start=prev.start, end=seg.end)
                    else:
                        post_l.append(seg)
                if (
                    closed
                    and len(post_l) >= 3
                    and post_l[0].kind == "L"
                    and post_l[-1].kind == "L"
                    and self._are_collinear(post_l[-1].start, post_l[-1].end, post_l[0].end, eps_post)
                ):
                    post_l[0] = Segment(kind="L", start=post_l[-1].start, end=post_l[0].end)
                    post_l.pop()
                merged = post_l

        return merged

    @classmethod
    def _merge_smooth_bezier_pairs(
        cls,
        segs: List[Segment],
        tol: float,
        min_cos: float = 0.90,
        closed: bool = True,
    ) -> Tuple[List[Segment], bool]:
        """Merge consecutive G1-smooth segment pairs (C+C, L+C, C+L) when a single Bezier fits within tol."""
        out: List[Segment] = []
        changed = False
        i = 0
        n = len(segs)
        while i < n:
            if i + 1 < n and (segs[i].kind == "C" or segs[i + 1].kind == "C"):
                merged_seg = cls._try_merge_two_cubics(segs[i], segs[i + 1], tol, min_cos=min_cos)
                if merged_seg is not None:
                    out.append(merged_seg)
                    i += 2
                    changed = True
                    continue
            out.append(segs[i])
            i += 1

        # Wrap-around merge ONLY on closed standalone loops (never open topological arcs!)
        if closed and len(out) >= 3 and (out[-1].kind == "C" or out[0].kind == "C"):
            wrap_seg = cls._try_merge_two_cubics(out[-1], out[0], tol, min_cos=min_cos)
            if wrap_seg is not None:
                out[0] = wrap_seg
                out.pop()
                changed = True

        return out, changed

    @classmethod
    def _try_absorb_pair(
        cls,
        s1: Segment,
        s2: Segment,
        tol: float,
        allow_corner_notch: bool,
    ) -> Segment | None:
        """Try collapsing (s1, s2) into one L or C segment within geometric tolerance."""
        cand = cls._try_merge_two_cubics(s1, s2, tol, min_cos=0.52)
        if cand is not None:
            return cand
        if allow_corner_notch:
            # Sample combined geometry directly to absorb tiny stair-steps/notches without keeping kink
            s1_c1, s1_c2 = cls._as_cubic_controls(s1)
            s2_c1, s2_c2 = cls._as_cubic_controls(s2)
            def _samp(s: Segment, c1: Tuple[float, float], c2: Tuple[float, float]) -> np.ndarray:
                ts = np.linspace(0.0, 1.0, 7)
                om = 1.0 - ts
                return (
                    (om ** 3)[:, None] * np.asarray(s.start, dtype=np.float64)
                    + (3.0 * (om ** 2) * ts)[:, None] * np.asarray(c1, dtype=np.float64)
                    + (3.0 * om * (ts ** 2))[:, None] * np.asarray(c2, dtype=np.float64)
                    + (ts ** 3)[:, None] * np.asarray(s.end, dtype=np.float64)
                )
            pts = np.vstack([_samp(s1, s1_c1, s1_c2), _samp(s2, s2_c1, s2_c2)[1:]])
            p0, p3 = pts[0], pts[-1]
            line_v = p3 - p0
            line_len = float(np.linalg.norm(line_v))
            if line_len > 1e-6:
                cross = np.abs(line_v[0] * (p0[1] - pts[:, 1]) - (p0[0] - pts[:, 0]) * line_v[1]) / line_len
                if float(np.max(cross)) <= tol * 0.85:
                    return Segment(kind="L", start=(float(p0[0]), float(p0[1])), end=(float(p3[0]), float(p3[1])))
            # Fallback to single cubic only on gentle/moderate turns (never > ~75 deg kink that causes S-loops)
            cand_free = cls._try_merge_two_cubics(s1, s2, tol * 0.95, min_cos=0.25)
            if cand_free is not None:
                return cand_free
        return None

    @classmethod
    def _suppress_zigzag_wiggles(cls, segs: List[Segment], tol: float, closed: bool = True) -> List[Segment]:
        """Collapse 3-segment rapid direction-flip wiggles (and Z seam when closed) into clean L or C."""
        min_len = 4 if closed else 3
        if len(segs) <= min_len:
            return segs

        def _try_collapse_triple(s0: Segment, s1: Segment, s2: Segment) -> Segment | None:
            v0 = (s0.end[0] - s0.start[0], s0.end[1] - s0.start[1])
            v1 = (s1.end[0] - s1.start[0], s1.end[1] - s1.start[1])
            v2 = (s2.end[0] - s2.start[0], s2.end[1] - s2.start[1])
            l1 = math.hypot(v1[0], v1[1])
            c1 = v0[0] * v1[1] - v0[1] * v1[0]
            c2 = v1[0] * v2[1] - v1[1] * v2[0]
            if l1 >= 12.0 or c1 * c2 >= 0.0:
                return None

            dev_ctrl = max(
                cls._point_line_dist(s1.start, s0.start, s2.end),
                cls._point_line_dist(s1.end, s0.start, s2.end),
            )
            for seg_m in (s0, s1, s2):
                if seg_m.kind == "C" and seg_m.c1 is not None and seg_m.c2 is not None:
                    dev_ctrl = max(
                        dev_ctrl,
                        cls._point_line_dist(seg_m.c1, s0.start, s2.end),
                        cls._point_line_dist(seg_m.c2, s0.start, s2.end),
                    )
            if dev_ctrl <= tol:
                return Segment(kind="L", start=s0.start, end=s2.end)

            # Also try bridging (s0+s1) + s2 smoothly when curving gently so curved wiggles become 1 smooth C
            if l1 < 8.5 and dev_ctrl <= tol * 3.5:
                m12 = cls._try_merge_two_cubics(s0, s1, tol * 1.05, min_cos=0.35)
                if m12 is not None:
                    m123 = cls._try_merge_two_cubics(m12, s2, tol * 1.05, min_cos=0.35)
                    if m123 is not None:
                        return m123
            return None

        out: List[Segment] = list(segs)
        for _ in range(3):
            if len(out) <= 4:
                break
            nxt: List[Segment] = []
            changed = False
            i = 0
            n = len(out)
            while i < n:
                if i + 2 < n and (len(nxt) + (n - i)) > 5:
                    cand = _try_collapse_triple(out[i], out[i + 1], out[i + 2])
                    if cand is not None:
                        nxt.append(cand)
                        i += 3
                        changed = True
                        continue
                nxt.append(out[i])
                i += 1
            # Also clean wiggles spanning the closed Z seam ONLY when closed
            if closed and len(nxt) >= 6:
                cand_seam = _try_collapse_triple(nxt[-1], nxt[0], nxt[1])
                if cand_seam is not None:
                    nxt[0] = cand_seam
                    del nxt[1]
                    nxt.pop()
                    changed = True
            if closed and len(nxt) >= 6:
                cand_seam2 = _try_collapse_triple(nxt[-2], nxt[-1], nxt[0])
                if cand_seam2 is not None:
                    nxt[0] = cand_seam2
                    nxt.pop()
                    nxt.pop()
                    changed = True
            out = nxt
            if not changed:
                break
        return out

    @classmethod
    def _enforce_min_node_distance(
        cls,
        segs: List[Segment],
        min_dist: float,
        tol: float,
        closed: bool = True,
    ) -> List[Segment]:
        """Absorb closely-packed (< min_dist) nodes into smooth neighboring segments without eating crisp corners."""
        min_count = 3 if closed else 2
        if len(segs) <= min_count or min_dist <= 0.5:
            return segs

        def _turn_cos(sa: Segment, sb: Segment) -> float:
            ax, ay = sa.end[0] - sa.start[0], sa.end[1] - sa.start[1]
            bx, by = sb.end[0] - sb.start[0], sb.end[1] - sb.start[1]
            na, nb = math.hypot(ax, ay), math.hypot(bx, by)
            if na < 1e-6 or nb < 1e-6:
                return 1.0
            return max(-1.0, min(1.0, (ax * bx + ay * by) / (na * nb)))

        cur = list(segs)
        for _ in range(6):
            changed = False
            n = len(cur)
            if n <= min_count:
                break
            out: List[Segment] = []
            i = 0
            while i < n:
                s = cur[i]
                d_s = math.hypot(s.end[0] - s.start[0], s.end[1] - s.start[1])
                if d_s < min_dist and (len(out) + (n - i)) > min_count:
                    is_notch = d_s < min(3.6, min_dist * 0.42)
                    if i + 1 < n:
                        allow_c = is_notch and _turn_cos(s, cur[i + 1]) >= 0.72
                        cand = cls._try_absorb_pair(s, cur[i + 1], tol, allow_corner_notch=allow_c)
                        if cand is not None:
                            out.append(cand)
                            i += 2
                            changed = True
                            continue
                    if out:
                        allow_c = is_notch and _turn_cos(out[-1], s) >= 0.72
                        cand = cls._try_absorb_pair(out[-1], s, tol, allow_corner_notch=allow_c)
                        if cand is not None:
                            out[-1] = cand
                            i += 1
                            changed = True
                            continue
                out.append(s)
                i += 1

            # Wrap-around short-segment cleanup ONLY on closed loops
            if closed and len(out) >= 4:
                d_last = math.hypot(out[-1].end[0] - out[-1].start[0], out[-1].end[1] - out[-1].start[1])
                d_first = math.hypot(out[0].end[0] - out[0].start[0], out[0].end[1] - out[0].start[1])
                short_d = min(d_last, d_first)
                if short_d < min_dist:
                    allow_c = (short_d < min(3.6, min_dist * 0.42)) and _turn_cos(out[-1], out[0]) >= 0.72
                    cand = cls._try_absorb_pair(out[-1], out[0], tol, allow_corner_notch=allow_c)
                    if cand is not None:
                        out[0] = cand
                        out.pop()
                        changed = True

            cur = out
            if not changed:
                break

        # Final chamfer bevel healing: extend adjacent clean segments past <2.5px clipped corners
        cur = cls._heal_corner_bevels(cur, min_dist=min_dist, tol=tol, closed=closed)
        return cur

    @staticmethod
    def _heal_corner_bevels(
        segs: List[Segment],
        min_dist: float,
        tol: float,
        closed: bool = True,
    ) -> List[Segment]:
        """Replace tiny clipped corner bevels between two clean edges with a single sharp vertex."""
        min_count = 3 if closed else 2
        if len(segs) <= min_count:
            return segs

        max_bevel = min(2.6, max(1.6, min_dist * 0.45))

        def _exit_dir(s: Segment) -> Optional[Tuple[float, float]]:
            if s.kind == "C" and s.c2 is not None:
                vx, vy = s.end[0] - s.c2[0], s.end[1] - s.c2[1]
                if math.hypot(vx, vy) >= 0.4:
                    nrm = math.hypot(vx, vy)
                    return (vx / nrm, vy / nrm)
            vx, vy = s.end[0] - s.start[0], s.end[1] - s.start[1]
            nrm = math.hypot(vx, vy)
            return (vx / nrm, vy / nrm) if nrm >= 1e-6 else None

        def _entry_dir(s: Segment) -> Optional[Tuple[float, float]]:
            if s.kind == "C" and s.c1 is not None:
                vx, vy = s.c1[0] - s.start[0], s.c1[1] - s.start[1]
                if math.hypot(vx, vy) >= 0.4:
                    nrm = math.hypot(vx, vy)
                    return (vx / nrm, vy / nrm)
            vx, vy = s.end[0] - s.start[0], s.end[1] - s.start[1]
            nrm = math.hypot(vx, vy)
            return (vx / nrm, vy / nrm) if nrm >= 1e-6 else None

        def _intersect_bevel(sa: Segment, sb: Segment, sc: Segment) -> Optional[Tuple[Segment, Segment]]:
            db = math.hypot(sb.end[0] - sb.start[0], sb.end[1] - sb.start[1])
            if db >= max_bevel:
                return None
            da = math.hypot(sa.end[0] - sa.start[0], sa.end[1] - sa.start[1])
            dc = math.hypot(sc.end[0] - sc.start[0], sc.end[1] - sc.start[1])
            if da < 3.2 or dc < 3.2:
                return None
            u = _exit_dir(sa)
            v = _entry_dir(sc)
            if u is None or v is None:
                return None
            cross = u[0] * v[1] - u[1] * v[0]
            dot = u[0] * v[0] + u[1] * v[1]
            if abs(cross) < 0.25 or dot > 0.85:
                return None
            dx = sc.start[0] - sa.end[0]
            dy = sc.start[1] - sa.end[1]
            t = (dx * v[1] - dy * v[0]) / cross
            s_param = (dx * u[1] - dy * u[0]) / cross
            if not (-0.35 <= t <= 2.4 and -2.4 <= s_param <= 0.35):
                return None
            ix = (sa.end[0] + t * u[0], sa.end[1] + t * u[1])
            mid = (0.5 * (sb.start[0] + sb.end[0]), 0.5 * (sb.start[1] + sb.end[1]))
            if math.hypot(ix[0] - mid[0], ix[1] - mid[1]) > max(2.0, tol * 1.5):
                return None
            # Update sa end (and c2 proportionally if cubic) and sc start
            if sa.kind == "C" and sa.c1 is not None and sa.c2 is not None:
                c2_a = (sa.c2[0] + 0.65 * (ix[0] - sa.end[0]), sa.c2[1] + 0.65 * (ix[1] - sa.end[1]))
                new_a = Segment(kind="C", start=sa.start, end=ix, c1=sa.c1, c2=c2_a)
            else:
                new_a = Segment(kind="L", start=sa.start, end=ix)
            if sc.kind == "C" and sc.c1 is not None and sc.c2 is not None:
                c1_c = (sc.c1[0] + 0.65 * (ix[0] - sc.start[0]), sc.c1[1] + 0.65 * (ix[1] - sc.start[1]))
                new_c = Segment(kind="C", start=ix, end=sc.end, c1=c1_c, c2=sc.c2)
            else:
                new_c = Segment(kind="L", start=ix, end=sc.end)
            return new_a, new_c

        cur = list(segs)
        for _ in range(3):
            if len(cur) <= min_count:
                break
            out: List[Segment] = []
            changed = False
            i = 0
            n = len(cur)
            while i < n:
                if out and i + 1 < n and (len(out) + (n - i) - 1) >= min_count:
                    pair = _intersect_bevel(out[-1], cur[i], cur[i + 1])
                    if pair is not None:
                        out[-1] = pair[0]
                        out.append(pair[1])
                        i += 2
                        changed = True
                        continue
                out.append(cur[i])
                i += 1
            if closed and len(out) >= 4:
                pair = _intersect_bevel(out[-1], out[0], out[1])
                if pair is not None:
                    out[-1] = pair[0]
                    out[1] = pair[1]
                    out.pop(0)
                    changed = True
                elif len(out) >= 4:
                    pair = _intersect_bevel(out[-2], out[-1], out[0])
                    if pair is not None:
                        out[-2] = pair[0]
                        out[0] = pair[1]
                        out.pop()
                        changed = True
            cur = out
            if not changed:
                break
        return cur

    @staticmethod
    def _as_cubic_controls(s: Segment) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        if s.kind == "C" and s.c1 is not None and s.c2 is not None:
            return s.c1, s.c2
        c1 = (
            s.start[0] + (s.end[0] - s.start[0]) / 3.0,
            s.start[1] + (s.end[1] - s.start[1]) / 3.0,
        )
        c2 = (
            s.start[0] + 2.0 * (s.end[0] - s.start[0]) / 3.0,
            s.start[1] + 2.0 * (s.end[1] - s.start[1]) / 3.0,
        )
        return c1, c2

    @classmethod
    def _try_merge_two_cubics(
        cls,
        s1: Segment,
        s2: Segment,
        tol: float,
        min_cos: float = 0.90,
    ) -> Segment | None:
        s1_c1, s1_c2 = cls._as_cubic_controls(s1)
        s2_c1, s2_c2 = cls._as_cubic_controls(s2)
        # Check tangent continuity at shared knot
        v_in = (s1.end[0] - s1_c2[0], s1.end[1] - s1_c2[1])
        v_out = (s2_c1[0] - s2.start[0], s2_c1[1] - s2.start[1])
        n_in = math.hypot(v_in[0], v_in[1])
        n_out = math.hypot(v_out[0], v_out[1])
        if n_in < 1e-5 or n_out < 1e-5:
            return None
        cos_a = max(-1.0, min(1.0, (v_in[0] * v_out[0] + v_in[1] * v_out[1]) / (n_in * n_out)))
        if cos_a < min_cos:
            return None

        # Sample points along both segments
        def sample_seg(s: Segment, sc1: Tuple[float, float], sc2: Tuple[float, float], k: int = 9) -> np.ndarray:
            ts = np.linspace(0.0, 1.0, k)
            om = 1.0 - ts
            p0 = np.asarray(s.start, dtype=np.float64)
            p1 = np.asarray(sc1, dtype=np.float64)
            p2 = np.asarray(sc2, dtype=np.float64)
            p3 = np.asarray(s.end, dtype=np.float64)
            return (
                (om ** 3)[:, None] * p0
                + (3.0 * (om ** 2) * ts)[:, None] * p1
                + (3.0 * om * (ts ** 2))[:, None] * p2
                + (ts ** 3)[:, None] * p3
            )

        pts = np.vstack([sample_seg(s1, s1_c1, s1_c2, 9), sample_seg(s2, s2_c1, s2_c2, 9)[1:]])
        p0, p3 = pts[0], pts[-1]
        t1 = np.asarray(s1_c1, dtype=np.float64) - p0
        t2 = np.asarray(s2_c2, dtype=np.float64) - p3
        nt1 = float(np.linalg.norm(t1))
        nt2 = float(np.linalg.norm(t2))
        if nt1 < 1e-6 or nt2 < 1e-6:
            return None
        t1 /= nt1
        t2 /= nt2

        diffs = np.diff(pts, axis=0)
        seg_l = np.sqrt(np.sum(diffs * diffs, axis=1))
        cum = np.concatenate([[0.0], np.cumsum(seg_l)])
        if cum[-1] < 1e-6:
            return None
        u = cum / cum[-1]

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
        if abs(det) < 1e-9:
            return None
        alpha1 = (x0 * c11 - x1 * c01) / det
        alpha2 = (c00 * x1 - c01 * x0) / det
        chord = float(np.linalg.norm(p3 - p0))
        max_h = max(0.75, chord * 0.75)
        if alpha1 <= 0.0 or alpha2 <= 0.0 or alpha1 > max_h or alpha2 > max_h:
            return None

        c1_new = p0 + t1 * alpha1
        c2_new = p3 + t2 * alpha2
        fit_pts = (
            b0[:, None] * p0
            + b1[:, None] * c1_new
            + b2[:, None] * c2_new
            + b3[:, None] * p3
        )
        max_err = float(np.max(np.sqrt(np.sum((pts - fit_pts) ** 2, axis=1))))
        if max_err > tol:
            return None

        # Reject spurious S-inflections when input segments curve consistently on one side of chord
        if chord > 4.0:
            u_perp = np.array([-(p3[1] - p0[1]) / chord, (p3[0] - p0[0]) / chord], dtype=np.float64)
            s_out1 = float(np.dot(c1_new - p0, u_perp))
            s_out2 = float(np.dot(c2_new - p3, u_perp))
            if s_out1 * s_out2 < -0.25 * max(1.0, chord * 0.04):
                lat_in = (pts - p0) @ u_perp
                if min(-float(np.min(lat_in)), float(np.max(lat_in))) <= max(0.50, tol * 0.72):
                    return None

        return Segment(
            kind="C",
            start=(float(p0[0]), float(p0[1])),
            c1=(float(c1_new[0]), float(c1_new[1])),
            c2=(float(c2_new[0]), float(c2_new[1])),
            end=(float(p3[0]), float(p3[1])),
        )

    @staticmethod
    def _point_line_dist(pt: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
        vx, vy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(vx, vy)
        if length < 1e-9:
            return math.hypot(pt[0] - a[0], pt[1] - a[1])
        return abs(vx * (a[1] - pt[1]) - (a[0] - pt[0]) * vy) / length

    @classmethod
    def _are_collinear(
        cls,
        a: Tuple[float, float],
        b: Tuple[float, float],
        c: Tuple[float, float],
        tol: float,
    ) -> bool:
        abx, aby = b[0] - a[0], b[1] - a[1]
        bcx, bcy = c[0] - b[0], c[1] - b[1]
        if (abx * bcx + aby * bcy) <= 0.0:
            return False  # reversal / sharp turn
        return cls._point_line_dist(b, a, c) <= tol
