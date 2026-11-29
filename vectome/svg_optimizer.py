from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

from .config import PipelineConfig
from .shape_reconstructor import ReconstructedShape, Segment, Subpath


class SVGOptimizer:
    """Emits clean, valid, editor-compatible SVG with minimal redundancy."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def render(
        self,
        shapes: List[ReconstructedShape],
        width: int,
        height: int,
        debug_info: Optional[Dict[str, object]] = None,
    ) -> Tuple[str, int, int]:
        """Generate optimized SVG string.

        Returns:
            (svg_string, path_count, total_command_count)
        """
        prec = max(1, min(4, int(self.config.path_precision)))
        fill_rule = self.config.fill_rule if self.config.fill_rule in ("evenodd", "nonzero") else "evenodd"

        lines: List[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" preserveAspectRatio="xMidYMid meet">'
        ]

        if self.config.include_debug_svg_metadata and debug_info is not None:
            safe_json = json.dumps(debug_info, sort_keys=True).replace("--", "-")
            lines.append(f"  <!-- vectome-debug: {safe_json} -->")

        # Detect clean full-canvas backdrop shape (covers >= 35% of canvas and spans all 4 borders)
        # Emit it as a single clean <rect> instead of a giant path with dozens of punched holes!
        backdrop_hex: Optional[str] = None
        filtered_shapes: List[ReconstructedShape] = []
        canvas_area = float(width * height)
        if self.config.optimize_svg and canvas_area > 0:
            for s in shapes:
                if (
                    backdrop_hex is None
                    and s.gradient is None
                    and s.total_area >= 0.35 * canvas_area
                    and self._touches_all_borders(s, width, height)
                ):
                    backdrop_hex = s.hex_color
                    continue
                filtered_shapes.append(s)
        else:
            filtered_shapes = shapes

        # Emit SVG gradient definitions when continuous shading/glows were reconstructed
        seen_grads: Dict[str, object] = {}
        for s in filtered_shapes:
            if s.gradient is not None and s.gradient.grad_id not in seen_grads:
                seen_grads[s.gradient.grad_id] = s.gradient
        if seen_grads:
            lines.append("  <defs>")
            for g in seen_grads.values():
                if getattr(g, "kind", "linear") == "radial":
                    lines.append(
                        f'    <radialGradient id="{g.grad_id}" gradientUnits="userSpaceOnUse" '
                        f'cx="{self._fmt(g.cx, prec)}" cy="{self._fmt(g.cy, prec)}" r="{self._fmt(g.r, prec)}">'
                    )
                    tag_close = "    </radialGradient>"
                else:
                    lines.append(
                        f'    <linearGradient id="{g.grad_id}" gradientUnits="userSpaceOnUse" '
                        f'x1="{self._fmt(g.x1, prec)}" y1="{self._fmt(g.y1, prec)}" '
                        f'x2="{self._fmt(g.x2, prec)}" y2="{self._fmt(g.y2, prec)}">'
                    )
                    tag_close = "    </linearGradient>"
                for off, col in g.stops:
                    lines.append(f'      <stop offset="{off:.3f}" stop-color="{col}"/>')
                lines.append(tag_close)
            lines.append("  </defs>")

        path_count = 0
        total_commands = 0
        if backdrop_hex is not None:
            lines.append(f'  <rect width="{width}" height="{height}" fill="{backdrop_hex}"/>')
            path_count += 1
            total_commands += 4

        if self.config.group_by_color:
            by_color: Dict[str, List[ReconstructedShape]] = {}
            for s in filtered_shapes:
                fill_ref = f"url(#{s.gradient.grad_id})" if s.gradient is not None else s.hex_color
                by_color.setdefault(fill_ref, []).append(s)
            for hex_col, grp in by_color.items():
                if len(grp) == 1:
                    d_str, n_cmd = self._encode_shape(grp[0], prec)
                    if d_str:
                        lines.append(f'  <path fill="{hex_col}" fill-rule="{fill_rule}" d="{d_str}"/>')
                        path_count += 1
                        total_commands += n_cmd
                else:
                    lines.append(f'  <g fill="{hex_col}" fill-rule="{fill_rule}">')
                    for s in grp:
                        d_str, n_cmd = self._encode_shape(s, prec)
                        if d_str:
                            lines.append(f'    <path d="{d_str}"/>')
                            path_count += 1
                            total_commands += n_cmd
                    lines.append("  </g>")
        else:
            # Group by (layer_depth, fill_ref) so nested foreground details render cleanly on top
            # of unbroken base shapes, rather than punching jagged jigsaw holes through them.
            if self.config.optimize_svg:
                merged_subpaths: Dict[Tuple[int, str], List[Subpath]] = {}
                layer_order: List[Tuple[int, str]] = []
                layer_area: Dict[Tuple[int, str], float] = {}
                for s in filtered_shapes:
                    fill_ref = f"url(#{s.gradient.grad_id})" if s.gradient is not None else s.hex_color
                    key = (s.layer_depth, fill_ref)
                    if key not in merged_subpaths:
                        merged_subpaths[key] = []
                        layer_order.append(key)
                        layer_area[key] = 0.0
                    merged_subpaths[key].extend(s.subpaths)
                    layer_area[key] += s.total_area

                layer_order.sort(key=lambda k: (k[0], -layer_area[k], k[1]))
                n_layers = len(layer_order)
                max_depth = max((k[0] for k in layer_order), default=0)
                seam_sw = round(max(0.26, min(0.42, 0.00040 * min(width, height))), 2)
                for layer_idx, key in enumerate(layer_order):
                    depth_val, hex_col = key
                    d_str, n_cmd = self._encode_subpaths(merged_subpaths[key], prec)
                    if d_str:
                        # Seal sub-pixel SVG anti-aliasing conflation hairlines between stacked layers
                        # by adding a tiny underlying stroke on non-topmost layers on >= 256px art.
                        if n_layers >= 2 and (depth_val < max_depth or layer_idx < n_layers - 1) and min(width, height) >= 256:
                            lines.append(
                                f'  <path fill="{hex_col}" fill-rule="{fill_rule}" '
                                f'stroke="{hex_col}" stroke-width="{seam_sw}" stroke-linejoin="round" d="{d_str}"/>'
                            )
                        else:
                            lines.append(f'  <path fill="{hex_col}" fill-rule="{fill_rule}" d="{d_str}"/>')
                        path_count += 1
                        total_commands += n_cmd
            else:
                for s in filtered_shapes:
                    fill_ref = f"url(#{s.gradient.grad_id})" if s.gradient is not None else s.hex_color
                    d_str, n_cmd = self._encode_shape(s, prec)
                    if d_str:
                        lines.append(f'  <path fill="{fill_ref}" fill-rule="{fill_rule}" d="{d_str}"/>')
                        path_count += 1
                        total_commands += n_cmd

        lines.append("</svg>")
        return "\n".join(lines), path_count, total_commands

    @staticmethod
    def _touches_all_borders(shape: ReconstructedShape, width: int, height: int) -> bool:
        if not shape.subpaths:
            return False
        outer = shape.subpaths[0]
        xs = [s.start[0] for s in outer.segments] + [s.end[0] for s in outer.segments]
        ys = [s.start[1] for s in outer.segments] + [s.end[1] for s in outer.segments]
        if not xs or not ys:
            return False
        return min(xs) <= 1.0 and min(ys) <= 1.0 and max(xs) >= width - 1.0 and max(ys) >= height - 1.0

    def _encode_shape(self, shape: ReconstructedShape, prec: int) -> Tuple[str, int]:
        return self._encode_subpaths(shape.subpaths, prec)

    def _encode_subpaths(self, subpaths: List[Subpath], prec: int) -> Tuple[str, int]:
        parts: List[str] = []
        cmd_count = 0
        for sp in subpaths:
            if not sp.segments:
                continue
            sx, sy = sp.segments[0].start
            parts.append(f"M{self._fmt(sx, prec)} {self._fmt(sy, prec)}")
            cmd_count += 1
            cur_x, cur_y = sx, sy

            for idx, seg in enumerate(sp.segments):
                ex, ey = seg.end
                # Last segment closing back to start -> emit Z directly if it's a line!
                is_last = idx == len(sp.segments) - 1
                if seg.kind == "L":
                    if is_last and abs(ex - sx) < 1e-3 and abs(ey - sy) < 1e-3:
                        continue
                    if abs(ex - cur_x) < 1e-4 and abs(ey - cur_y) < 1e-4:
                        continue
                    if abs(ey - cur_y) < 1e-4:
                        parts.append(f"H{self._fmt(ex, prec)}")
                    elif abs(ex - cur_x) < 1e-4:
                        parts.append(f"V{self._fmt(ey, prec)}")
                    else:
                        parts.append(f"L{self._fmt(ex, prec)} {self._fmt(ey, prec)}")
                    cmd_count += 1
                else:
                    c1x, c1y = seg.c1 if seg.c1 is not None else (cur_x, cur_y)
                    c2x, c2y = seg.c2 if seg.c2 is not None else (ex, ey)
                    parts.append(
                        f"C{self._fmt(c1x, prec)} {self._fmt(c1y, prec)} "
                        f"{self._fmt(c2x, prec)} {self._fmt(c2y, prec)} "
                        f"{self._fmt(ex, prec)} {self._fmt(ey, prec)}"
                    )
                    cmd_count += 1
                cur_x, cur_y = ex, ey

            parts.append("Z")
            cmd_count += 1

        return "".join(parts), cmd_count

    @staticmethod
    def _fmt(val: float, prec: int) -> str:
        s = f"{val:.{prec}f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return "0" if s == "-0" else s
