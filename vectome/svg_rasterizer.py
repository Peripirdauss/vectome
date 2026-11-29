from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

_CMD_TOKEN_RE = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])|([-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?)")
_TRANSFORM_RE = re.compile(r"(translate|scale|matrix)\s*\(([^)]+)\)")


def parse_hex_color(color_str: Optional[str]) -> Optional[Tuple[int, int, int, int]]:
    """Parse #rgb, #rrggbb, rgb(...), or basic CSS color names into (R, G, B, A)."""
    if not color_str:
        return None
    s = color_str.strip().lower()
    if s in ("none", "transparent"):
        return None
    if s == "black":
        return (0, 0, 0, 255)
    if s == "white":
        return (255, 255, 255, 255)
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            r, g, b = (int(c * 2, 16) for c in h)
            return (r, g, b, 255)
        if len(h) == 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
        if len(h) == 8:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16))
    if s.startswith("rgb(") and s.endswith(")"):
        parts = [int(float(x.strip())) for x in s[4:-1].split(",")]
        if len(parts) >= 3:
            return (parts[0], parts[1], parts[2], 255)
    return (0, 0, 0, 255)


def parse_transform(t_str: Optional[str]) -> Tuple[float, float, float, float, float, float]:
    """Return affine 2D matrix (a, b, c, d, e, f) representing x' = a*x + c*y + e, y' = b*x + d*y + f."""
    a, b, c, d, e, f = 1.0, 0.0, 0.0, 1.0, 0.0, 0.0
    if not t_str:
        return a, b, c, d, e, f
    for kind, args_str in _TRANSFORM_RE.findall(t_str):
        vals = [float(x) for x in re.split(r"[\s,]+", args_str.strip()) if x]
        if kind == "translate" and len(vals) >= 1:
            tx = vals[0]
            ty = vals[1] if len(vals) >= 2 else 0.0
            na, nb, nc, nd, ne, nf = 1.0, 0.0, 0.0, 1.0, tx, ty
        elif kind == "scale" and len(vals) >= 1:
            sx = vals[0]
            sy = vals[1] if len(vals) >= 2 else sx
            na, nb, nc, nd, ne, nf = sx, 0.0, 0.0, sy, 0.0, 0.0
        elif kind == "matrix" and len(vals) == 6:
            na, nb, nc, nd, ne, nf = vals
        else:
            continue
        # Multiply (a,b,c,d,e,f) * (na,nb,nc,nd,ne,nf)
        a, b, c, d, e, f = (
            a * na + c * nb,
            b * na + d * nb,
            a * nc + c * nd,
            b * nc + d * nd,
            a * ne + c * nf + e,
            b * ne + d * nf + f,
        )
    return a, b, c, d, e, f


def _compose_affine(
    m1: Tuple[float, float, float, float, float, float],
    m2: Tuple[float, float, float, float, float, float],
) -> Tuple[float, float, float, float, float, float]:
    a, b, c, d, e, f = m1
    na, nb, nc, nd, ne, nf = m2
    return (
        a * na + c * nb,
        b * na + d * nb,
        a * nc + c * nd,
        b * nc + d * nd,
        a * ne + c * nf + e,
        b * ne + d * nf + f,
    )


def _flatten_cubic(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    steps: int = 10,
) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / steps
        om = 1.0 - t
        x = (om ** 3) * p0[0] + 3 * (om ** 2) * t * p1[0] + 3 * om * (t ** 2) * p2[0] + (t ** 3) * p3[0]
        y = (om ** 3) * p0[1] + 3 * (om ** 2) * t * p1[1] + 3 * om * (t ** 2) * p2[1] + (t ** 3) * p3[1]
        pts.append((x, y))
    return pts


def _flatten_quad(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    steps: int = 8,
) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / steps
        om = 1.0 - t
        x = (om ** 2) * p0[0] + 2 * om * t * p1[0] + (t ** 2) * p2[0]
        y = (om ** 2) * p0[1] + 2 * om * t * p1[1] + (t ** 2) * p2[1]
        pts.append((x, y))
    return pts


def parse_svg_path_subpaths(d: str) -> List[List[Tuple[float, float]]]:
    """Parse an SVG path `d` string into flattened polygon subpaths."""
    tokens: List[str] = []
    for m in _CMD_TOKEN_RE.finditer(d):
        tokens.append(m.group(1) or m.group(2))

    subpaths: List[List[Tuple[float, float]]] = []
    cur_poly: List[Tuple[float, float]] = []
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    last_c2: Optional[Tuple[float, float]] = None
    last_q1: Optional[Tuple[float, float]] = None
    last_cmd = ""

    i = 0
    n = len(tokens)

    def has_num(idx: int) -> bool:
        return idx < n and not tokens[idx].isalpha()

    while i < n:
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
        else:
            # Implicit repeated command
            cmd = "L" if last_cmd == "M" else ("l" if last_cmd == "m" else last_cmd)

        if cmd in ("Z", "z"):
            if cur_poly:
                subpaths.append(cur_poly)
                cur_poly = []
            cx, cy = sx, sy
            last_c2 = None
            last_q1 = None
            last_cmd = cmd
            continue

        if cmd == "M":
            if cur_poly:
                subpaths.append(cur_poly)
                cur_poly = []
            cx, cy = float(tokens[i]), float(tokens[i + 1])
            i += 2
            sx, sy = cx, cy
            cur_poly.append((cx, cy))
            last_cmd = "M"
            while has_num(i):
                cx, cy = float(tokens[i]), float(tokens[i + 1])
                i += 2
                cur_poly.append((cx, cy))
                last_cmd = "L"
            last_c2 = None
            last_q1 = None
            continue

        if cmd == "m":
            if cur_poly:
                subpaths.append(cur_poly)
                cur_poly = []
            cx += float(tokens[i])
            cy += float(tokens[i + 1])
            i += 2
            sx, sy = cx, cy
            cur_poly.append((cx, cy))
            last_cmd = "m"
            while has_num(i):
                cx += float(tokens[i])
                cy += float(tokens[i + 1])
                i += 2
                cur_poly.append((cx, cy))
                last_cmd = "l"
            last_c2 = None
            last_q1 = None
            continue

        if cmd == "L":
            while has_num(i):
                cx, cy = float(tokens[i]), float(tokens[i + 1])
                i += 2
                cur_poly.append((cx, cy))
        elif cmd == "l":
            while has_num(i):
                cx += float(tokens[i])
                cy += float(tokens[i + 1])
                i += 2
                cur_poly.append((cx, cy))
        elif cmd == "H":
            while has_num(i):
                cx = float(tokens[i])
                i += 1
                cur_poly.append((cx, cy))
        elif cmd == "h":
            while has_num(i):
                cx += float(tokens[i])
                i += 1
                cur_poly.append((cx, cy))
        elif cmd == "V":
            while has_num(i):
                cy = float(tokens[i])
                i += 1
                cur_poly.append((cx, cy))
        elif cmd == "v":
            while has_num(i):
                cy += float(tokens[i])
                i += 1
                cur_poly.append((cx, cy))
        elif cmd == "C":
            while has_num(i):
                x1, y1 = float(tokens[i]), float(tokens[i + 1])
                x2, y2 = float(tokens[i + 2]), float(tokens[i + 3])
                x3, y3 = float(tokens[i + 4]), float(tokens[i + 5])
                i += 6
                cur_poly.extend(_flatten_cubic((cx, cy), (x1, y1), (x2, y2), (x3, y3)))
                last_c2 = (x2, y2)
                cx, cy = x3, y3
        elif cmd == "c":
            while has_num(i):
                x1, y1 = cx + float(tokens[i]), cy + float(tokens[i + 1])
                x2, y2 = cx + float(tokens[i + 2]), cy + float(tokens[i + 3])
                x3, y3 = cx + float(tokens[i + 4]), cy + float(tokens[i + 5])
                i += 6
                cur_poly.extend(_flatten_cubic((cx, cy), (x1, y1), (x2, y2), (x3, y3)))
                last_c2 = (x2, y2)
                cx, cy = x3, y3
        elif cmd == "S":
            while has_num(i):
                x1, y1 = (2 * cx - last_c2[0], 2 * cy - last_c2[1]) if last_c2 else (cx, cy)
                x2, y2 = float(tokens[i]), float(tokens[i + 1])
                x3, y3 = float(tokens[i + 2]), float(tokens[i + 3])
                i += 4
                cur_poly.extend(_flatten_cubic((cx, cy), (x1, y1), (x2, y2), (x3, y3)))
                last_c2 = (x2, y2)
                cx, cy = x3, y3
        elif cmd == "s":
            while has_num(i):
                x1, y1 = (2 * cx - last_c2[0], 2 * cy - last_c2[1]) if last_c2 else (cx, cy)
                x2, y2 = cx + float(tokens[i]), cy + float(tokens[i + 1])
                x3, y3 = cx + float(tokens[i + 2]), cy + float(tokens[i + 3])
                i += 4
                cur_poly.extend(_flatten_cubic((cx, cy), (x1, y1), (x2, y2), (x3, y3)))
                last_c2 = (x2, y2)
                cx, cy = x3, y3
        elif cmd == "Q":
            while has_num(i):
                x1, y1 = float(tokens[i]), float(tokens[i + 1])
                x2, y2 = float(tokens[i + 2]), float(tokens[i + 3])
                i += 4
                cur_poly.extend(_flatten_quad((cx, cy), (x1, y1), (x2, y2)))
                last_q1 = (x1, y1)
                cx, cy = x2, y2
        elif cmd == "q":
            while has_num(i):
                x1, y1 = cx + float(tokens[i]), cy + float(tokens[i + 1])
                x2, y2 = cx + float(tokens[i + 2]), cy + float(tokens[i + 3])
                i += 4
                cur_poly.extend(_flatten_quad((cx, cy), (x1, y1), (x2, y2)))
                last_q1 = (x1, y1)
                cx, cy = x2, y2
        elif cmd in ("T", "t"):
            while has_num(i):
                x1, y1 = (2 * cx - last_q1[0], 2 * cy - last_q1[1]) if last_q1 else (cx, cy)
                if cmd == "T":
                    x2, y2 = float(tokens[i]), float(tokens[i + 1])
                else:
                    x2, y2 = cx + float(tokens[i]), cy + float(tokens[i + 1])
                i += 2
                cur_poly.extend(_flatten_quad((cx, cy), (x1, y1), (x2, y2)))
                last_q1 = (x1, y1)
                cx, cy = x2, y2
        elif cmd in ("A", "a"):
            while has_num(i):
                # Approximate arc endpoint segment cleanly
                ex = float(tokens[i + 5]) if cmd == "A" else cx + float(tokens[i + 5])
                ey = float(tokens[i + 6]) if cmd == "A" else cy + float(tokens[i + 6])
                i += 7
                cur_poly.append((ex, ey))
                cx, cy = ex, ey
        else:
            # Unknown command, advance safely
            while has_num(i):
                i += 1

        if cmd not in ("C", "c", "S", "s"):
            last_c2 = None
        if cmd not in ("Q", "q", "T", "t"):
            last_q1 = None
        last_cmd = cmd

    if cur_poly:
        subpaths.append(cur_poly)
    return subpaths


def count_svg_stats(svg: str) -> Tuple[int, int, int, int]:
    """Return (path_count, total_commands, total_anchors, unique_colors)."""
    root = ET.fromstring(svg)
    path_count = 0
    total_commands = 0
    total_anchors = 0
    colors = set()
    grad_stops: dict[str, list[str]] = {}

    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag in ("linearGradient", "radialGradient") and "id" in elem.attrib:
            gid = elem.attrib["id"]
            grad_stops[gid] = [
                ch.attrib["stop-color"].lower()
                for ch in elem
                if ch.tag.split("}")[-1] == "stop" and ch.attrib.get("stop-color")
            ]

    def _add_fill_colors(fill_val: Optional[str]) -> None:
        if not fill_val or fill_val.lower() in ("none", "transparent"):
            return
        fl = fill_val.strip()
        if fl.startswith("url(#") and fl.endswith(")"):
            gid = fl[5:-1]
            if gid in grad_stops and grad_stops[gid]:
                colors.update(grad_stops[gid])
                return
        colors.add(fl.lower())

    def walk(elem: ET.Element, parent_fill: Optional[str]) -> None:
        nonlocal path_count, total_commands, total_anchors
        fill = elem.attrib.get("fill", parent_fill)
        tag = elem.tag.split("}")[-1]
        if tag == "path":
            path_count += 1
            _add_fill_colors(fill)
            d = elem.attrib.get("d", "")
            cmds = [m.group(1) for m in _CMD_TOKEN_RE.finditer(d) if m.group(1)]
            total_commands += len(cmds)
            total_anchors += sum(1 for c in cmds if c not in ("Z", "z"))
        elif tag in ("rect", "circle", "ellipse", "polygon"):
            path_count += 1
            _add_fill_colors(fill)
            total_commands += 4
            total_anchors += 4
        for child in elem:
            walk(child, fill)

    walk(root, None)
    return path_count, total_commands, total_anchors, len(colors)


def rasterize_svg(svg: str, width: int, height: int, supersample: int = 2) -> np.ndarray:
    """Rasterize an SVG string into an (H, W, 4) uint8 RGBA image (resvg_py when available, OpenCV fallback)."""
    try:
        import resvg_py  # type: ignore

        png_bytes = resvg_py.svg_to_bytes(svg_string=svg, width=int(width), height=int(height))
        arr = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is not None and arr.shape[0] == height and arr.shape[1] == width:
            if arr.ndim == 2:
                return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGBA)
            if arr.shape[2] == 4:
                return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
            return cv2.cvtColor(arr, cv2.COLOR_BGR2RGBA)
    except Exception:
        pass

    root = ET.fromstring(svg)
    vb = root.attrib.get("viewBox")
    if vb:
        parts = [float(x) for x in re.split(r"[\s,]+", vb.strip()) if x]
        vb_x, vb_y, vb_w, vb_h = parts[0], parts[1], parts[2], parts[3]
    else:
        vb_x, vb_y = 0.0, 0.0
        vb_w = float(re.sub(r"[^0-9.]", "", root.attrib.get("width", str(width))) or width)
        vb_h = float(re.sub(r"[^0-9.]", "", root.attrib.get("height", str(height))) or height)

    ss = max(1, supersample)
    cw, ch = width * ss, height * ss
    sx = cw / max(1e-6, vb_w)
    sy = ch / max(1e-6, vb_h)
    base_tf = (sx, 0.0, 0.0, sy, -vb_x * sx - 0.5, -vb_y * sy - 0.5)

    canvas = np.zeros((ch, cw, 4), dtype=np.uint8)

    def render_elem(
        elem: ET.Element,
        tf: Tuple[float, float, float, float, float, float],
        inherited_fill: Optional[str],
        inherited_opacity: float,
    ) -> None:
        tag = elem.tag.split("}")[-1]
        cur_tf = _compose_affine(tf, parse_transform(elem.attrib.get("transform")))
        fill = elem.attrib.get("fill", inherited_fill)
        op = inherited_opacity * float(elem.attrib.get("opacity", "1.0"))

        if tag == "rect":
            rgba = parse_hex_color(fill)
            if rgba is not None:
                rx = float(elem.attrib.get("x", "0"))
                ry = float(elem.attrib.get("y", "0"))
                rw = float(elem.attrib.get("width", "0"))
                rh = float(elem.attrib.get("height", "0"))
                if rw > 0 and rh > 0:
                    fill_op = float(elem.attrib.get("fill-opacity", "1.0")) * op
                    alpha_val = int(round(rgba[3] * fill_op))
                    if alpha_val > 0:
                        a, b, c, d_m, e, f = cur_tf
                        corners = np.array(
                            [[rx, ry], [rx + rw, ry], [rx + rw, ry + rh], [rx, ry + rh]],
                            dtype=np.float64,
                        )
                        tx = a * corners[:, 0] + c * corners[:, 1] + e
                        ty = b * corners[:, 0] + d_m * corners[:, 1] + f
                        pts_i = np.round(np.stack([tx, ty], axis=1) * 16.0).astype(np.int32)
                        mask = np.zeros((ch, cw), dtype=np.uint8)
                        cv2.fillPoly(mask, [pts_i], color=255, lineType=cv2.LINE_8, shift=4)
                        fg = mask > 0
                        if alpha_val >= 255:
                            canvas[fg, 0] = rgba[0]
                            canvas[fg, 1] = rgba[1]
                            canvas[fg, 2] = rgba[2]
                            canvas[fg, 3] = 255
                        else:
                            a_f = alpha_val / 255.0
                            for ch_i in range(3):
                                canvas[fg, ch_i] = np.clip(
                                    np.round(rgba[ch_i] * a_f + canvas[fg, ch_i] * (1.0 - a_f)), 0, 255
                                ).astype(np.uint8)
                            canvas[fg, 3] = np.clip(
                                np.round(alpha_val + canvas[fg, 3] * (1.0 - a_f)), 0, 255
                            ).astype(np.uint8)

        elif tag == "path":
            rgba = parse_hex_color(fill)
            if rgba is not None:
                fill_op = float(elem.attrib.get("fill-opacity", "1.0")) * op
                alpha_val = int(round(rgba[3] * fill_op))
                if alpha_val > 0:
                    d = elem.attrib.get("d", "")
                    polys = parse_svg_path_subpaths(d)
                    cv_polys = []
                    a, b, c, d_m, e, f = cur_tf
                    for poly in polys:
                        if len(poly) < 3:
                            continue
                        arr = np.asarray(poly, dtype=np.float64)
                        tx = a * arr[:, 0] + c * arr[:, 1] + e
                        ty = b * arr[:, 0] + d_m * arr[:, 1] + f
                        pts_i = np.round(np.stack([tx, ty], axis=1) * 16.0).astype(np.int32)
                        cv_polys.append(pts_i)
                    if cv_polys:
                        mask = np.zeros((ch, cw), dtype=np.uint8)
                        cv2.fillPoly(mask, cv_polys, color=255, lineType=cv2.LINE_8, shift=4)
                        fg = mask > 0
                        if alpha_val >= 255:
                            canvas[fg, 0] = rgba[0]
                            canvas[fg, 1] = rgba[1]
                            canvas[fg, 2] = rgba[2]
                            canvas[fg, 3] = 255
                        else:
                            a_f = alpha_val / 255.0
                            for ch_i in range(3):
                                canvas[fg, ch_i] = np.clip(
                                    np.round(rgba[ch_i] * a_f + canvas[fg, ch_i] * (1.0 - a_f)), 0, 255
                                ).astype(np.uint8)
                            canvas[fg, 3] = np.clip(
                                np.round(alpha_val + canvas[fg, 3] * (1.0 - a_f)), 0, 255
                            ).astype(np.uint8)

        for child in elem:
            render_elem(child, cur_tf, fill, op)

    render_elem(root, base_tf, None, 1.0)

    if ss > 1:
        return cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)
    return canvas
