from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np


@dataclass
class BenchmarkSample:
    name: str
    category: str
    image_rgba: np.ndarray
    expected_min_colors: int
    expected_max_colors: int
    description: str


def generate_evaluation_dataset() -> List[BenchmarkSample]:
    """Generate deterministic test artwork across all 8 required benchmark categories."""
    samples: List[BenchmarkSample] = []

    # 1. Flat illustrations (2-8 colors, clean edges, large regions)
    flat = np.full((256, 256, 4), (245, 248, 252, 255), dtype=np.uint8)
    cv2.rectangle(flat, (24, 30), (140, 220), (38, 92, 184, 255), -1)
    cv2.circle(flat, (176, 128), 64, (232, 86, 54, 255), -1)
    tri = np.array([[80, 180], [180, 180], [130, 70]], dtype=np.int32)
    cv2.fillPoly(flat, [tri], (244, 196, 48, 255))
    samples.append(
        BenchmarkSample(
            name="flat_geometric_illustration",
            category="1_flat_illustrations",
            image_rgba=flat,
            expected_min_colors=4,
            expected_max_colors=5,
            description="Crisp 4-color geometric flat illustration (256x256)",
        )
    )

    # 2. Icons (small dimensions, thin lines, sharp corners)
    icon = np.full((48, 48, 4), (255, 255, 255, 255), dtype=np.uint8)
    pts = np.array([[24, 6], [42, 18], [42, 42], [6, 42], [6, 18]], dtype=np.int32)
    cv2.polylines(icon, [pts], isClosed=True, color=(20, 24, 32, 255), thickness=2)
    cv2.rectangle(icon, (19, 26), (29, 42), (32, 120, 220, 255), -1)
    samples.append(
        BenchmarkSample(
            name="small_sharp_house_icon",
            category="2_icons",
            image_rgba=icon,
            expected_min_colors=3,
            expected_max_colors=4,
            description="48x48 icon with 2px outline and sharp corners",
        )
    )

    # 3. Logos (high precision, small details, distinct colors)
    logo = np.full((180, 180, 4), (255, 255, 255, 255), dtype=np.uint8)
    cv2.circle(logo, (90, 90), 68, (18, 45, 98, 255), -1)
    cv2.circle(logo, (90, 90), 42, (255, 255, 255, 255), -1)  # Donut cutout
    cv2.circle(logo, (90, 90), 22, (220, 48, 48, 255), -1)
    cv2.circle(logo, (132, 48), 5, (250, 204, 21, 255), -1)  # Small intentional accent dot
    samples.append(
        BenchmarkSample(
            name="precision_emblem_logo",
            category="3_logos",
            image_rgba=logo,
            expected_min_colors=4,
            expected_max_colors=5,
            description="Logo with donut hole and small 5px yellow accent detail",
        )
    )

    # 4. Anti-aliased illustrations (rendered 4x supersampled then downsampled with INTER_AREA)
    hi_aa = np.full((720, 720, 4), (250, 250, 246, 255), dtype=np.uint8)
    cv2.circle(hi_aa, (260, 360), 170, (24, 144, 130, 255), -1)
    cv2.ellipse(hi_aa, (470, 360), (150, 110), 20, 0, 360, (235, 112, 52, 255), -1)
    aa_img = cv2.resize(hi_aa, (180, 180), interpolation=cv2.INTER_AREA)
    samples.append(
        BenchmarkSample(
            name="antialiased_overlapping_shapes",
            category="4_anti_aliased",
            image_rgba=aa_img,
            expected_min_colors=3,
            expected_max_colors=5,
            description="Supersampled anti-aliased illustration with intermediate edge blends",
        )
    )

    # 5. Low-resolution artwork (small original dimensions, ambiguous contours)
    hi_low = np.full((320, 320, 4), (240, 240, 240, 255), dtype=np.uint8)
    cv2.circle(hi_low, (160, 160), 110, (55, 70, 185, 255), -1)
    cv2.circle(hi_low, (125, 135), 18, (255, 255, 255, 255), -1)
    cv2.circle(hi_low, (195, 135), 18, (255, 255, 255, 255), -1)
    cv2.ellipse(hi_low, (160, 190), (45, 22), 0, 0, 180, (240, 80, 80, 255), 14)
    low_res = cv2.resize(hi_low, (40, 40), interpolation=cv2.INTER_AREA)
    samples.append(
        BenchmarkSample(
            name="low_res_character_40px",
            category="5_low_resolution",
            image_rgba=low_res,
            expected_min_colors=3,
            expected_max_colors=6,
            description="40x40 low-resolution smiley with soft edges and small eyes",
        )
    )

    # 6. Complex color artwork (multiple subtle colors + small regions)
    cplx = np.full((200, 200, 4), (235, 238, 242, 255), dtype=np.uint8)
    palette = [
        (46, 98, 160, 255),
        (58, 118, 182, 255),   # Subtle blue shift
        (76, 140, 198, 255),   # Another subtle blue shift
        (182, 74, 92, 255),
        (206, 92, 108, 255),   # Subtle rose shift
    ]
    for idx, col in enumerate(palette):
        x0 = 16 + idx * 34
        cv2.rectangle(cplx, (x0, 35), (x0 + 30, 155), col, -1)
    cv2.circle(cplx, (100, 175), 7, (30, 170, 95, 255), -1)
    samples.append(
        BenchmarkSample(
            name="subtle_color_bands_and_detail",
            category="6_complex_colors",
            image_rgba=cplx,
            expected_min_colors=6,
            expected_max_colors=8,
            description="Subtle blues and pinks plus a small green accent circle",
        )
    )

    # 7. Transparent PNG (transparent background, semi-transparent edges)
    hi_tr = np.zeros((512, 512, 4), dtype=np.uint8)
    star = np.array(
        [[256, 40], [312, 178], [462, 190], [346, 286], [384, 434], [256, 354], [128, 434], [166, 286], [50, 190], [200, 178]],
        dtype=np.int32,
    )
    cv2.fillPoly(hi_tr, [star], (245, 165, 24, 255))
    cv2.circle(hi_tr, (256, 256), 56, (255, 255, 255, 255), -1)
    trans_png = cv2.resize(hi_tr, (128, 128), interpolation=cv2.INTER_AREA)
    samples.append(
        BenchmarkSample(
            name="transparent_star_badge",
            category="7_transparent_png",
            image_rgba=trans_png,
            expected_min_colors=2,
            expected_max_colors=3,
            description="128x128 transparent PNG star with anti-aliased alpha edge",
        )
    )

    # 8. Difficult edges (thin curves, small circles, text-like shapes)
    hi_diff = np.full((600, 600, 4), (255, 255, 255, 255), dtype=np.uint8)
    # Thin curved S-wave
    t = np.linspace(0.0, 2.0 * np.pi, 120)
    xs = (100 + t * 65).astype(np.int32)
    ys = (300 + 130 * np.sin(t)).astype(np.int32)
    wave_pts = np.stack([xs, ys], axis=1).reshape(-1, 1, 2)
    cv2.polylines(hi_diff, [wave_pts], False, (25, 25, 30, 255), thickness=10)
    # Small circles and text-like "A"
    for cx in (140, 240, 340, 440):
        cv2.circle(hi_diff, (cx, 110), 18, (205, 45, 65, 255), -1)
    cv2.putText(hi_diff, "VT1", (170, 510), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (30, 95, 170, 255), 14, cv2.LINE_AA)
    diff_img = cv2.resize(hi_diff, (150, 150), interpolation=cv2.INTER_AREA)
    samples.append(
        BenchmarkSample(
            name="thin_wave_dots_and_text",
            category="8_difficult_edges",
            image_rgba=diff_img,
            expected_min_colors=3,
            expected_max_colors=6,
            description="Thin sine wave, small circles, and anti-aliased text-like glyphs",
        )
    )

    return samples
