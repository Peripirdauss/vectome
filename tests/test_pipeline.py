from __future__ import annotations

import io
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

from evaluation.dataset_generator import generate_evaluation_dataset
from vectome import (
    PipelineConfig,
    TracingMode,
    VTracerPipeline,
    convert_image_to_svg_py,
    convert_pixels_to_svg,
    convert_raw_image_to_svg,
    trace_image,
)


def test_crisp_flat_artwork_does_not_upscale_unnecessarily() -> None:
    # Large crisp 256x256 3-color flat illustration -> should run at 1x standard
    img = np.full((256, 256, 4), (245, 245, 245, 255), dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (120, 220), (20, 90, 200, 255), -1)
    cv2.circle(img, (180, 130), 50, (220, 60, 40, 255), -1)

    res = trace_image(img, mode=TracingMode.CLEAN_FLAT)
    assert res.diagnostics.selected_upscale_factor == 1
    assert res.diagnostics.generated_paths <= 6
    assert res.diagnostics.validation is not None
    assert res.diagnostics.validation.ssim > 0.92
    assert res.diagnostics.validation.mean_delta_e < 3.0


def test_low_resolution_icon_triggers_adaptive_upscale_capped_at_8x() -> None:
    # Tiny 32x32 icon with thin 1px diagonal & small detail
    img = np.full((32, 32, 4), (255, 255, 255, 255), dtype=np.uint8)
    cv2.line(img, (4, 28), (28, 4), (15, 25, 40, 255), 1, cv2.LINE_AA)
    cv2.circle(img, (9, 9), 3, (230, 50, 50, 255), -1, cv2.LINE_AA)

    res = trace_image(img, mode=TracingMode.PRECISION)
    assert 2 <= res.diagnostics.selected_upscale_factor <= 8
    assert res.diagnostics.original_resolution == (32, 32)
    root = ET.fromstring(res.svg)
    assert root.attrib["viewBox"] == "0 0 32 32"
    assert res.diagnostics.validation is not None
    assert res.diagnostics.validation.ssim > 0.80


def test_anti_aliased_edges_reduce_spurious_halo_paths_vs_v1() -> None:
    # Anti-aliased circle on white background
    hi = np.full((400, 400, 4), (255, 255, 255, 255), dtype=np.uint8)
    cv2.circle(hi, (200, 200), 120, (20, 110, 210, 255), -1)
    aa_circle = cv2.resize(hi, (100, 100), interpolation=cv2.INTER_AREA)

    v1_res = trace_image(aa_circle, mode=TracingMode.V1_LEGACY)
    enh_res = trace_image(aa_circle, mode=TracingMode.CLEAN_FLAT)

    # Enhanced pipeline should produce clean 2-color output without dozens of AA halo strips
    assert enh_res.diagnostics.detected_colors <= 3
    assert enh_res.diagnostics.generated_paths <= 3
    assert enh_res.diagnostics.generated_paths <= v1_res.diagnostics.generated_paths
    assert enh_res.diagnostics.validation is not None
    assert enh_res.diagnostics.validation.ssim >= 0.90


def test_transparent_png_preserves_alpha_and_viewbox() -> None:
    img = np.zeros((128, 128, 4), dtype=np.uint8)
    cv2.circle(img, (64, 64), 40, (240, 90, 30, 255), -1, cv2.LINE_AA)

    res = trace_image(img, mode=TracingMode.CLEAN_FLAT)
    root = ET.fromstring(res.svg)
    assert root.attrib["width"] == "128"
    assert root.attrib["height"] == "128"
    assert root.attrib["preserveAspectRatio"] == "xMidYMid meet"
    assert res.diagnostics.validation is not None
    assert res.diagnostics.validation.alpha_iou > 0.92


def test_determinism_across_repeated_runs() -> None:
    img = np.full((96, 96, 4), (250, 248, 240, 255), dtype=np.uint8)
    cv2.circle(img, (48, 48), 28, (30, 120, 200, 255), -1, cv2.LINE_AA)
    cv2.rectangle(img, (12, 12), (32, 32), (220, 60, 40, 255), -1)

    r1 = trace_image(img, mode=TracingMode.PRECISION)
    r2 = trace_image(img, mode=TracingMode.PRECISION)
    assert r1.svg == r2.svg
    assert r1.diagnostics.selected_upscale_factor == r2.diagnostics.selected_upscale_factor


def test_all_four_quality_modes_and_v1_compat_apis(tmp_path) -> None:
    img = np.full((120, 120, 4), (255, 255, 255, 255), dtype=np.uint8)
    cv2.circle(img, (60, 60), 36, (40, 130, 180, 255), -1)

    # All 4 quality modes produce valid SVG
    for mode in (TracingMode.CLEAN_FLAT, TracingMode.PRECISION, TracingMode.MINIMAL, TracingMode.COLOR_FIDELITY):
        res = trace_image(img, mode=mode)
        ET.fromstring(res.svg)
        assert res.diagnostics.generated_paths >= 1

    # Minimal should have <= commands compared to Precision
    p_prec = trace_image(img, mode=TracingMode.PRECISION).diagnostics.total_svg_commands
    p_min = trace_image(img, mode=TracingMode.MINIMAL).diagnostics.total_svg_commands
    assert p_min <= p_prec

    # V1 compat APIs: file-to-file, raw bytes, raw RGBA pixels
    in_png = tmp_path / "in.png"
    out_svg = tmp_path / "out.svg"
    Image.fromarray(img).save(in_png)

    svg_file = convert_image_to_svg_py(str(in_png), str(out_svg))
    assert out_svg.exists()
    ET.fromstring(svg_file)

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    svg_raw = convert_raw_image_to_svg(buf.getvalue())
    ET.fromstring(svg_raw)

    svg_px = convert_pixels_to_svg(img.reshape(-1, 4), size=(120, 120))
    ET.fromstring(svg_px)


def test_evaluation_dataset_all_8_categories_pass_validation() -> None:
    dataset = generate_evaluation_dataset()
    assert len(dataset) == 8
    cfg = PipelineConfig.for_mode(TracingMode.CLEAN_FLAT)
    pipe = VTracerPipeline(cfg)

    for sample in dataset:
        res = pipe.trace(sample.image_rgba)
        assert res.diagnostics.selected_upscale_factor <= 8
        assert res.diagnostics.validation is not None
        v = res.diagnostics.validation
        assert v.path_count >= 1, f"{sample.name} produced empty paths"
        assert v.ssim >= 0.78, f"{sample.name} low SSIM: {v.ssim}"
        assert v.mean_delta_e <= 12.0, f"{sample.name} high Delta E: {v.mean_delta_e}"
        ET.fromstring(res.svg)
