from __future__ import annotations

import numpy as np
import pytest

from vectome.adaptive_upscaler import AdaptiveUpscaler
from vectome.color_analyzer import ColorAnalyzer
from vectome.color_confidence import ColorConfidenceEngine
from vectome.color_utils import delta_e_cie2000, srgb_to_lab
from vectome.config import HARD_MAX_UPSCALE_FACTOR, PipelineConfig, TracingMode


def test_delta_e_cie2000_properties() -> None:
    red = srgb_to_lab(np.array([[[220, 40, 40]]], dtype=np.uint8))[0, 0]
    red_near = srgb_to_lab(np.array([[[222, 42, 42]]], dtype=np.uint8))[0, 0]
    blue = srgb_to_lab(np.array([[[30, 60, 220]]], dtype=np.uint8))[0, 0]

    assert float(delta_e_cie2000(red, red)) == pytest.approx(0.0, abs=1e-5)
    assert float(delta_e_cie2000(red, red_near)) < 2.0
    assert float(delta_e_cie2000(red, blue)) > 40.0


def test_upscaler_strict_8x_cap_and_no_repeated_exceeding() -> None:
    cfg = PipelineConfig(max_upscale_factor=16, max_working_pixels=100_000_000, max_memory_mb=2048)
    assert cfg.max_upscale_factor == HARD_MAX_UPSCALE_FACTOR

    upscaler = AdaptiveUpscaler(cfg)
    img = np.full((32, 32, 4), 255, dtype=np.uint8)

    # First upscale by 4x -> 128x128
    res1 = upscaler.upscale(img, scale_factor=4, orig_width=32, orig_height=32, already_scaled_by=1)
    assert res1.scale_factor == 4
    assert res1.upscaled_resolution == (128, 128)

    # Attempt another 4x on already 4x-upscaled image -> capped at 2x so cumulative is 8x!
    res2 = upscaler.upscale(
        res1.image_rgba, scale_factor=4, orig_width=32, orig_height=32, already_scaled_by=4
    )
    assert res2.scale_factor == 2
    assert res2.upscaled_resolution == (256, 256)

    # Attempt another 2x on 8x -> capped at 1x!
    res3 = upscaler.upscale(
        res2.image_rgba, scale_factor=2, orig_width=32, orig_height=32, already_scaled_by=8
    )
    assert res3.scale_factor == 1
    assert res3.upscaled_resolution == (256, 256)


def test_upscaler_memory_budget_graceful_fallback() -> None:
    # Tight pixel budget: 100x100 * 8x * 8x = 640,000 px > 200,000 px -> steps down to 4x (160,000 px)
    cfg = PipelineConfig(max_working_pixels=200_000, max_memory_mb=128)
    upscaler = AdaptiveUpscaler(cfg)
    img = np.full((100, 100, 4), 200, dtype=np.uint8)

    res = upscaler.upscale(img, scale_factor=8, orig_width=100, orig_height=100)
    assert res.scale_factor == 4
    assert res.memory_fallback_applied is True
    assert res.upscaled_resolution == (400, 400)


def test_color_confidence_preserves_small_intentional_detail() -> None:
    # Large blue square with a small 4x4 bright yellow intentional detail
    img = np.full((128, 128, 4), (30, 80, 190, 255), dtype=np.uint8)
    img[60:64, 60:64] = (250, 215, 20, 255)

    cfg = PipelineConfig.for_mode(TracingMode.CLEAN_FLAT)
    analyzer = ColorAnalyzer(cfg)
    engine = ColorConfidenceEngine(cfg)

    res, _, _, _ = analyzer.analyze(img)
    res = engine.evaluate(res)

    assert len(res.clusters) == 2
    small = [c for c in res.clusters if c.pixel_count < 30]
    assert len(small) == 1
    assert small[0].is_small_detail is True
    assert small[0].is_anti_aliased_candidate is False


def test_forced_upscale_rejects_above_8x() -> None:
    with pytest.raises(ValueError):
        PipelineConfig(forced_upscale_factor=12)


def test_neural_sr_optional_graceful_fallback() -> None:
    from vectome.config import UpscaleStrategy
    from vectome.neural_upscaler import NeuralUpscaler

    nu = NeuralUpscaler(model_name="nonexistent-model")
    nu._bin_path = None
    nu._models_dir = None
    assert nu.is_available() is False
    img = np.full((64, 64, 4), 180, dtype=np.uint8)
    assert nu.upscale_rgba(img, 2) is None

    # AdaptiveUpscaler with NEURAL_SR seamlessly falls back to classical interpolation if binary absent
    cfg = PipelineConfig(upscale_strategy=UpscaleStrategy.NEURAL_SR, enable_neural_sr=True)
    upscaler = AdaptiveUpscaler(cfg)
    upscaler.neural._bin_path = None
    upscaler.neural._models_dir = None
    res = upscaler.upscale(img, scale_factor=2, orig_width=64, orig_height=64)
    assert res.scale_factor == 2
    assert res.upscaled_resolution == (128, 128)
    assert res.method_used in ("lanczos", "edge_aware")


def test_resvg_rasterizer_and_linear_gradient_roundtrip() -> None:
    from vectome.gradient_fitter import SVGGradient
    from vectome.shape_reconstructor import ReconstructedShape, Segment, Subpath
    from vectome.svg_optimizer import SVGOptimizer
    from vectome.svg_rasterizer import count_svg_stats, rasterize_svg

    cfg = PipelineConfig(optimize_svg=False, include_debug_svg_metadata=False)
    grad = SVGGradient(
        grad_id="g_test",
        kind="linear",
        x1=0.0,
        y1=0.0,
        x2=64.0,
        y2=0.0,
        stops=[(0.0, "#102030"), (1.0, "#f0d060")],
    )
    segs = [
        Segment("L", (4.0, 4.0), (60.0, 4.0)),
        Segment("L", (60.0, 4.0), (60.0, 60.0)),
        Segment("L", (60.0, 60.0), (4.0, 60.0)),
        Segment("L", (4.0, 60.0), (4.0, 4.0)),
    ]
    shape = ReconstructedShape(
        cluster_id=1,
        hex_color="#807848",
        rgb=(128, 120, 72),
        subpaths=[Subpath(segments=segs, is_hole=False, area=56.0 * 56.0)],
        total_area=56.0 * 56.0,
        gradient=grad,
    )
    svg, path_cnt, cmd_cnt = SVGOptimizer(cfg).render([shape], 64, 64)
    assert "<linearGradient" in svg
    assert 'fill="url(#g_test)"' in svg
    p_cnt, c_cnt, _, col_cnt = count_svg_stats(svg)
    assert p_cnt == path_cnt == 1
    assert c_cnt == cmd_cnt >= 4
    assert col_cnt == 2

    rgba = rasterize_svg(svg, 64, 64, supersample=2)
    assert rgba.shape == (64, 64, 4)
    # Left interior pixel should be much darker than right interior pixel along x gradient
    assert int(rgba[32, 10, 0]) < int(rgba[32, 54, 0]) - 80
    # Transparent outside box
    assert int(rgba[0, 0, 3]) == 0


def test_gradient_fitter_unifies_smooth_linear_ramp() -> None:
    from vectome.color_segmenter import SegmentationResult
    from vectome.diagnostics import ColorClusterInfo, ConfidenceLevel
    from vectome.gradient_fitter import GradientFitter

    cfg = PipelineConfig(preserve_intentional_gradients=True)
    h, w = 80, 80
    # Synthesize smooth horizontal gold ramp inside center 48x48 square split across 4 label bands
    work = np.full((h, w, 4), 255, dtype=np.uint8)
    lbl = np.full((h, w), 0, dtype=np.int32)
    for x in range(16, 64):
        t = (x - 16) / 47.0
        r = int(round(120 + 120 * t))
        g = int(round(80 + 110 * t))
        b = int(round(20 + 50 * t))
        work[16:64, x, :3] = (r, g, b)
        band = min(4, 1 + int(t * 4))
        lbl[16:64, x] = band

    from vectome.color_utils import rgb_to_hex, srgb_to_lab

    clusters = []
    cluster_rgb = {}
    cluster_hex = {}
    for cid in range(5):
        m = lbl == cid
        avg = np.mean(work[m, :3], axis=0).astype(int)
        rgb = (int(avg[0]), int(avg[1]), int(avg[2]))
        lab = tuple(float(v) for v in srgb_to_lab(np.array([[rgb]], dtype=np.uint8))[0, 0])
        cluster_rgb[cid] = rgb
        cluster_hex[cid] = rgb_to_hex(rgb)
        clusters.append(
            ColorClusterInfo(
                cluster_id=cid,
                rgb=rgb,
                lab=lab,
                hsv=(0.0, 0.5, 0.5),
                hex_color=cluster_hex[cid],
                pixel_count=int(np.count_nonzero(m)),
                pixel_fraction=float(np.count_nonzero(m)) / (h * w),
                intra_delta_e_std=2.0,
                nearest_cluster_delta_e=10.0,
                edge_overlap_ratio=0.1,
                confidence_score=0.95,
                confidence_level=ConfidenceLevel.HIGH,
            )
        )

    seg = SegmentationResult(
        label_map=lbl,
        fg_mask=np.ones((h, w), dtype=bool),
        clusters=clusters,
        cluster_rgb=cluster_rgb,
        cluster_hex=cluster_hex,
        aa_pixels_reassigned=0,
        scale_factor=1,
    )
    analysis = ColorAnalyzer(cfg).analyze(work)[0]
    analysis.gradient_likelihood = 0.80
    new_seg, grad_map = GradientFitter(cfg).fit(seg, work, analysis)
    assert len(grad_map) == 1
    grad = next(iter(grad_map.values()))
    assert grad.kind == "linear"
    assert len(grad.stops) >= 2
    assert len(new_seg.clusters) == 2  # backdrop + unified gradient object
