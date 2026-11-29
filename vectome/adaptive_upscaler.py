from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

from .config import ALLOWED_UPSCALE_FACTORS, HARD_MAX_UPSCALE_FACTOR, PipelineConfig, UpscaleStrategy
from .neural_upscaler import NeuralUpscaler


@dataclass
class UpscaleResult:
    """Result of deterministic adaptive upscaling."""

    image_rgba: np.ndarray
    scale_factor: int
    method_used: str
    original_resolution: Tuple[int, int]  # (width, height)
    upscaled_resolution: Tuple[int, int]  # (width, height)
    memory_fallback_applied: bool = False
    tiled: bool = False


class AdaptiveUpscaler:
    """Deterministic, resource-aware upscaler strictly bounded to 8x original dimensions."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.neural = NeuralUpscaler(model_name=config.neural_sr_model)

    def compute_safe_scale(
        self,
        orig_width: int,
        orig_height: int,
        requested_scale: int,
        already_scaled_by: int = 1,
    ) -> Tuple[int, bool]:
        """Enforce allowed factors and the strict 8x cap relative to original dimensions + memory budget."""
        if already_scaled_by < 1:
            already_scaled_by = 1

        max_allowed_total = min(self.config.max_upscale_factor, HARD_MAX_UPSCALE_FACTOR)
        if already_scaled_by >= max_allowed_total:
            return 1, False

        # Never allow cumulative scale to exceed 8x original dimensions
        max_additional = max_allowed_total // already_scaled_by
        target = min(requested_scale, max_additional)

        # Snap down to nearest allowed factor
        candidates = [f for f in ALLOWED_UPSCALE_FACTORS if f <= target]
        scale = candidates[-1] if candidates else 1

        # Check memory / pixel budget (working buffers ~ 20 bytes/pixel across LAB, gradients, labels)
        memory_fallback = False
        bytes_per_px = 24
        max_bytes = self.config.max_memory_mb * 1024 * 1024

        while scale > 1:
            working_px = (orig_width * already_scaled_by * scale) * (orig_height * already_scaled_by * scale)
            if working_px <= self.config.max_working_pixels and (working_px * bytes_per_px) <= max_bytes:
                break
            smaller = [f for f in ALLOWED_UPSCALE_FACTORS if f < scale]
            scale = smaller[-1] if smaller else 1
            memory_fallback = True

        return scale, memory_fallback

    def upscale(
        self,
        image_rgba: np.ndarray,
        scale_factor: int,
        orig_width: int,
        orig_height: int,
        compression_noise_score: float = 0.0,
        aa_pixel_fraction: float = 0.1,
        already_scaled_by: int = 1,
    ) -> UpscaleResult:
        """Upscale image deterministically without inventing colors or exceeding 8x original resolution."""
        h, w = image_rgba.shape[:2]
        safe_scale, mem_fallback = self.compute_safe_scale(
            orig_width=orig_width,
            orig_height=orig_height,
            requested_scale=scale_factor,
            already_scaled_by=already_scaled_by,
        )

        if safe_scale <= 1:
            return UpscaleResult(
                image_rgba=image_rgba.copy(),
                scale_factor=1,
                method_used="none",
                original_resolution=(orig_width, orig_height),
                upscaled_resolution=(w, h),
                memory_fallback_applied=mem_fallback,
                tiled=False,
            )

        target_w = w * safe_scale
        target_h = h * safe_scale
        strategy = self.config.upscale_strategy
        is_crisp_tiny_pixel = aa_pixel_fraction < 0.02 and compression_noise_score < 0.08 and min(w, h) <= 96

        if strategy == UpscaleStrategy.AUTO:
            # Crisp un-anti-aliased icons/pixel art: nearest preserves exact boundaries with zero blur
            if is_crisp_tiny_pixel:
                strategy = UpscaleStrategy.NEAREST
            elif self.config.enable_neural_sr and self.neural.is_available() and min(w, h) >= 48:
                strategy = UpscaleStrategy.NEURAL_SR
            elif compression_noise_score > 0.25:
                strategy = UpscaleStrategy.EDGE_AWARE
            elif min(w, h) <= 48 and safe_scale >= 4:
                strategy = UpscaleStrategy.EDGE_AWARE
            else:
                strategy = UpscaleStrategy.LANCZOS

        # Optional Real-ESRGAN neural SR (with seamless classical fallback if unavailable/unsuited)
        if strategy == UpscaleStrategy.NEURAL_SR:
            sr_res = self.neural.upscale_rgba(image_rgba, safe_scale)
            if sr_res is not None:
                out_rgba, method_label = sr_res
                return UpscaleResult(
                    image_rgba=out_rgba,
                    scale_factor=safe_scale,
                    method_used=method_label,
                    original_resolution=(orig_width, orig_height),
                    upscaled_resolution=(target_w, target_h),
                    memory_fallback_applied=mem_fallback,
                    tiled=False,
                )
            strategy = UpscaleStrategy.EDGE_AWARE if compression_noise_score > 0.20 else UpscaleStrategy.LANCZOS

        working_px = target_w * target_h
        use_tiling = working_px > self.config.tile_threshold_pixels

        if use_tiling:
            out_rgba = self._upscale_tiled(image_rgba, safe_scale, strategy)
        else:
            out_rgba = self._upscale_patch(image_rgba, safe_scale, strategy)

        return UpscaleResult(
            image_rgba=out_rgba,
            scale_factor=safe_scale,
            method_used=strategy.value,
            original_resolution=(orig_width, orig_height),
            upscaled_resolution=(target_w, target_h),
            memory_fallback_applied=mem_fallback,
            tiled=use_tiling,
        )

    def _upscale_patch(self, rgba: np.ndarray, scale: int, strategy: UpscaleStrategy) -> np.ndarray:
        h, w, c = rgba.shape
        target_size = (w * scale, h * scale)
        rgb = rgba[:, :, :3]

        if strategy == UpscaleStrategy.NEAREST:
            up_rgb = cv2.resize(rgb, target_size, interpolation=cv2.INTER_NEAREST)
        elif strategy == UpscaleStrategy.BICUBIC:
            up_rgb = cv2.resize(rgb, target_size, interpolation=cv2.INTER_CUBIC)
            up_rgb = self._clamp_overshoot(rgb, up_rgb, scale)
        elif strategy == UpscaleStrategy.LANCZOS:
            up_rgb = cv2.resize(rgb, target_size, interpolation=cv2.INTER_LANCZOS4)
            up_rgb = self._clamp_overshoot(rgb, up_rgb, scale)
        else:
            # EDGE_AWARE: mild edge-preserving bilateral filter on source before cubic/lanczos +
            # local min/max clamping + gentle contour tightening (no color hallucination)
            smooth_src = cv2.bilateralFilter(rgb, d=5, sigmaColor=18, sigmaSpace=2.0)
            # Blend 70% smoothed + 30% original to preserve crisp 1px details while taming ringing
            pre_rgb = cv2.addWeighted(smooth_src, 0.65, rgb, 0.35, 0.0)
            up_rgb = cv2.resize(pre_rgb, target_size, interpolation=cv2.INTER_LANCZOS4)
            up_rgb = self._clamp_overshoot(rgb, up_rgb, scale)

        if c == 4:
            alpha = rgba[:, :, 3]
            interp_a = cv2.INTER_NEAREST if strategy == UpscaleStrategy.NEAREST else cv2.INTER_CUBIC
            up_alpha = cv2.resize(alpha, target_size, interpolation=interp_a)
            if strategy != UpscaleStrategy.NEAREST:
                up_alpha = self._clamp_overshoot_gray(alpha, up_alpha, scale)
            return np.dstack([up_rgb, up_alpha])
        return up_rgb

    def _upscale_tiled(self, rgba: np.ndarray, scale: int, strategy: UpscaleStrategy, tile_src: int = 512) -> np.ndarray:
        """Tile-based deterministic upscaling with 16px overlap to prevent memory spikes and tile seams."""
        h, w, c = rgba.shape
        out = np.empty((h * scale, w * scale, c), dtype=np.uint8)
        pad = 16

        for y0 in range(0, h, tile_src):
            y1 = min(h, y0 + tile_src)
            py0 = max(0, y0 - pad)
            py1 = min(h, y1 + pad)
            for x0 in range(0, w, tile_src):
                x1 = min(w, x0 + tile_src)
                px0 = max(0, x0 - pad)
                px1 = min(w, x1 + pad)

                patch = rgba[py0:py1, px0:px1]
                up_patch = self._upscale_patch(patch, scale, strategy)

                cy0 = (y0 - py0) * scale
                cy1 = (y1 - py0) * scale
                cx0 = (x0 - px0) * scale
                cx1 = (x1 - px0) * scale
                out[y0 * scale : y1 * scale, x0 * scale : x1 * scale] = up_patch[cy0:cy1, cx0:cx1]

        return out

    @staticmethod
    def _clamp_overshoot(src_rgb: np.ndarray, up_rgb: np.ndarray, scale: int) -> np.ndarray:
        """Clamp Lanczos/Bicubic ringing to local 3x3 source min/max so no fake colors are hallucinated."""
        kernel = np.ones((3, 3), dtype=np.uint8)
        local_min = cv2.erode(src_rgb, kernel, borderType=cv2.BORDER_REPLICATE)
        local_max = cv2.dilate(src_rgb, kernel, borderType=cv2.BORDER_REPLICATE)
        up_min = cv2.resize(local_min, (up_rgb.shape[1], up_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        up_max = cv2.resize(local_max, (up_rgb.shape[1], up_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        return np.clip(up_rgb, up_min, up_max).astype(np.uint8)

    @staticmethod
    def _clamp_overshoot_gray(src_g: np.ndarray, up_g: np.ndarray, scale: int) -> np.ndarray:
        kernel = np.ones((3, 3), dtype=np.uint8)
        local_min = cv2.erode(src_g, kernel, borderType=cv2.BORDER_REPLICATE)
        local_max = cv2.dilate(src_g, kernel, borderType=cv2.BORDER_REPLICATE)
        up_min = cv2.resize(local_min, (up_g.shape[1], up_g.shape[0]), interpolation=cv2.INTER_NEAREST)
        up_max = cv2.resize(local_max, (up_g.shape[1], up_g.shape[0]), interpolation=cv2.INTER_NEAREST)
        return np.clip(up_g, up_min, up_max).astype(np.uint8)
