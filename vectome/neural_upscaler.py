from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


_REPO_MODELS_ROOT = Path(__file__).resolve().parent.parent / "models" / "realesrgan"


class NeuralUpscaler:
    """Optional Real-ESRGAN (https://github.com/xinntao/Real-ESRGAN) super-resolution wrapper.

    Designed for optional edge-sharpening & JPEG-ringing removal on illustrations, icons,
    and cartoon artwork. Falls back cleanly to None when binary/weights are unavailable so
    deterministic classical interpolation remains zero-dependency.
    """

    def __init__(self, model_name: str = "realesr-animevideov3", timeout_sec: float = 120.0) -> None:
        self.model_name = model_name
        self.timeout_sec = timeout_sec
        self._bin_path, self._models_dir = self._discover_runtime()

    @staticmethod
    def _discover_runtime() -> tuple[Optional[Path], Optional[Path]]:
        """Locate optional realesrgan-ncnn-vulkan executable and weights directory."""
        candidates = [
            _REPO_MODELS_ROOT / "realesrgan-ncnn-vulkan",
            Path.home() / ".cache" / "vectome" / "realesrgan" / "realesrgan-ncnn-vulkan",
        ]
        which_bin = shutil.which("realesrgan-ncnn-vulkan")
        if which_bin:
            candidates.append(Path(which_bin))

        for bin_path in candidates:
            if bin_path.is_file() and os.access(str(bin_path), os.X_OK):
                for m_dir in (
                    bin_path.parent / "models",
                    _REPO_MODELS_ROOT / "models",
                    Path.home() / ".cache" / "vectome" / "realesrgan" / "models",
                ):
                    if m_dir.is_dir() and any(m_dir.glob("*.param")):
                        return bin_path, m_dir
        return None, None

    def is_available(self) -> bool:
        """Return True iff an executable Real-ESRGAN runtime and model files exist locally."""
        if self._bin_path is None or self._models_dir is None:
            return False
        if not self._bin_path.is_file() or not self._models_dir.is_dir():
            return False
        # Verify requested model exists (or fall back to realesrgan-x4plus-anime / realesr-animevideov3)
        return self._resolve_model_for_scale(2) is not None

    def _resolve_model_for_scale(self, scale: int) -> Optional[tuple[str, int]]:
        """Pick valid Real-ESRGAN model name and native model scale (2, 3, or 4)."""
        assert self._models_dir is not None
        preferred = self.model_name
        # Compact anime/illustration video v3 model has native x2, x3, x4 heads
        if "animevideov3" in preferred and (self._models_dir / f"{preferred}-x4.param").is_file():
            native_s = scale if scale in (2, 3, 4) else 4
            if (self._models_dir / f"{preferred}-x{native_s}.param").is_file():
                return preferred, native_s
        if (self._models_dir / f"{preferred}.param").is_file():
            return preferred, 4
        for fallback_name in ("realesr-animevideov3", "realesrgan-x4plus-anime", "realesrgan-x4plus"):
            if "animevideov3" in fallback_name:
                native_s = scale if scale in (2, 3, 4) else 4
                if (self._models_dir / f"{fallback_name}-x{native_s}.param").is_file():
                    return fallback_name, native_s
            elif (self._models_dir / f"{fallback_name}.param").is_file():
                return fallback_name, 4
        return None

    def upscale_rgba(
        self,
        rgba: np.ndarray,
        scale_factor: int,
    ) -> Optional[tuple[np.ndarray, str]]:
        """Run deterministic Real-ESRGAN upscaling on RGBA/RGB image.

        Strictly capped at scale_factor <= 8 (respecting caller's already-enforced limit).
        Returns (upscaled_rgba, method_label) or None if unavailable / failed.
        """
        if not self.is_available() or scale_factor <= 1 or scale_factor > 8:
            return None

        h, w = rgba.shape[:2]
        if h < 16 or w < 16:
            return None

        resolved = self._resolve_model_for_scale(scale_factor)
        if resolved is None or self._bin_path is None or self._models_dir is None:
            return None
        model_id, native_scale = resolved

        rgb = rgba[:, :, :3]
        target_w = w * scale_factor
        target_h = h * scale_factor

        try:
            with tempfile.TemporaryDirectory() as td:
                in_path = os.path.join(td, "src.png")
                out_path = os.path.join(td, "sr.png")
                if not cv2.imwrite(in_path, rgb[:, :, ::-1]):
                    return None

                cmd = [
                    str(self._bin_path),
                    "-m",
                    str(self._models_dir),
                    "-i",
                    in_path,
                    "-o",
                    out_path,
                    "-n",
                    model_id,
                    "-s",
                    str(native_scale),
                    "-f",
                    "png",
                ]
                proc = subprocess.run(
                    cmd,
                    check=False,
                    capture_output=True,
                    timeout=self.timeout_sec,
                )
                if proc.returncode != 0 or not os.path.isfile(out_path):
                    return None
                sr_bgr = cv2.imread(out_path, cv2.IMREAD_COLOR)
                if sr_bgr is None:
                    return None
                sr_rgb = sr_bgr[:, :, ::-1]
        except Exception:
            return None

        # Match exact requested target size cleanly if native_scale != scale_factor (e.g. 6x, 8x, or 2x from 4x)
        if sr_rgb.shape[0] != target_h or sr_rgb.shape[1] != target_w:
            interp = cv2.INTER_AREA if (sr_rgb.shape[0] > target_h) else cv2.INTER_CUBIC
            sr_rgb = cv2.resize(sr_rgb, (target_w, target_h), interpolation=interp)

        if rgba.shape[2] == 4:
            alpha = rgba[:, :, 3]
            up_alpha = cv2.resize(alpha, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
            up_alpha = np.clip(up_alpha, 0, 255).astype(np.uint8)
            out_rgba = np.dstack([sr_rgb, up_alpha])
        else:
            out_rgba = sr_rgb

        return out_rgba, f"real_esrgan:{model_id}"
