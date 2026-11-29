from __future__ import annotations

import math
from typing import Tuple

import cv2
import numpy as np


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    """Format an (R, G, B) tuple as a lowercase hex string."""
    r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
    return f"#{max(0, min(255, r)):02x}{max(0, min(255, g)):02x}{max(0, min(255, b)):02x}"


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 or float32 sRGB array (..., 3) to float32 CIE L*a*b* (L in [0,100], a,b in [-128,127])."""
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.max(initial=0.0) > 1.0 or arr.dtype == np.uint8:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)

    # Inverse sRGB companding
    mask = arr > 0.04045
    linear = np.where(mask, np.power((arr + 0.055) / 1.055, 2.4), arr / 12.92)

    # sRGB to XYZ (D65)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = linear @ m.T
    # Normalize by D65 reference white
    xyz_ref = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    xyz_n = xyz / xyz_ref

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz_n > eps, np.cbrt(xyz_n), (kappa * xyz_n + 16.0) / 116.0)

    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* array (..., 3) back to uint8 sRGB."""
    arr = np.asarray(lab, dtype=np.float32)
    L, a, b = arr[..., 0], arr[..., 1], arr[..., 2]
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    xr = np.where(fx ** 3 > eps, fx ** 3, (116.0 * fx - 16.0) / kappa)
    yr = np.where(L > kappa * eps, ((L + 16.0) / 116.0) ** 3, L / kappa)
    zr = np.where(fz ** 3 > eps, fz ** 3, (116.0 * fz - 16.0) / kappa)

    xyz = np.stack([xr * 0.95047, yr * 1.00000, zr * 1.08883], axis=-1)
    m_inv = np.array(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        dtype=np.float32,
    )
    linear = np.clip(xyz @ m_inv.T, 0.0, 1.0)
    srgb = np.where(linear > 0.0031308, 1.055 * np.power(linear, 1.0 / 2.4) - 0.055, 12.92 * linear)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def rgb_to_hsv_array(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image (H, W, 3) or (N, 3) to float32 HSV (H in [0,360), S,V in [0,1])."""
    arr = np.asarray(rgb, dtype=np.uint8)
    orig_shape = arr.shape
    flat = arr.reshape(-1, 1, 3)
    hsv_cv = cv2.cvtColor(flat, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)
    hsv_cv[:, 0] *= 2.0  # OpenCV H is [0,179] -> [0,358]
    hsv_cv[:, 1] /= 255.0
    hsv_cv[:, 2] /= 255.0
    return hsv_cv.reshape(orig_shape)


def delta_e_cie76(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Fast Euclidean Delta E (CIE76) between broadcastable LAB arrays."""
    diff = np.asarray(lab1, dtype=np.float32) - np.asarray(lab2, dtype=np.float32)
    return np.sqrt(np.sum(diff * diff, axis=-1))


def delta_e_cie2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 perceptual color difference for broadcastable (..., 3) LAB arrays."""
    a1_arr = np.asarray(lab1, dtype=np.float64)
    a2_arr = np.asarray(lab2, dtype=np.float64)
    L1, a1, b1 = a1_arr[..., 0], a1_arr[..., 1], a1_arr[..., 2]
    L2, a2, b2 = a2_arr[..., 0], a2_arr[..., 1], a2_arr[..., 2]

    C1 = np.sqrt(a1 * a1 + b1 * b1)
    C2 = np.sqrt(a2 * a2 + b2 * b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    pow25_7 = 25.0 ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + pow25_7 + 1e-12)))

    a1_prime = (1.0 + G) * a1
    a2_prime = (1.0 + G) * a2
    C1_prime = np.sqrt(a1_prime * a1_prime + b1 * b1)
    C2_prime = np.sqrt(a2_prime * a2_prime + b2 * b2)

    h1_prime = np.degrees(np.arctan2(b1, a1_prime)) % 360.0
    h2_prime = np.degrees(np.arctan2(b2, a2_prime)) % 360.0

    dL_prime = L2 - L1
    dC_prime = C2_prime - C1_prime

    C_prod = C1_prime * C2_prime
    dh_raw = h2_prime - h1_prime
    dh_prime = np.where(
        C_prod == 0.0,
        0.0,
        np.where(
            np.abs(dh_raw) <= 180.0,
            dh_raw,
            np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0),
        ),
    )
    dH_prime = 2.0 * np.sqrt(np.maximum(C_prod, 0.0)) * np.sin(np.radians(dh_prime / 2.0))

    L_bar_prime = 0.5 * (L1 + L2)
    C_bar_prime = 0.5 * (C1_prime + C2_prime)

    h_sum = h1_prime + h2_prime
    h_bar_prime = np.where(
        C_prod == 0.0,
        h_sum,
        np.where(
            np.abs(h1_prime - h2_prime) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_prime - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_prime))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_prime + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_prime - 63.0))
    )

    d_theta = 30.0 * np.exp(-(((h_bar_prime - 275.0) / 25.0) ** 2))
    C_bar_prime7 = C_bar_prime ** 7
    R_C = 2.0 * np.sqrt(C_bar_prime7 / (C_bar_prime7 + pow25_7 + 1e-12))

    L_term = (L_bar_prime - 50.0) ** 2
    S_L = 1.0 + (0.015 * L_term) / np.sqrt(20.0 + L_term)
    S_C = 1.0 + 0.045 * C_bar_prime
    S_H = 1.0 + 0.015 * C_bar_prime * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    term_L = dL_prime / S_L
    term_C = dC_prime / S_C
    term_H = dH_prime / S_H

    de2 = term_L * term_L + term_C * term_C + term_H * term_H + R_T * term_C * term_H
    return np.sqrt(np.maximum(de2, 0.0)).astype(np.float32)


def pairwise_delta_e2000(labs: np.ndarray) -> np.ndarray:
    """Compute (K, K) symmetric CIEDE2000 distance matrix for K LAB colors."""
    k = labs.shape[0]
    if k == 0:
        return np.zeros((0, 0), dtype=np.float32)
    return delta_e_cie2000(labs[:, None, :], labs[None, :, :])


def unpremultiply_alpha_edges(
    rgba: np.ndarray,
    alpha_threshold: int = 16,
    solid_alpha: int = 240,
) -> Tuple[np.ndarray, np.ndarray]:
    """Recover clean foreground RGB on semi-transparent edge pixels using nearest opaque neighbors.

    Returns (clean_rgb_uint8, foreground_mask_bool).
    """
    h, w, c = rgba.shape
    if c < 4:
        return rgba[:, :, :3].copy(), np.ones((h, w), dtype=bool)

    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3]
    fg_mask = alpha >= alpha_threshold
    solid_mask = alpha >= solid_alpha
    semi_mask = fg_mask & (~solid_mask)

    if np.any(semi_mask) and np.any(solid_mask):
        # Propagate nearest solid opaque pixel RGB onto semi-transparent edge pixels
        # via distance transform indices so dark/white matting halos don't pollute color clustering.
        from scipy.ndimage import distance_transform_edt

        _, indices = distance_transform_edt(~solid_mask, return_distances=True, return_indices=True)
        nearest_y = indices[0]
        nearest_x = indices[1]
        # Only replace pixels within 3px of a solid interior pixel; isolated translucent shapes keep unpremultiplied RGB
        ys, xs = np.where(semi_mask)
        dy = nearest_y[ys, xs] - ys
        dx = nearest_x[ys, xs] - xs
        near_solid = (dy * dy + dx * dx) <= 9
        if np.any(near_solid):
            ny = nearest_y[ys[near_solid], xs[near_solid]]
            nx = nearest_x[ys[near_solid], xs[near_solid]]
            rgb[ys[near_solid], xs[near_solid]] = rgb[ny, nx]

    return rgb, fg_mask
