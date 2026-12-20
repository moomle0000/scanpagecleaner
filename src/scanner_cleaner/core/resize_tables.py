"""Host-side OpenCV resize tap tables, reproduced exactly for the CUDA kernels.

Mirrors ``computeResizeAreaTab`` (INTER_AREA decimation) and the 8-bit
fixed-point INTER_LINEAR coefficient setup from OpenCV 5.x ``resize.cpp``.
Tables depend only on sizes, so they are cached across pages.
"""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np

AREA_TAP_EPSILON = 1e-3  # OpenCV ignores partial source cells smaller than this.
LINEAR_COEF_SCALE = 2048  # INTER_RESIZE_COEF_SCALE (11 fractional bits).


@lru_cache(maxsize=64)
def area_taps(source_size: int, target_size: int, inv_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return CSR (starts, source indices, float32 weights) for one INTER_AREA axis."""
    scale = 1.0 / inv_scale
    starts, indices, weights = [0], [], []
    for target in range(target_size):
        fsx1 = target * scale
        fsx2 = fsx1 + scale
        cell = min(scale, source_size - fsx1)
        sx1, sx2 = math.ceil(fsx1), math.floor(fsx2)
        sx2 = min(sx2, source_size - 1)
        sx1 = min(sx1, sx2)
        if sx1 - fsx1 > AREA_TAP_EPSILON:
            indices.append(sx1 - 1)
            weights.append((sx1 - fsx1) / cell)
        for sx in range(sx1, sx2):
            indices.append(sx)
            weights.append(1.0 / cell)
        if fsx2 - sx2 > AREA_TAP_EPSILON:
            indices.append(sx2)
            weights.append(min(fsx2 - sx2, 1.0, cell) / cell)
        starts.append(len(indices))
    return (np.asarray(starts, np.int32), np.asarray(indices, np.int32),
            np.asarray(weights, np.float64).astype(np.float32))


@lru_cache(maxsize=64)
def linear_taps(source_size: int, target_size: int, clamp: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (offsets, weight0, weight1) for one 8-bit INTER_LINEAR axis.

    OpenCV clamps the horizontal axis to edge samples (``clamp=True``) but only
    clamps the vertical row indices, keeping the unclamped fractional weight.
    """
    scale = 1.0 / (target_size / source_size)
    offsets = np.empty(target_size, np.int32)
    weight0 = np.empty(target_size, np.int32)
    weight1 = np.empty(target_size, np.int32)
    one = np.float32(1.0)
    for target in range(target_size):
        fraction = np.float32((target + 0.5) * scale - 0.5)
        offset = math.floor(fraction)
        fraction = np.float32(fraction - np.float32(offset))
        if clamp and offset < 0:
            fraction, offset = np.float32(0.0), 0
        if clamp and offset >= source_size - 1:
            fraction, offset = np.float32(0.0), source_size - 1
        offsets[target] = offset
        weight0[target] = int(np.rint(np.float32(one - fraction) * np.float32(LINEAR_COEF_SCALE)))
        weight1[target] = int(np.rint(fraction * np.float32(LINEAR_COEF_SCALE)))
    return offsets, weight0, weight1
