"""Backend-neutral image primitives: NumPy arrays use OpenCV, CuPy arrays use CUDA.

Stages call these helpers so the same cleanup logic runs on a CPU page or a
GPU-resident page. The CUDA versions are bit-identical to the OpenCV ones.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from . import cuda_ops


def xp(image: Any) -> Any:
    """Return the array module (numpy or cupy) that owns ``image``."""
    return cuda_ops.cp if cuda_ops.is_device_array(image) else np


def to_host(value: Any) -> Any:
    """Return ``value`` as a NumPy array (or Python scalar), copying from the GPU if needed."""
    return cuda_ops.cp.asnumpy(value) if cuda_ops.is_device_array(value) else value


def like(reference: Any, host_array: np.ndarray) -> Any:
    """Move a small host array to the same device as ``reference``."""
    return cuda_ops.cp.asarray(host_array) if cuda_ops.is_device_array(reference) else host_array


def connected_components(mask: Any) -> tuple[int, Any, np.ndarray]:
    """8-connected components: (count, labels on the mask's device, host stats incl. background)."""
    if cuda_ops.is_device_array(mask):
        return cuda_ops.connected_components(mask)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return count, labels, stats


def lookup(labels: Any, table: np.ndarray) -> Any:
    """Map each label through a per-label host table, on the labels' device."""
    return like(labels, table)[labels]


def dilate(mask: Any, footprint: np.ndarray) -> Any:
    """Dilate a uint8 mask with ``footprint`` (OpenCV default border)."""
    if cuda_ops.is_device_array(mask):
        return cuda_ops.dilate(mask, footprint)
    return cv2.dilate(mask, footprint)


def resize_area(image: Any, size: tuple[int, int] | None = None,
                fx: float | None = None, fy: float | None = None) -> Any:
    """cv2.resize(..., INTER_AREA) for downscaling, by target ``size`` or by factors."""
    if not cuda_ops.is_device_array(image):
        return cv2.resize(image, size, fx=fx or 0, fy=fy or 0, interpolation=cv2.INTER_AREA)
    height, width = image.shape
    if size is None:
        # OpenCV rounds half to even (cvRound) and keeps the given factors as scales.
        size = (int(round(width * fx)), int(round(height * fy)))
        inv_scale = (fx, fy)
    else:
        inv_scale = (size[0] / width, size[1] / height)
    return cuda_ops.resize_area(image, size, inv_scale)


def resize_linear(image: Any, size: tuple[int, int]) -> Any:
    """cv2.resize(..., INTER_LINEAR) to ``size`` = (width, height)."""
    if cuda_ops.is_device_array(image):
        return cuda_ops.resize_linear(image, size)
    return cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)


def rotate_cubic(image: Any, matrix: np.ndarray, border: int) -> Any:
    """cv2.warpAffine(INTER_CUBIC, BORDER_CONSTANT=border) keeping the image size."""
    if cuda_ops.is_device_array(image):
        return cuda_ops.warp_affine_cubic(image, matrix, border)
    height, width = image.shape
    return cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)
