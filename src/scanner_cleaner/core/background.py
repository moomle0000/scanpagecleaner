"""Illumination normalization and subtle image enhancement (CPU, OpenCL, or GPU page)."""
from typing import Any

import cv2
import numpy as np

from . import arrays, cuda_ops
from .compute import opencl_enabled, run_opencl_or_cpu

BACKGROUND_SAMPLE_WIDTH = 500.0  # Paper-background estimate is computed at this compact width.
BACKGROUND_DILATE_SIZE = 15  # Removes ink from the estimate before median smoothing.
BACKGROUND_MEDIAN_MAX = 25  # Largest median kernel used to smooth the estimate.


def normalize_background(image: Any, low_cut: int = 65, high_cut: int = 225) -> Any:
    """Divide out a smooth estimated paper background and stretch grayscale contrast."""
    if cuda_ops.is_device_array(image):
        return cuda_ops.divide_and_stretch(image, _estimate_background(image), low_cut, high_cut)
    if opencl_enabled():
        return run_opencl_or_cpu(
            lambda: _normalize_background_opencl(image, low_cut, high_cut),
            lambda: _normalize_background_cpu(image, low_cut, high_cut),
        )
    return _normalize_background_cpu(image, low_cut, high_cut)


def _smooth_sample(sample: np.ndarray) -> np.ndarray:
    """Remove ink and smooth a compact host sample of the page."""
    dilated = cv2.dilate(sample, np.ones((BACKGROUND_DILATE_SIZE, BACKGROUND_DILATE_SIZE), np.uint8))
    kernel = min(BACKGROUND_MEDIAN_MAX, max(3, min(dilated.shape) | 1))
    if kernel % 2 == 0:
        kernel -= 1
    return cv2.medianBlur(dilated, kernel)


def _estimate_background(image: Any) -> Any:
    """Estimate a smooth full-resolution paper background (values 1-255) on the page's device."""
    height, width = image.shape
    scale = min(1.0, BACKGROUND_SAMPLE_WIDTH / max(1, width))
    sample = arrays.resize_area(image, (max(1, int(width * scale)), max(1, int(height * scale))))
    # The compact sample is tiny; its morphology runs on the host with OpenCV.
    background = arrays.like(image, _smooth_sample(arrays.to_host(sample)))
    background = arrays.resize_linear(background, (width, height))
    return arrays.xp(image).maximum(background, 1)


def _normalize_background_cpu(image: np.ndarray, low_cut: int, high_cut: int) -> np.ndarray:
    """Run the established CPU background normalization path."""
    normalized = cv2.divide(image, _estimate_background(image), scale=255)
    stretched = (normalized.astype(np.float32) - low_cut) * (255.0 / max(1, high_cut - low_cut))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def _normalize_background_opencl(image: np.ndarray, low_cut: int, high_cut: int) -> np.ndarray:
    """Keep resize, morphology, median filtering, and division on OpenCL when supported."""
    height, width = image.shape
    scale = min(1.0, BACKGROUND_SAMPLE_WIDTH / max(1, width))
    sample_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    source = cv2.UMat(image)
    sample = cv2.resize(source, sample_size, interpolation=cv2.INTER_AREA)
    dilated = cv2.dilate(sample, np.ones((BACKGROUND_DILATE_SIZE, BACKGROUND_DILATE_SIZE), np.uint8))
    kernel = min(BACKGROUND_MEDIAN_MAX, max(3, min(sample_size[1], sample_size[0]) | 1))
    if kernel % 2 == 0:
        kernel -= 1
    background = cv2.medianBlur(dilated, kernel)
    background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    background = cv2.max(background, 1)
    normalized = cv2.divide(source, background, scale=255).get()
    stretched = (normalized.astype(np.float32) - low_cut) * (255.0 / max(1, high_cut - low_cut))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def denoise_gently(image: Any) -> Any:
    """Apply mild non-local-means denoising designed to retain text edges."""
    result = cv2.fastNlMeansDenoising(arrays.to_host(image), None, h=3, templateWindowSize=7, searchWindowSize=21)
    return arrays.like(image, result)


def sharpen_ink(image: Any) -> Any:
    """Apply restrained unsharp masking."""
    host = arrays.to_host(image)
    blurred = cv2.GaussianBlur(host, (0, 0), 1.0)
    return arrays.like(image, cv2.addWeighted(host, 1.12, blurred, -0.12, 0))
