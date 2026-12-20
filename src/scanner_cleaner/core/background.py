"""Illumination normalization and subtle image enhancement."""
import cv2
import numpy as np

from .compute import opencl_enabled, run_opencl_or_cpu


def normalize_background(image: np.ndarray, low_cut: int = 65, high_cut: int = 225) -> np.ndarray:
    """Divide out a smooth estimated paper background and stretch grayscale contrast."""
    if opencl_enabled():
        return run_opencl_or_cpu(
            lambda: _normalize_background_opencl(image, low_cut, high_cut),
            lambda: _normalize_background_cpu(image, low_cut, high_cut),
        )
    return _normalize_background_cpu(image, low_cut, high_cut)


def _normalize_background_cpu(image: np.ndarray, low_cut: int, high_cut: int) -> np.ndarray:
    """Run the established CPU background normalization path."""
    height, width = image.shape
    scale = min(1.0, 500.0 / max(1, width))
    sample = cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
    dilated = cv2.dilate(sample, np.ones((15, 15), np.uint8))
    kernel = min(25, max(3, min(dilated.shape) | 1))
    if kernel % 2 == 0:
        kernel -= 1
    background = cv2.medianBlur(dilated, kernel)
    background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    normalized = cv2.divide(image, np.clip(background, 1, 255).astype(np.uint8), scale=255)
    stretched = (normalized.astype(np.float32) - low_cut) * (255.0 / max(1, high_cut - low_cut))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def _normalize_background_opencl(image: np.ndarray, low_cut: int, high_cut: int) -> np.ndarray:
    """Keep resize, morphology, median filtering, and division on OpenCL when supported."""
    height, width = image.shape
    scale = min(1.0, 500.0 / max(1, width))
    sample_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    source = cv2.UMat(image)
    sample = cv2.resize(source, sample_size, interpolation=cv2.INTER_AREA)
    dilated = cv2.dilate(sample, np.ones((15, 15), np.uint8))
    kernel = min(25, max(3, min(sample_size[1], sample_size[0]) | 1))
    if kernel % 2 == 0:
        kernel -= 1
    background = cv2.medianBlur(dilated, kernel)
    background = cv2.resize(background, (width, height), interpolation=cv2.INTER_LINEAR)
    background = cv2.max(background, 1)
    normalized = cv2.divide(source, background, scale=255).get()
    stretched = (normalized.astype(np.float32) - low_cut) * (255.0 / max(1, high_cut - low_cut))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def denoise_gently(image: np.ndarray) -> np.ndarray:
    """Apply mild non-local-means denoising designed to retain text edges."""
    return cv2.fastNlMeansDenoising(image, None, h=3, templateWindowSize=7, searchWindowSize=21)


def sharpen_ink(image: np.ndarray) -> np.ndarray:
    """Apply restrained unsharp masking."""
    blurred = cv2.GaussianBlur(image, (0, 0), 1.0)
    return cv2.addWeighted(image, 1.12, blurred, -0.12, 0)
