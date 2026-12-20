"""Long-horizontal-line skew detection and correction.

Works on a NumPy (CPU) or CuPy (GPU) page. Full-resolution work stays on the
page's device; only the compact detection sample is analysed on the host.
"""
from typing import Any

import cv2
import numpy as np

from . import arrays, cuda_ops

DESKEW_SAMPLE_MAX_DIMENSION = 900  # Projection-profile search is accurate at this compact working scale.
DESKEW_COARSE_STEP_DEGREES = 0.1
DESKEW_FINE_STEP_DEGREES = 0.01
DESKEW_MIN_ANGLE_DEGREES = 0.15
DESKEW_MIN_PROFILE_GAIN = 0.01  # Reject ambiguous profiles and use the established Hough fallback.
DESKEW_PROFILE_MARGIN = 0.05  # Ignore rotation-generated edge pixels in the projection score.


def deskew(image: Any, max_angle: float = 4.0) -> tuple[Any, float]:
    """Detect a robust median skew angle and rotate with white border fill."""
    height, width = image.shape
    if min(height, width) < 100:
        return image, 0.0
    scale = min(1.0, DESKEW_SAMPLE_MAX_DIMENSION / max(height, width))
    sample = arrays.resize_area(image, None, fx=scale, fy=scale) if scale < 1 else image
    sample = arrays.to_host(sample)
    on_gpu = cuda_ops.is_device_array(image)
    angle = _projection_profile_angle(sample, max_angle, on_gpu)
    if angle is None:
        angle = _hough_angle(sample, max_angle)
    if angle is None or abs(angle) < DESKEW_MIN_ANGLE_DEGREES:
        return image, 0.0
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return arrays.rotate_cubic(image, matrix, 255), angle


def _projection_profile_angle(sample: np.ndarray, max_angle: float, on_gpu: bool = False) -> float | None:
    """Estimate skew by maximizing row-projection variance on a compact binary image.

    Return ``None`` for ambiguous or edge-peaked profiles so established Hough
    detection remains the conservative fallback for unusual page content.
    """
    binary = cv2.threshold(sample, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    if not np.any(binary):
        return 0.0
    height, width = binary.shape
    left, right = int(width * DESKEW_PROFILE_MARGIN), int(width * (1 - DESKEW_PROFILE_MARGIN))
    if right - left < 2:
        return None
    def scores(angles: np.ndarray) -> np.ndarray:
        row_ink = (_row_ink_cuda if on_gpu else _row_ink_cpu)(binary, angles, left, right).astype(np.float64)
        row_ink -= row_ink.mean(axis=1, keepdims=True)
        return np.einsum("ij,ij->i", row_ink, row_ink)

    coarse_angles = np.arange(-max_angle, max_angle + DESKEW_COARSE_STEP_DEGREES / 2,
                              DESKEW_COARSE_STEP_DEGREES)
    coarse_scores = scores(coarse_angles)
    best_index = int(np.argmax(coarse_scores))
    coarse_best = float(coarse_angles[best_index])
    if best_index in (0, len(coarse_angles) - 1):
        return None

    fine_angles = np.arange(coarse_best - DESKEW_COARSE_STEP_DEGREES,
                            coarse_best + DESKEW_COARSE_STEP_DEGREES + DESKEW_FINE_STEP_DEGREES / 2,
                            DESKEW_FINE_STEP_DEGREES)
    # Score the zero-angle baseline in the same batch as the fine search.
    fine_and_baseline = scores(np.append(fine_angles, 0.0))
    fine_scores, baseline_score = fine_and_baseline[:-1], float(fine_and_baseline[-1])
    best_index = int(np.argmax(fine_scores))
    best_angle = float(fine_angles[best_index])
    if best_index in (0, len(fine_angles) - 1):
        return None
    profile_gain = (float(fine_scores[best_index]) - baseline_score) / max(1.0, baseline_score)
    if abs(best_angle) < DESKEW_MIN_ANGLE_DEGREES:
        return 0.0
    if profile_gain < DESKEW_MIN_PROFILE_GAIN:
        return None
    return best_angle


def _rotation_matrices(shape: tuple[int, int], angles: np.ndarray) -> list[np.ndarray]:
    """Return OpenCV rotation matrices about the image center for each angle."""
    height, width = shape
    return [cv2.getRotationMatrix2D((width / 2, height / 2), float(angle), 1.0) for angle in angles]


def _row_ink_cpu(binary: np.ndarray, angles: np.ndarray, left: int, right: int) -> np.ndarray:
    """Count ink per row in columns [left, right) after each nearest-neighbour rotation."""
    height, width = binary.shape
    counts = []
    for matrix in _rotation_matrices(binary.shape, angles):
        rotated = cv2.warpAffine(binary, matrix, (width, height), flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        counts.append(np.count_nonzero(rotated[:, left:right], axis=1))
    return np.asarray(counts)


def _row_ink_cuda(binary: np.ndarray, angles: np.ndarray, left: int, right: int) -> np.ndarray:
    """CUDA equivalent of :func:`_row_ink_cpu`, evaluating all angles in one launch."""
    inverse = np.asarray([cv2.invertAffineTransform(matrix)
                          for matrix in _rotation_matrices(binary.shape, angles)])
    return cuda_ops.projection_row_counts(binary, inverse, left, right)


def _hough_angle(sample: np.ndarray, max_angle: float) -> float | None:
    """Run the established line-based detector when projection confidence is low."""
    sample_height, sample_width = sample.shape
    binary = cv2.threshold(sample, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    merged = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, sample_width // 35), 1)))
    lines = cv2.HoughLinesP(cv2.Canny(merged, 50, 150), 1, np.pi / 1800, 80,
                            minLineLength=max(60, sample_width // 4), maxLineGap=max(8, sample_width // 50))
    if lines is None or len(lines) == 0:
        return None
    segments = np.asarray(lines).reshape(-1, 4)
    dx = segments[:, 2] - segments[:, 0]
    dy = segments[:, 3] - segments[:, 1]
    angles = np.degrees(np.arctan2(dy, dx))
    angles = angles[(np.abs(angles) <= max_angle) & (np.abs(dx) > 0)]
    if len(angles) < 3:
        return None
    angle = float(np.median(angles))
    return angle
