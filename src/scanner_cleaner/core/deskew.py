"""Long-horizontal-line skew detection and correction."""
import cv2
import numpy as np

from .compute import opencl_enabled, run_opencl_or_cpu

DESKEW_SAMPLE_MAX_DIMENSION = 1800  # Preserve the established Hough sampling scale and angle accuracy.


def deskew(image: np.ndarray, max_angle: float = 4.0) -> tuple[np.ndarray, float]:
    """Detect a robust median skew angle and rotate with white border fill."""
    height, width = image.shape
    if min(height, width) < 100:
        return image, 0.0
    scale = min(1.0, DESKEW_SAMPLE_MAX_DIMENSION / max(height, width))
    if scale < 1 and opencl_enabled():
        sample = run_opencl_or_cpu(
            lambda: cv2.resize(cv2.UMat(image), None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA).get(),
            lambda: cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
        )
    else:
        sample = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    sample_height, sample_width = sample.shape
    binary = cv2.threshold(sample, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    merged = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, sample_width // 35), 1)))
    lines = cv2.HoughLinesP(cv2.Canny(merged, 50, 150), 1, np.pi / 1800, 80,
                            minLineLength=max(60, sample_width // 4), maxLineGap=max(8, sample_width // 50))
    if lines is None or len(lines) == 0:
        return image, 0.0
    segments = np.asarray(lines).reshape(-1, 4)
    dx = segments[:, 2] - segments[:, 0]
    dy = segments[:, 3] - segments[:, 1]
    angles = np.degrees(np.arctan2(dy, dx))
    angles = angles[(np.abs(angles) <= max_angle) & (np.abs(dx) > 0)]
    if len(angles) < 3:
        return image, 0.0
    angle = float(np.median(angles))
    if abs(angle) < 0.15:
        return image, 0.0
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    rotated = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return rotated, angle
