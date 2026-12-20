"""Safe content crop and output canvas utilities."""
import cv2
import numpy as np


def crop_to_content(image: np.ndarray, padding: int = 35) -> np.ndarray:
    """Crop outer blank space without moving a content boundary beyond the source edge."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((image < 215).astype(np.uint8), 8)
    if count <= 1:
        return image
    keep = (stats[:, cv2.CC_STAT_AREA] >= 20).astype(np.uint8)
    keep[0] = 0
    coordinates = cv2.findNonZero(keep[labels])
    if coordinates is None:
        return image
    x, y, width, height = cv2.boundingRect(coordinates)
    # If content is already close to a source margin, retain that full axis.
    # This is deliberately conservative for page numbers, notes, and table rules.
    left = 0 if x <= padding + 2 else max(0, x - padding)
    top = 0 if y <= padding + 2 else max(0, y - padding)
    right = image.shape[1] if x + width >= image.shape[1] - padding - 2 else min(image.shape[1], x + width + padding)
    bottom = image.shape[0] if y + height >= image.shape[0] - padding - 2 else min(image.shape[0], y + height + padding)
    return image[top:bottom, left:right]


def center_on_canvas(image: np.ndarray, canvas_size: tuple[int, int], padding: int = 0) -> np.ndarray:
    """Scale-to-fit and center an image on a white (width, height) canvas."""
    canvas_width, canvas_height = canvas_size
    available_width = max(1, canvas_width - 2 * padding)
    available_height = max(1, canvas_height - 2 * padding)
    scale = min(available_width / image.shape[1], available_height / image.shape[0])
    width, height = max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    canvas = np.full((canvas_height, canvas_width), 255, dtype=np.uint8)
    x, y = (canvas_width - width) // 2, (canvas_height - height) // 2
    canvas[y:y + height, x:x + width] = resized
    return canvas
