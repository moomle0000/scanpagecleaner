"""Safe content crop and output canvas utilities."""
from typing import Any

import cv2
import numpy as np

from . import arrays


def crop_to_content(image: Any, padding: int = 35) -> Any:
    """Crop outer blank space without moving a content boundary beyond the source edge."""
    left, top, right, bottom = content_box(image, padding)
    return image[top:bottom, left:right]


def content_box(image: Any, padding: int = 35) -> tuple[int, int, int, int]:
    """Return the safe crop box (left, top, right, bottom); the full image if nothing is found."""
    full = (0, 0, image.shape[1], image.shape[0])
    count, labels, stats = arrays.connected_components(image < 215)
    if count <= 1:
        return full
    keep = stats[:, cv2.CC_STAT_AREA] >= 20
    keep[0] = False
    bounds = _label_bounds(labels, keep)
    if bounds is None:
        return full
    x, y, width, height = bounds
    # If content is already close to a source margin, retain that full axis.
    # This is deliberately conservative for page numbers, notes, and table rules.
    left = 0 if x <= padding + 2 else max(0, x - padding)
    top = 0 if y <= padding + 2 else max(0, y - padding)
    right = image.shape[1] if x + width >= image.shape[1] - padding - 2 else min(image.shape[1], x + width + padding)
    bottom = image.shape[0] if y + height >= image.shape[0] - padding - 2 else min(image.shape[0], y + height + padding)
    return left, top, right, bottom


def _label_bounds(labels: Any, keep: np.ndarray) -> tuple[int, int, int, int] | None:
    """Bounding box (x, y, width, height) of pixels whose label is kept, like cv2.boundingRect."""
    xp = arrays.xp(labels)
    mask = arrays.lookup(labels, keep)
    rows = arrays.to_host(xp.flatnonzero(mask.any(axis=1)))
    if not len(rows):
        return None
    columns = arrays.to_host(xp.flatnonzero(mask.any(axis=0)))
    return int(columns[0]), int(rows[0]), int(columns[-1] - columns[0] + 1), int(rows[-1] - rows[0] + 1)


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
