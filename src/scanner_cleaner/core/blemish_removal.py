"""Smart connected-component dust and optional adaptive threshold cleanup (CPU or GPU page)."""
from typing import Any

import cv2
import numpy as np

from . import arrays

SPECK_PROTECT_DIAMETER = 9  # Specks within this ellipse of real ink are kept (punctuation, dots).


def remove_specks(image: Any, max_area: int = 6) -> Any:
    """Remove tiny isolated marks while protecting nearby punctuation and fine text."""
    if max_area <= 0 or min(image.shape) < 10:
        return image
    count, labels, stats = arrays.connected_components(image < 215)
    if count <= 1:
        return image
    areas = stats[:, cv2.CC_STAT_AREA]
    widths, heights = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    candidates = (areas <= max_area) & (widths <= 5) & (heights <= 5)
    candidates[0] = False
    if not candidates.any():
        return image
    substantial = (areas > max_area) & (widths > 1) & (heights > 1)
    # Label 0 is the paper background, not ink; counting it as "substantial"
    # would protect every speck and silently disable this stage.
    substantial[0] = False
    footprint = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SPECK_PROTECT_DIAMETER, SPECK_PROTECT_DIAMETER))
    nearby_ink = arrays.dilate(arrays.lookup(labels, substantial.astype(np.uint8)), footprint) > 0
    output = image.copy()
    output[arrays.lookup(labels, candidates) & ~nearby_ink] = 255
    return output


def adaptive_sauvola(image: Any) -> Any:
    """Optional local adaptive black-and-white output for difficult paper."""
    values = arrays.to_host(image).astype(np.float32)
    block = max(15, min(51, (min(values.shape) // 20) | 1))
    mean = cv2.boxFilter(values, -1, (block, block), normalize=True)
    square_mean = cv2.boxFilter(values * values, -1, (block, block), normalize=True)
    std = np.sqrt(np.maximum(0, square_mean - mean * mean))
    result = np.where(values < mean * (1 + .2 * (std / 128 - 1)), 0, 255).astype(np.uint8)
    return arrays.like(image, result)
