"""Smart connected-component dust and optional adaptive threshold cleanup."""
import cv2
import numpy as np


def remove_specks(image: np.ndarray, max_area: int = 6) -> np.ndarray:
    """Remove tiny isolated marks while protecting nearby punctuation and fine text."""
    if max_area <= 0 or min(image.shape) < 10:
        return image
    count, labels, stats, _ = cv2.connectedComponentsWithStats((image < 215).astype(np.uint8), 8)
    if count <= 1:
        return image
    areas = stats[:, cv2.CC_STAT_AREA]
    widths, heights = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
    candidates = (areas <= max_area) & (widths <= 5) & (heights <= 5)
    candidates[0] = False
    substantial = (areas > max_area) & (widths > 1) & (heights > 1)
    nearby_ink = cv2.dilate(substantial[labels].astype(np.uint8),
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    output = image.copy()
    output[candidates[labels] & ~nearby_ink] = 255
    return output


def adaptive_sauvola(image: np.ndarray) -> np.ndarray:
    """Optional local adaptive black-and-white output for difficult paper."""
    block = max(15, min(51, (min(image.shape) // 20) | 1))
    values = image.astype(np.float32)
    mean = cv2.boxFilter(values, -1, (block, block), normalize=True)
    square_mean = cv2.boxFilter(values * values, -1, (block, block), normalize=True)
    std = np.sqrt(np.maximum(0, square_mean - mean * mean))
    return np.where(values < mean * (1 + .2 * (std / 128 - 1)), 0, 255).astype(np.uint8)
