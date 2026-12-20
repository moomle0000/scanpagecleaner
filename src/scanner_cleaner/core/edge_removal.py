"""Connected-component-protected scanner border and streak cleanup."""
import cv2
import numpy as np


def remove_scanner_edges(image: np.ndarray, threshold: int = 235,
                         edge_zone_x: float = 0.14, edge_zone_y: float = 0.035) -> np.ndarray:
    """Remove isolated dark bars/streaks while preserving components connected to page content."""
    height, width = image.shape
    if min(height, width) < 40:
        return image
    result = image.copy()
    x_zone, y_zone = max(1, int(width * edge_zone_x)), max(1, int(height * edge_zone_y))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((result < threshold).astype(np.uint8), 8)
    if count <= 1:
        return result
    x, y = stats[1:, cv2.CC_STAT_LEFT], stats[1:, cv2.CC_STAT_TOP]
    component_width = stats[1:, cv2.CC_STAT_WIDTH]
    component_height = stats[1:, cv2.CC_STAT_HEIGHT]
    side_bars = (((x + component_width <= x_zone) | (x >= width - x_zone)) &
                 (component_width <= int(width * .10)) & (component_height >= int(height * .08)))
    touching_bars = (((x <= 2) | (x + component_width >= width - 2)) &
                     (component_width <= int(width * .10)) & (component_height >= int(height * .08)))
    horizontal_streaks = (((y + component_height <= y_zone) | (y >= height - y_zone)) &
                          (component_height <= max(6, int(height * .015))) &
                          (component_width >= int(width * .12)))
    remove = np.zeros(count, dtype=bool)
    remove[1:] = side_bars | touching_bars | horizontal_streaks
    result[remove[labels]] = 255

    # Detached side bars are isolated in 2D and remain within the edge zone.
    count, labels, stats, _ = cv2.connectedComponentsWithStats((result < threshold).astype(np.uint8), 8)
    if count <= 1:
        return result
    dark_fraction = np.mean(result < threshold, axis=0)
    for is_left in (True, False):
        columns = list(range(x_zone)) if is_left else list(range(width - 1, width - x_zone - 1, -1))
        active = np.asarray([dark_fraction[column] >= .015 for column in columns])
        transitions = np.diff(np.r_[False, active, False].astype(np.int8))
        starts, ends = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
        for start, end in zip(starts, ends):
            if start == 0 or end >= len(active) or end - start > max(8, int(width * .08)):
                continue
            candidate = [columns[index] for index in range(start, end)]
            ids = np.unique(labels[:, candidate]); ids = ids[ids > 0]
            if not len(ids):
                continue
            comp_x = stats[ids, cv2.CC_STAT_LEFT]
            comp_w = stats[ids, cv2.CC_STAT_WIDTH]
            reaches_page = np.any(comp_x + comp_w > x_zone + 2) if is_left else np.any(comp_x < width - x_zone - 2)
            coverage = np.mean(np.min(result[:, candidate], axis=1) < threshold)
            if not reaches_page and coverage >= .20:
                result[:, candidate] = 255
    return result
