"""Connected-component-protected scanner border and streak cleanup (CPU or GPU page)."""
from typing import Any

import cv2
import numpy as np

from . import arrays

BAR_CORE_ROW_FRACTION = 0.90  # A row this dark across the width is the body of a scanner bar.
BAR_EDGE_ROW_FRACTION = 0.50  # Adjacent rows this dark belong to the same bar (soft edges).
BAR_FRINGE_ROWS = 2  # Extra rows whitened on each side to remove the bar's antialiased fringe.
BAR_ZONE_FRACTION = 0.10  # Bars are searched in the top/bottom 10% of the page height.


def remove_scanner_edges(image: Any, threshold: int = 235,
                         edge_zone_x: float = 0.14, edge_zone_y: float = 0.035) -> Any:
    """Remove isolated dark bars/streaks while preserving components connected to page content."""
    height, width = image.shape
    if min(height, width) < 40:
        return image
    xp = arrays.xp(image)
    result = image.copy()
    x_zone, y_zone = max(1, int(width * edge_zone_x)), max(1, int(height * edge_zone_y))
    _remove_full_width_bars(result, threshold, max(1, int(height * BAR_ZONE_FRACTION)), max(6, int(height * .015)))
    count, labels, stats = arrays.connected_components(result < threshold)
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
    if remove.any():
        result[arrays.lookup(labels, remove)] = 255

    # Detached side bars are isolated in 2D and remain within the edge zone.
    count, labels, stats = arrays.connected_components(result < threshold)
    if count <= 1:
        return result
    dark_fraction = arrays.to_host(xp.mean(result < threshold, axis=0))
    for is_left in (True, False):
        columns = list(range(x_zone)) if is_left else list(range(width - 1, width - x_zone - 1, -1))
        active = dark_fraction[columns] >= .015
        transitions = np.diff(np.r_[False, active, False].astype(np.int8))
        starts, ends = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
        for start, end in zip(starts, ends):
            if start == 0 or end >= len(active) or end - start > max(8, int(width * .08)):
                continue
            candidate = [columns[index] for index in range(start, end)]
            ids = arrays.to_host(xp.unique(labels[:, candidate]))
            ids = ids[ids > 0]
            if not len(ids):
                continue
            comp_x = stats[ids, cv2.CC_STAT_LEFT]
            comp_w = stats[ids, cv2.CC_STAT_WIDTH]
            reaches_page = np.any(comp_x + comp_w > x_zone + 2) if is_left else np.any(comp_x < width - x_zone - 2)
            coverage = float(xp.mean(xp.min(result[:, candidate], axis=1) < threshold))
            if not reaches_page and coverage >= .20:
                result[:, candidate] = 255
    return result


def _remove_full_width_bars(result: Any, threshold: int, y_zone: int, max_height: int) -> None:
    """Whiten thin full-width scanner/letterbox bars near the top and bottom (in place).

    Such bars are often joined to thin vertical scanner lines, which makes their
    connected component page-tall and hides them from the component rules. A row
    profile finds them regardless; tall inverted headers exceed ``max_height``.
    """
    height = result.shape[0]
    rows = arrays.to_host(arrays.xp(result).mean(result < threshold, axis=1))
    core, edge = rows >= BAR_CORE_ROW_FRACTION, rows >= BAR_EDGE_ROW_FRACTION
    transitions = np.diff(np.r_[False, edge, False].astype(np.int8))
    for start, end in zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)):
        in_zone = end <= y_zone or start >= height - y_zone
        if in_zone and end - start <= max_height and core[start:end].any():
            result[max(0, start - BAR_FRINGE_ROWS):min(height, end + BAR_FRINGE_ROWS), :] = 255
