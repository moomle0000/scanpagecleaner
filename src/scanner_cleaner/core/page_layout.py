"""Book-level page layout: blank-page detection, shared orientation, uniform paper canvas.

Cleaned pages are cropped to their content, so their sizes differ. For a
standard paper size every kept page is placed on the same canvas (e.g. A4 at
the render DPI) using one book-wide scale, so text stays the same size from
page to page. Pages are never rotated; the canvas orientation follows the
majority of source pages.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from typing import Any, Callable, NamedTuple

import cv2
import numpy as np

from scanner_cleaner.io.image_io import read_gray, write_png
from . import arrays

LAYOUT_STEP = "Page Layout: Paper Size & Blank Pages"
PAPER_SIZES_MM = {"A4": (210.0, 297.0), "Letter": (215.9, 279.4)}
CANVAS_MARGIN_MM = 6.0  # White border kept around content on the paper canvas.
BOOK_SCALE_PERCENTILE = 10  # The shared scale fits this lower percentile -> ~90% of pages fit as-is.
FILL_CENTER_FRACTION = 0.75  # Content at least this tall is centred vertically; shorter keeps its position.
INK_THRESHOLD = 215  # Same ink level the crop stage uses.
COVERAGE_CELL_FRACTION = 0.01  # Coverage grid cell = 1% of the page width (~2 mm on A4).
COVERAGE_MIN_SIDE_FRACTION = 0.005  # Ignore marks smaller than 0.5% of page width (~1 mm): dust, bleed-through.
COVERAGE_CELL_INK = 0.03  # A grid cell counts as content when this fraction of it is ink.


class PageInfo(NamedTuple):
    """Geometry and content measures of one processed page."""
    source_size: tuple[int, int]  # (width, height) of the page after deskew, before crop.
    content_box: tuple[int, int, int, int]  # (left, top, right, bottom) crop within the source.
    coverage: float  # Fraction of the source page area occupied by content blocks.


@dataclass(frozen=True)
class BookLayout:
    """Decisions shared by every page of the output."""
    kept: list[int]
    removed: list[int]
    canvas_size: tuple[int, int] | None  # (width, height) px, or None to keep page images as-is.
    margin: int
    scale: float


def content_coverage(image: Any, source_size: tuple[int, int]) -> float:
    """Fraction of the source page covered by content blocks (text lines, figures).

    Marks smaller than ~1 mm are ignored; remaining ink is counted on a grid of
    ~2 mm cells and closed so a text line counts as one solid block. A blank page
    scores ~0%, a sparse title page well above 10%.
    """
    source_width, source_height = source_size
    cell = max(2, round(source_width * COVERAGE_CELL_FRACTION))
    min_side = max(2, round(source_width * COVERAGE_MIN_SIDE_FRACTION))
    count, labels, stats = arrays.connected_components(image < INK_THRESHOLD)
    if count <= 1:
        return 0.0
    keep = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= min_side
    keep[0] = False
    if not keep.any():
        return 0.0
    mask = arrays.lookup(labels, keep)
    rows, columns = mask.shape[0] // cell, mask.shape[1] // cell
    if rows == 0 or columns == 0:
        return 0.0
    blocks = mask[:rows * cell, :columns * cell].reshape(rows, cell, columns, cell).mean(axis=(1, 3))
    cells = (arrays.to_host(blocks) >= COVERAGE_CELL_INK).astype(np.uint8)
    cells = cv2.morphologyEx(cells, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    total_cells = max(1, (source_height // cell) * (source_width // cell))
    return float(cells.sum()) / total_cells


def plan_layout(infos: list[PageInfo], page_sizes: list[tuple[int, int]], paper: str | None, dpi: int,
                remove_blank: bool, blank_max_coverage: float) -> BookLayout:
    """Choose kept pages, canvas orientation/size, and the shared scale for a book."""
    removed = [i for i, info in enumerate(infos) if remove_blank and info.coverage < blank_max_coverage]
    kept = [i for i in range(len(infos)) if i not in set(removed)]
    if not kept:  # Never export an empty document; keep everything instead.
        kept, removed = list(range(len(infos))), []
    if paper not in PAPER_SIZES_MM:
        return BookLayout(kept, removed, None, 0, 1.0)
    portrait = sum(infos[i].source_size[1] >= infos[i].source_size[0] for i in kept)
    short_mm, long_mm = PAPER_SIZES_MM[paper]
    if portrait * 2 >= len(kept):
        width_mm, height_mm = short_mm, long_mm
    else:
        width_mm, height_mm = long_mm, short_mm
    canvas = (round(width_mm / 25.4 * dpi), round(height_mm / 25.4 * dpi))
    margin = round(CANVAS_MARGIN_MM / 25.4 * dpi)
    fits = [_fit_scale(page_sizes[i], canvas, margin) for i in kept]
    return BookLayout(kept, removed, canvas, margin, float(np.percentile(fits, BOOK_SCALE_PERCENTILE)))


def _fit_scale(size: tuple[int, int], canvas: tuple[int, int], margin: int) -> float:
    width, height = size
    return min((canvas[0] - 2 * margin) / max(1, width), (canvas[1] - 2 * margin) / max(1, height))


def compose_page(image: np.ndarray, info: PageInfo, layout: BookLayout) -> np.ndarray:
    """Place a cropped page on the white paper canvas at the shared scale.

    Pages larger than the shared scale allows are shrunk to fit. Content is centred
    horizontally; short content keeps its relative vertical position on the source
    page (e.g. a chapter ending stays at the top) and tall content is centred.
    """
    canvas_width, canvas_height = layout.canvas_size
    height, width = image.shape
    scale = min(layout.scale, _fit_scale((width, height), layout.canvas_size, layout.margin))
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
    x = (canvas_width - new_width) // 2
    usable = canvas_height - 2 * layout.margin
    if new_height >= FILL_CENTER_FRACTION * usable:
        y = (canvas_height - new_height) // 2
    else:
        top, bottom = info.content_box[1], info.content_box[3]
        center = (top + bottom) / 2 / max(1, info.source_size[1])
        y = round(center * canvas_height - new_height / 2)
        y = min(max(y, layout.margin), canvas_height - layout.margin - new_height)
    canvas = np.full((canvas_height, canvas_width), 255, np.uint8)
    canvas[y:y + new_height, x:x + new_width] = resized
    return canvas


def describe_layout(layout: BookLayout, paper: str | None) -> str:
    """One-line, user-facing summary of the layout decisions (1-based page numbers)."""
    parts = []
    if layout.canvas_size:
        width, height = layout.canvas_size
        orientation = "portrait" if height >= width else "landscape"
        parts.append(f"{len(layout.kept)} pages on {paper} {orientation} ({width}x{height} px), scale {layout.scale:.3f}")
    else:
        parts.append(f"{len(layout.kept)} pages kept at their own size")
    if layout.removed:
        parts.append("removed blank pages: " + ", ".join(str(i + 1) for i in layout.removed))
    return "; ".join(parts)


def layout_book(paths: list[str], infos: list[PageInfo], output_dir: str, paper: str | None, dpi: int,
                remove_blank: bool, blank_max_coverage: float, workers: int = 4,
                cancelled: Callable[[], bool] | None = None) -> tuple[list[str], BookLayout]:
    """Apply the book layout to processed page PNGs; return the final page paths and decisions."""
    page_sizes = [(box[2] - box[0], box[3] - box[1]) for box in (info.content_box for info in infos)]
    layout = plan_layout(infos, page_sizes, paper, dpi, remove_blank, blank_max_coverage)
    if layout.canvas_size is None:
        return [paths[i] for i in layout.kept], layout
    os.makedirs(output_dir, exist_ok=True)

    def compose(index: int) -> str:
        if cancelled and cancelled():
            raise InterruptedError("Processing cancelled")
        target = os.path.join(output_dir, f"page-{index + 1:05d}.png")
        write_png(target, compose_page(read_gray(paths[index]), infos[index], layout), compact=True)
        return target

    with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="scan-layout") as executor:
        return list(executor.map(compose, layout.kept)), layout
