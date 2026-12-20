"""Streaming PDF extraction, natural image discovery, and final assembly."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Callable, Iterable

import img2pdf
import pymupdf as fitz
import numpy as np

from .image_io import write_png

logger = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
CANCEL_POLL_SECONDS = 0.25  # How often a parallel render checks for cancellation.
RENDER_CHUNK_PAGES = 4  # Pages per render task: small enough for quick cancellation and balance.
RENDER_MAX_PROCESSES = 8  # PyMuPDF is not thread-safe, so rendering scales with processes.
# "Original" page size: pixels map to points at this resolution. Kept identical to the
# earlier PyMuPDF assembly (PNG read at 96 dpi, then scaled by 72/200), i.e. ~266.7 dpi.
ORIGINAL_PAGE_DPI = 200 * 96 / 72
STANDARD_PAGE_SIZES = {"A4": (595.276, 841.89), "Letter": (612.0, 792.0)}


def natural_key(path: str | Path) -> list:
    """Return a case-insensitive filename key with numeric sections sorted naturally."""
    return [int(part) if part.isdigit() else part.casefold()
            for part in re.split(r"(\d+)", Path(path).name)]


def discover_images(paths: Iterable[str | Path]) -> list[str]:
    """Expand folders and sort/deduplicate supported image paths."""
    found: set[str] = set()
    for item in paths:
        candidate = Path(item)
        if candidate.is_dir():
            found.update(str(p.resolve()) for p in candidate.iterdir()
                         if p.is_file() and p.suffix.casefold() in IMAGE_EXTENSIONS)
        elif candidate.is_file() and candidate.suffix.casefold() in IMAGE_EXTENSIONS:
            found.add(str(candidate.resolve()))
    return sorted(found, key=natural_key)


def _render_pages(pdf_path: str, indices: list[int], output_dir: str, dpi: int) -> list[str]:
    """Render the given pages to grayscale PNGs (runs in a worker process)."""
    paths = []
    with fitz.open(pdf_path) as document:
        for index in indices:
            pixmap = document[index].get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72),
                                                 colorspace=fitz.csGRAY, alpha=False)
            pixels = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.stride)[:, :pixmap.width]
            output = os.path.join(output_dir, f"page-{index + 1:05d}.png")
            write_png(output, pixels)
            paths.append(output)
    return paths


def extract_pdf(pdf_path: str, output_dir: str, dpi: int = 250,
                cancelled: Callable[[], bool] | None = None) -> list[str]:
    """Render PDF pages to grayscale PNGs, one page at a time per worker process."""
    os.makedirs(output_dir, exist_ok=True)
    with fitz.open(pdf_path) as document:
        page_count = document.page_count
    chunks = [list(range(start, min(start + RENDER_CHUNK_PAGES, page_count)))
              for start in range(0, page_count, RENDER_CHUNK_PAGES)]
    processes = min(RENDER_MAX_PROCESSES, max(1, (os.cpu_count() or 1) - 1), len(chunks))
    results: dict[int, list[str]] = {}
    if processes > 1:
        try:
            _render_in_processes(pdf_path, chunks, output_dir, dpi, processes, results, cancelled)
        except BrokenProcessPool as error:
            # e.g. an embedding script without a ``__main__`` guard; finish in-process.
            logger.warning("Parallel PDF rendering unavailable (%s); rendering serially", error)
    for number, chunk in enumerate(chunks):
        if number in results:
            continue
        if cancelled and cancelled():
            raise InterruptedError("Processing cancelled")
        results[number] = _render_pages(pdf_path, chunk, output_dir, dpi)
    return [path for number in range(len(chunks)) for path in results[number]]


def _render_in_processes(pdf_path: str, chunks: list[list[int]], output_dir: str, dpi: int,
                         processes: int, results: dict[int, list[str]],
                         cancelled: Callable[[], bool] | None) -> None:
    """Render chunks in worker processes, storing each chunk's paths in ``results``."""
    with ProcessPoolExecutor(max_workers=processes) as pool:
        pending = {pool.submit(_render_pages, pdf_path, chunk, output_dir, dpi): number
                   for number, chunk in enumerate(chunks)}
        while pending:
            finished, _ = wait(pending, timeout=CANCEL_POLL_SECONDS, return_when=FIRST_COMPLETED)
            if cancelled and cancelled():
                pool.shutdown(wait=True, cancel_futures=True)
                raise InterruptedError("Processing cancelled")
            for future in finished:
                results[pending.pop(future)] = future.result()


def _page_layout(page_size: str, auto_size: tuple[float, float] | None) -> Callable:
    """Return an img2pdf layout function; images are centered on each page."""
    def layout(width_px: int, height_px: int, _dpi: tuple[float, float]) -> tuple[float, float, float, float]:
        if page_size in STANDARD_PAGE_SIZES or auto_size:
            page_width, page_height = auto_size or STANDARD_PAGE_SIZES[page_size]
            if not auto_size and width_px > height_px:
                page_width, page_height = page_height, page_width
            scale = min(page_width / width_px, page_height / height_px)
            return page_width, page_height, width_px * scale, height_px * scale
        page_width, page_height = width_px * 72 / ORIGINAL_PAGE_DPI, height_px * 72 / ORIGINAL_PAGE_DPI
        return page_width, page_height, page_width, page_height
    return layout


def assemble_pdf(image_paths: Iterable[str], output_path: str,
                 page_size: str = "Original", cancelled: Callable[[], bool] | None = None) -> int:
    """Embed page images losslessly (no re-compression) and verify the output page count."""
    paths = list(image_paths)
    if not paths:
        raise ValueError("There are no pages to export")
    auto_size = None
    if page_size == "Auto (max)":
        # Inspect image metadata only (no decoded page arrays) to choose a shared canvas.
        dimensions = []
        for path in paths:
            if cancelled and cancelled():
                raise InterruptedError("Processing cancelled")
            with fitz.open(path) as image_doc:
                dimensions.append((image_doc[0].rect.width, image_doc[0].rect.height))
        auto_size = (max(width for width, _ in dimensions), max(height for _, height in dimensions))
    if cancelled and cancelled():
        raise InterruptedError("Processing cancelled")
    output_parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_parent, exist_ok=True)
    descriptor, temporary_output = tempfile.mkstemp(prefix=".songbook-export-", suffix=".pdf", dir=output_parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            img2pdf.convert(paths, layout_fun=_page_layout(page_size, auto_size), outputstream=stream)
        with fitz.open(temporary_output) as verification:
            if verification.page_count != len(paths):
                raise RuntimeError(f"Expected {len(paths)} pages, exported {verification.page_count}")
            verified_count = verification.page_count
        os.replace(temporary_output, output_path)
        return verified_count
    finally:
        if os.path.exists(temporary_output):
            os.unlink(temporary_output)
