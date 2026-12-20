"""Streaming PDF extraction, natural image discovery, and final assembly."""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Callable, Iterable

import pymupdf as fitz
import numpy as np

from .image_io import write_png

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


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


def extract_pdf(pdf_path: str, output_dir: str, dpi: int = 250,
                cancelled: Callable[[], bool] | None = None) -> list[str]:
    """Render PDF pages one at a time to grayscale PNGs."""
    os.makedirs(output_dir, exist_ok=True)
    paths = []
    with fitz.open(pdf_path) as document:
        for index, page in enumerate(document):
            if cancelled and cancelled():
                raise InterruptedError("Processing cancelled")
            pixmap = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72),
                                     colorspace=fitz.csGRAY, alpha=False)
            pixels = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.stride)[:, :pixmap.width]
            output = os.path.join(output_dir, f"page-{index + 1:05d}.png")
            write_png(output, pixels)
            paths.append(output)
    return paths


def assemble_pdf(image_paths: Iterable[str], output_path: str,
                 page_size: str = "Original", cancelled: Callable[[], bool] | None = None) -> int:
    """Assemble images incrementally and verify output page count."""
    paths = list(image_paths)
    if not paths:
        raise ValueError("There are no pages to export")
    standard_sizes = {"A4": (595.276, 841.89), "Letter": (612.0, 792.0)}
    auto_size = None
    if page_size == "Auto (max)":
        # Inspect image metadata only (no decoded page arrays) to choose a shared canvas.
        dimensions = []
        for path in paths:
            with fitz.open(path) as image_doc:
                dimensions.append((image_doc[0].rect.width, image_doc[0].rect.height))
        auto_size = (max(width for width, _ in dimensions), max(height for _, height in dimensions))
    result = fitz.open()
    temporary_output = None
    try:
        for path in paths:
            if cancelled and cancelled():
                raise InterruptedError("Processing cancelled")
            with fitz.open(path) as image_doc:
                pix = image_doc[0].get_pixmap()
                width, height = pix.width, pix.height
            if page_size in standard_sizes:
                page_width, page_height = standard_sizes[page_size]
                if width > height:
                    page_width, page_height = page_height, page_width
                scale = min(page_width / width, page_height / height)
                image_width, image_height = width * scale, height * scale
                rect = fitz.Rect((page_width - image_width) / 2, (page_height - image_height) / 2,
                                 (page_width + image_width) / 2, (page_height + image_height) / 2)
            elif auto_size:
                page_width, page_height = auto_size
                scale = min(page_width / width, page_height / height)
                image_width, image_height = width * scale, height * scale
                rect = fitz.Rect((page_width - image_width) / 2, (page_height - image_height) / 2,
                                 (page_width + image_width) / 2, (page_height + image_height) / 2)
            else:
                page_width, page_height = width * 72 / 200, height * 72 / 200
                rect = fitz.Rect(0, 0, page_width, page_height)
            page = result.new_page(width=page_width, height=page_height)
            page.insert_image(rect, filename=path)
        output_parent = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(output_parent, exist_ok=True)
        descriptor, temporary_output = tempfile.mkstemp(prefix=".songbook-export-", suffix=".pdf", dir=output_parent)
        os.close(descriptor)
        result.save(temporary_output, garbage=3, deflate=True)
    finally:
        result.close()
    try:
        with fitz.open(temporary_output) as verification:
            if verification.page_count != len(paths):
                raise RuntimeError(f"Expected {len(paths)} pages, exported {verification.page_count}")
            verified_count = verification.page_count
        os.replace(temporary_output, output_path)
        return verified_count
    finally:
        if temporary_output and os.path.exists(temporary_output):
            os.unlink(temporary_output)
