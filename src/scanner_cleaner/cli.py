"""Small headless runner used for batch processing and smoke tests."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
import tempfile

import cv2

from scanner_cleaner.config.presets import PRESETS
from scanner_cleaner.core.compute import active_backend, configure_backend, page_worker_count
from scanner_cleaner.core.page_layout import PAPER_SIZES_MM, PageInfo, describe_layout, layout_book
from scanner_cleaner.core.pipeline import process_page
from scanner_cleaner.io.image_io import read_gray, write_png
from scanner_cleaner.io.pdf_io import assemble_pdf, discover_images, extract_pdf


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clean scanned pages and export one PDF.")
    parser.add_argument("input", help="Input PDF, image, or folder of images")
    parser.add_argument("-o", "--output", help="Output PDF path (defaults beside input)")
    parser.add_argument("--dpi", type=int, default=250, help="PDF render DPI and paper-canvas DPI (default: 250)")
    parser.add_argument("--preset", choices=PRESETS, default="Songbook / Tables")
    parser.add_argument("--page-size", choices=("A4", "Letter", "Original", "Auto (max)"), default="A4")
    parser.add_argument("--keep-blank-pages", action="store_true", help="Do not drop pages that are >= 96%% empty")
    parser.add_argument("--backend", choices=("auto", "opencl", "cuda", "cpu"), default="auto")
    parser.add_argument("--workers", type=int, default=0, help="Page workers (0 = automatic)")
    return parser


def run_cli(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source = os.path.abspath(args.input)
    output = os.path.abspath(args.output) if args.output else os.path.join(
        os.path.dirname(source), os.path.splitext(os.path.basename(source.rstrip(os.sep)))[0] + "_cleaned.pdf")
    if args.workers < 0:
        raise ValueError("--workers must be 0 (automatic) or a positive integer")
    settings = replace(PRESETS[args.preset], compute_backend=args.backend, max_workers=args.workers,
                       remove_blank_pages=not args.keep_blank_pages)
    with tempfile.TemporaryDirectory(prefix="songbook-cli-") as temporary:
        if source.lower().endswith(".pdf"):
            inputs = extract_pdf(source, os.path.join(temporary, "source"), args.dpi)
        else:
            inputs = discover_images([source])
        if not inputs:
            raise ValueError("No supported image pages found")
        compute = configure_backend(settings.compute_backend)
        workers = page_worker_count(settings.max_workers, len(inputs), compute.backend)
        cv2.setNumThreads(1 if workers > 1 else 0)
        print(f"Selected: {compute.label}; page workers: {workers}")
        if compute.note:
            print(f"Note: {compute.note}")
        output_dir = os.path.join(temporary, "cleaned")
        os.makedirs(output_dir, exist_ok=True)
        final_encoding = args.page_size not in PAPER_SIZES_MM

        def process_one(item: tuple[int, str]) -> tuple[str, PageInfo]:
            index, path = item
            page = process_page(read_gray(path), settings)
            target = os.path.join(output_dir, f"page-{index:05d}.png")
            write_png(target, page.image, compact=final_encoding)
            return target, page.info

        cleaned, infos = [], []
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="scan-page-cli") as executor:
            for index, (target, info) in enumerate(executor.map(process_one, enumerate(inputs, start=1)), start=1):
                cleaned.append(target)
                infos.append(info)
                print(f"Processed page {index}/{len(inputs)}")
        backend, device = active_backend()
        print(f"Active: {device} ({backend})" if backend != "CPU" else "Active: CPU")
        final_pages, layout = layout_book(cleaned, infos, os.path.join(temporary, "final"), args.page_size,
                                          args.dpi, settings.remove_blank_pages, settings.blank_page_max_coverage,
                                          workers)
        print(f"Layout: {describe_layout(layout, args.page_size)}")
        count = assemble_pdf(final_pages, output, args.page_size)
    print(f"Exported {count} verified pages to {output}")
    return 0
