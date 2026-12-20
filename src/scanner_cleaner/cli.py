"""Small headless runner used for batch processing and smoke tests."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
import tempfile

import cv2

from scanner_cleaner.config.presets import PRESETS
from scanner_cleaner.core.compute import active_backend, configure_backend
from scanner_cleaner.core.pipeline import process_page
from scanner_cleaner.io.image_io import read_gray, write_png
from scanner_cleaner.io.pdf_io import assemble_pdf, discover_images, extract_pdf


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clean scanned pages and export one PDF.")
    parser.add_argument("input", help="Input PDF, image, or folder of images")
    parser.add_argument("-o", "--output", help="Output PDF path (defaults beside input)")
    parser.add_argument("--dpi", type=int, default=250, help="PDF render DPI (default: 250)")
    parser.add_argument("--preset", choices=PRESETS, default="Songbook / Tables")
    parser.add_argument("--page-size", choices=("Original", "Auto (max)", "A4", "Letter"), default="Original")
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
    settings = replace(PRESETS[args.preset], compute_backend=args.backend, max_workers=args.workers)
    with tempfile.TemporaryDirectory(prefix="songbook-cli-") as temporary:
        if source.lower().endswith(".pdf"):
            inputs = extract_pdf(source, os.path.join(temporary, "source"), args.dpi)
        else:
            inputs = discover_images([source])
        if not inputs:
            raise ValueError("No supported image pages found")
        compute = configure_backend(settings.compute_backend)
        cpu_limit = max(1, os.cpu_count() or 1)
        workers = min(settings.max_workers, cpu_limit) if settings.max_workers else min(4, cpu_limit)
        workers = min(workers, len(inputs))
        if compute.backend in {"OpenCL", "CUDA"}:
            workers = 1
        cv2.setNumThreads(1 if workers > 1 else 0)
        print(f"Selected: {compute.label}; page workers: {workers}")
        cleaned = []
        output_dir = os.path.join(temporary, "cleaned")
        os.makedirs(output_dir, exist_ok=True)

        def process_one(item: tuple[int, str]) -> str:
            index, path = item
            page, _angle = process_page(read_gray(path), settings)
            target = os.path.join(temporary, "cleaned", f"page-{index:05d}.png")
            write_png(target, page)
            return target

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="scan-page-cli") as executor:
            for index, target in enumerate(executor.map(process_one, enumerate(inputs, start=1)), start=1):
                cleaned.append(target)
                print(f"Processed page {index}/{len(inputs)}")
        backend, device = active_backend()
        print(f"Active: {device} ({backend})" if backend != "CPU" else "Active: CPU")
        count = assemble_pdf(cleaned, output, args.page_size)
    print(f"Exported {count} verified pages to {output}")
    return 0
