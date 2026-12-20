"""Ordered processing pipeline with cancellation and stage callbacks.

With the CUDA backend active, a page is uploaded once, every stage runs on the
GPU (on the calling thread's own CUDA stream), and the result is downloaded
once. Any CUDA failure reprocesses that page on the CPU.
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

import numpy as np

from scanner_cleaner.config.settings import PipelineSettings
from . import arrays, cuda_ops
from .background import denoise_gently, normalize_background, sharpen_ink
from .blemish_removal import adaptive_sauvola, remove_specks
from .compute import cuda_enabled, run_cuda_or_cpu
from .crop import content_box
from .deskew import deskew
from .edge_removal import remove_scanner_edges
from .page_layout import PageInfo, content_coverage

STEP_NAMES = ["Deskew", "Scanner Edge & Streak Removal (Pass 1)",
              "Background Normalization & Shadow Removal", "Scanner Edge & Streak Removal (Pass 2)",
              "Smart Dust, Dots & Blemish Removal", "Safe Content Crop & Uniform Canvas Centering"]


class PageResult(NamedTuple):
    """A processed page plus the measurements the book layout needs."""
    image: np.ndarray
    angle: float
    info: PageInfo


def process_page(image: np.ndarray, settings: PipelineSettings,
                 on_step: Callable[[str, str], None] | None = None,
                 cancelled: Callable[[], bool] | None = None) -> PageResult:
    """Run enabled stages in order; callbacks receive stage name and Pending/Running/Done/Skipped."""
    if cuda_enabled():
        return run_cuda_or_cpu(lambda: _process_on_gpu(image, settings, on_step, cancelled),
                               lambda: _run_stages(image, settings, on_step, cancelled))
    return _run_stages(image, settings, on_step, cancelled)


def _process_on_gpu(image: np.ndarray, settings: PipelineSettings,
                    on_step: Callable[[str, str], None] | None,
                    cancelled: Callable[[], bool] | None) -> PageResult:
    """Upload once, run every stage on the GPU, and download the finished page."""
    stream = cuda_ops.thread_stream()
    with stream:
        page = _run_stages(cuda_ops.cp.asarray(image), settings, on_step, cancelled)
        host = arrays.to_host(page.image)
    stream.synchronize()
    return page._replace(image=host)


def _run_stages(image: Any, settings: PipelineSettings,
                on_step: Callable[[str, str], None] | None,
                cancelled: Callable[[], bool] | None) -> PageResult:
    """Apply the enabled stages to a NumPy or CuPy page."""
    result, angle = image, 0.0
    box = (0, 0, image.shape[1], image.shape[0])

    def set_result(value: Any) -> None:
        nonlocal result
        result = value

    def run(name: str, enabled: bool, operation: Callable[[], None]) -> None:
        if cancelled and cancelled():
            raise InterruptedError("Processing cancelled")
        if on_step:
            on_step(name, "Running" if enabled else "Skipped")
        if enabled:
            operation()
            if on_step:
                on_step(name, "Done")

    def do_deskew() -> None:
        nonlocal result, angle
        result, angle = deskew(result, settings.max_angle)

    run(STEP_NAMES[0], settings.deskew, do_deskew)
    run(STEP_NAMES[1], settings.scanner_pass1,
        lambda: set_result(remove_scanner_edges(result, 235, settings.edge_zone_x, settings.edge_zone_y)))
    run(STEP_NAMES[2], settings.background,
        lambda: set_result(normalize_background(result, settings.low_cut, settings.high_cut)))
    run(STEP_NAMES[3], settings.scanner_pass2,
        lambda: set_result(remove_scanner_edges(result, 225, settings.edge_zone_x, settings.edge_zone_y)))

    def clean_blemishes() -> None:
        nonlocal result
        result = remove_specks(result, settings.speck_sensitivity)
        if settings.denoise:
            result = denoise_gently(result)
        if settings.sharpen:
            result = sharpen_ink(result)
        if settings.sauvola:
            result = adaptive_sauvola(result)

    run(STEP_NAMES[4], settings.dust, clean_blemishes)

    def crop() -> None:
        nonlocal result, box
        source = result
        box = content_box(source, settings.padding)
        result = source[box[1]:box[3], box[0]:box[2]]

    run(STEP_NAMES[5], settings.crop, crop)
    source_size = (image.shape[1], image.shape[0])  # Deskew keeps the page size.
    info = PageInfo(source_size, box, content_coverage(result, source_size))
    return PageResult(result, angle, info)
