"""Ordered processing pipeline with cancellation and stage callbacks."""
from __future__ import annotations

from typing import Callable

import numpy as np

from scanner_cleaner.config.settings import PipelineSettings
from .background import denoise_gently, normalize_background, sharpen_ink
from .blemish_removal import adaptive_sauvola, remove_specks
from .crop import crop_to_content
from .deskew import deskew
from .edge_removal import remove_scanner_edges

STEP_NAMES = ["Deskew", "Scanner Edge & Streak Removal (Pass 1)",
              "Background Normalization & Shadow Removal", "Scanner Edge & Streak Removal (Pass 2)",
              "Smart Dust, Dots & Blemish Removal", "Safe Content Crop & Uniform Canvas Centering"]


def process_page(image: np.ndarray, settings: PipelineSettings,
                 on_step: Callable[[str, str], None] | None = None,
                 cancelled: Callable[[], bool] | None = None) -> tuple[np.ndarray, float]:
    """Run enabled stages in order; callbacks receive stage name and Pending/Running/Done/Skipped."""
    result, angle = image, 0.0
    def set_result(value: np.ndarray) -> None:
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

    def do_deskew():
        nonlocal result, angle
        result, angle = deskew(result, settings.max_angle)

    run(STEP_NAMES[0], settings.deskew, do_deskew)
    run(STEP_NAMES[1], settings.scanner_pass1,
        lambda: set_result(remove_scanner_edges(result, 235, settings.edge_zone_x, settings.edge_zone_y)))
    run(STEP_NAMES[2], settings.background,
        lambda: set_result(normalize_background(result, settings.low_cut, settings.high_cut)))
    run(STEP_NAMES[3], settings.scanner_pass2,
        lambda: set_result(remove_scanner_edges(result, 225, settings.edge_zone_x, settings.edge_zone_y)))

    def clean_blemishes():
        nonlocal result
        result = remove_specks(result, settings.speck_sensitivity)
        if settings.denoise:
            result = denoise_gently(result)
        if settings.sharpen:
            result = sharpen_ink(result)
        if settings.sauvola:
            result = adaptive_sauvola(result)

    run(STEP_NAMES[4], settings.dust, clean_blemishes)
    run(STEP_NAMES[5], settings.crop,
        lambda: set_result(crop_to_content(result, settings.padding)))
    return result, angle
