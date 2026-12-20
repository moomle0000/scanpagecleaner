"""Validated processing settings and JSON persistence."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal


@dataclass
class PipelineSettings:
    """Tunable controls for the grayscale cleanup pipeline."""
    preset: str = "Songbook / Tables"
    deskew: bool = True
    scanner_pass1: bool = True
    background: bool = True
    scanner_pass2: bool = True
    dust: bool = True
    crop: bool = True
    denoise: bool = False
    sharpen: bool = False
    sauvola: bool = False
    max_angle: float = 4.0  # Maximum detected skew in degrees.
    low_cut: int = 65  # Lower contrast stretch endpoint.
    high_cut: int = 225  # Upper contrast stretch endpoint.
    speck_sensitivity: int = 6  # Connected-component area threshold; 0 disables cleanup.
    padding: int = 35  # Safety margin around detected content, in source pixels.
    edge_zone_x: float = 0.14  # Side region eligible for detached scanner-bar cleanup.
    edge_zone_y: float = 0.035  # Top/bottom region eligible for streak cleanup.
    remove_blank_pages: bool = True  # Leave out pages that are essentially empty.
    blank_page_max_coverage: float = 0.04  # Blank = content blocks cover < 4% of the page (>= 96% empty).
    compute_backend: Literal["auto", "opencl", "cuda", "cpu"] = "auto"
    max_workers: int = 0  # 0 selects a conservative worker count from available CPU cores.

    def __post_init__(self) -> None:
        """Reject invalid compute selections and worker counts."""
        if self.compute_backend not in {"auto", "opencl", "cuda", "cpu"}:
            raise ValueError(f"Unsupported compute backend: {self.compute_backend}")
        if self.max_workers < 0:
            raise ValueError("max_workers must be 0 (automatic) or a positive integer")
        if not 0.0 <= self.blank_page_max_coverage < 1.0:
            raise ValueError("blank_page_max_coverage must be in [0, 1)")

    def to_dict(self) -> dict:
        return asdict(self)


def save_settings(settings: PipelineSettings, path: str | Path) -> None:
    """Save settings as UTF-8 JSON."""
    Path(path).write_text(json.dumps(settings.to_dict(), indent=2), encoding="utf-8")


def load_settings(path: str | Path) -> PipelineSettings:
    """Load known fields from JSON, ignoring fields from newer app versions."""
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    allowed = {field.name for field in fields(PipelineSettings)}
    return PipelineSettings(**{key: value for key, value in values.items() if key in allowed})
