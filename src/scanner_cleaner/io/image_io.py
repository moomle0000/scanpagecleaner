"""Unicode-safe grayscale image reading and writing."""
from pathlib import Path

import cv2
import numpy as np


def read_gray(path: str | Path) -> np.ndarray:
    """Decode an image in grayscale without relying on Windows ANSI paths."""
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def write_png(path: str | Path, image: np.ndarray) -> None:
    """Encode and write a PNG using Unicode-safe filesystem handling."""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Could not encode PNG: {path}")
    encoded.tofile(path)
