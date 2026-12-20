"""Unicode-safe grayscale image reading and writing."""
from pathlib import Path

import cv2
import numpy as np

# Final pages are embedded into the PDF as-is, so their PNG encoding sets the PDF
# size. Cleaned scans (mostly white) compress best with zlib level 6 and no PNG
# row filter: ~13% smaller than OpenCV's default at ~4x its (parallel) encode time.
COMPACT_PNG_LEVEL = 6
_COMPACT_PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, COMPACT_PNG_LEVEL]
if hasattr(cv2, "IMWRITE_PNG_FILTER") and hasattr(cv2, "IMWRITE_PNG_FILTER_NONE"):
    _COMPACT_PNG_PARAMS += [cv2.IMWRITE_PNG_FILTER, cv2.IMWRITE_PNG_FILTER_NONE]


def read_gray(path: str | Path) -> np.ndarray:
    """Decode an image in grayscale without relying on Windows ANSI paths."""
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def write_png(path: str | Path, image: np.ndarray, compact: bool = False) -> None:
    """Encode and write a PNG using Unicode-safe filesystem handling.

    ``compact`` trades encode time for a smaller file; use it for final pages
    that are embedded into the output PDF.
    """
    ok, encoded = cv2.imencode(".png", image, _COMPACT_PNG_PARAMS if compact else [])
    if not ok:
        raise OSError(f"Could not encode PNG: {path}")
    encoded.tofile(path)
