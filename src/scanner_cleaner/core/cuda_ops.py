"""NVIDIA CUDA operations on GPU-resident CuPy arrays (optional dependency).

Every function mirrors an OpenCV CPU routine bit-for-bit, so a page can stay on
the GPU for the whole pipeline. This module must import cleanly without CuPy.
"""
from __future__ import annotations

import threading
from typing import Any

import numpy as np

from . import cuda_kernels
from .resize_tables import area_taps, linear_taps

try:  # CuPy is optional (``uv sync --extra cuda``).
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndimage
    _IMPORT_ERROR = ""
except Exception as error:  # noqa: BLE001 - any import/DLL failure means "unavailable"
    cp = None
    cp_ndimage = None
    _IMPORT_ERROR = f"{type(error).__name__}: {error}"

PROFILE_THREADS_PER_BLOCK = 256  # Threads cooperating on one (row, angle) projection sum.
BLOCK_2D = (32, 8)  # Thread block for per-pixel 2D kernels.
_INT32_MAX = np.iinfo(np.int32).max
_thread_state = threading.local()


def import_error() -> str:
    """Return why CuPy could not be imported, or an empty string."""
    return _IMPORT_ERROR


def error_types() -> tuple[type[BaseException], ...]:
    """Exceptions that indicate a CUDA driver/runtime/compiler failure."""
    types: list[type[BaseException]] = [RuntimeError, MemoryError, OSError]
    if cp is not None:
        types += [cp.cuda.runtime.CUDARuntimeError, cp.cuda.driver.CUDADriverError,
                  cp.cuda.compiler.CompileException]
    return tuple(types)


def device_info() -> tuple[int, str]:
    """Return (device count, first device name) or (0, "") when CUDA is unusable."""
    if cp is None:
        return 0, ""
    count = int(cp.cuda.runtime.getDeviceCount())
    if count < 1:
        return 0, ""
    name = cp.cuda.runtime.getDeviceProperties(0)["name"]
    return count, name.decode(errors="replace") if isinstance(name, bytes) else str(name)


def is_device_array(value: Any) -> bool:
    """Return whether ``value`` is a CuPy (GPU) array."""
    return cp is not None and isinstance(value, cp.ndarray)


def thread_stream() -> Any:
    """Return this thread's non-blocking CUDA stream so page workers overlap on the GPU."""
    stream = getattr(_thread_state, "stream", None)
    if stream is None:
        stream = _thread_state.stream = cp.cuda.Stream(non_blocking=True)
    return stream


def _grid(width: int, height: int) -> tuple[int, int]:
    return (width + BLOCK_2D[0] - 1) // BLOCK_2D[0], (height + BLOCK_2D[1] - 1) // BLOCK_2D[1]


def projection_row_counts(binary: np.ndarray, inverse_matrices: np.ndarray,
                          left: int, right: int) -> np.ndarray:
    """Per-angle row ink counts in columns [left, right) after nearest rotation; (angles, height)."""
    height, width = binary.shape
    angles = len(inverse_matrices)
    source = cp.asarray(np.ascontiguousarray(binary))
    matrices = cp.asarray(np.ascontiguousarray(inverse_matrices, dtype=np.float64).reshape(angles, 6))
    counts = cp.zeros((angles, height), dtype=cp.int32)
    cuda_kernels.get("row_profile")((height, angles), (PROFILE_THREADS_PER_BLOCK,),
                                    (source, matrices, counts, np.int32(width), np.int32(height),
                                     np.int32(left), np.int32(right)))
    return cp.asnumpy(counts)


def warp_affine_cubic(image: Any, matrix: np.ndarray, border: int) -> Any:
    """cv2.warpAffine(INTER_CUBIC, BORDER_CONSTANT) of a GPU uint8 image, same size."""
    import cv2  # Host-side matrix inversion uses OpenCV's own double-precision routine.
    height, width = image.shape
    inverse = cp.asarray(cv2.invertAffineTransform(matrix).astype(np.float32).ravel())
    output = cp.empty_like(image)
    cuda_kernels.get("warp_cubic")(_grid(width, height), BLOCK_2D,
                                   (cp.ascontiguousarray(image), output, inverse,
                                    np.int32(width), np.int32(height), np.int32(border)))
    return output


def resize_area(image: Any, size: tuple[int, int], inv_scale: tuple[float, float]) -> Any:
    """cv2.resize INTER_AREA (downscale) of a GPU uint8 image to ``size`` = (width, height)."""
    height, width = image.shape
    target_width, target_height = size
    xs, xi, xa = (cp.asarray(t) for t in area_taps(width, target_width, inv_scale[0]))
    ys, yi, ya = (cp.asarray(t) for t in area_taps(height, target_height, inv_scale[1]))
    output = cp.empty((target_height, target_width), cp.uint8)
    cuda_kernels.get("resize_area")(_grid(target_width, target_height), BLOCK_2D,
                                    (cp.ascontiguousarray(image), output, np.int32(width),
                                     np.int32(target_width), np.int32(target_height),
                                     xs, xi, xa, ys, yi, ya))
    return output


def resize_linear(image: Any, size: tuple[int, int]) -> Any:
    """cv2.resize INTER_LINEAR of a GPU uint8 image to ``size`` = (width, height)."""
    height, width = image.shape
    target_width, target_height = size
    xo, xa0, xa1 = (cp.asarray(t) for t in linear_taps(width, target_width, True))
    yo, yb0, yb1 = (cp.asarray(t) for t in linear_taps(height, target_height, False))
    output = cp.empty((target_height, target_width), cp.uint8)
    cuda_kernels.get("resize_linear")(_grid(target_width, target_height), BLOCK_2D,
                                      (cp.ascontiguousarray(image), output, np.int32(width), np.int32(height),
                                       np.int32(target_width), np.int32(target_height),
                                       xo, xa0, xa1, yo, yb0, yb1))
    return output


def connected_components(mask: Any) -> tuple[int, Any, np.ndarray]:
    """8-connected labelling of a GPU mask; returns (count, GPU int32 labels, host stats).

    Stats use OpenCV's layout [left, top, width, height, area] and include label 0
    (background). Label numbering may differ from OpenCV, but each component and
    its stats are identical, which is all the cleanup stages depend on.
    """
    labels, foreground = cp_ndimage.label(mask, structure=cp.ones((3, 3), cp.int32))
    labels = labels.astype(cp.int32, copy=False)
    count = int(foreground) + 1
    height, width = mask.shape
    left = cp.full(count, _INT32_MAX, cp.int32)
    top = cp.full(count, _INT32_MAX, cp.int32)
    right = cp.full(count, -1, cp.int32)
    bottom = cp.full(count, -1, cp.int32)
    area = cp.zeros(count, cp.int32)
    segments = (width + cuda_kernels.STATS_SEGMENT - 1) // cuda_kernels.STATS_SEGMENT
    cuda_kernels.get("label_stats")(_grid(segments, height), BLOCK_2D,
                                    (labels, np.int32(width), np.int32(height), left, top, right, bottom, area))
    background = labels == 0
    rows, columns = cp.flatnonzero(background.any(axis=1)), cp.flatnonzero(background.any(axis=0))
    if rows.size:
        left[0], right[0] = columns[0], columns[-1]
        top[0], bottom[0] = rows[0], rows[-1]
        area[0] = cp.count_nonzero(background)
    else:
        left[0] = top[0] = 0
        right[0] = bottom[0] = -1
    stats = cp.stack([left, top, right - left + 1, bottom - top + 1, area], axis=1)
    return count, labels, cp.asnumpy(stats)


def dilate(mask: Any, footprint: np.ndarray) -> Any:
    """Binary dilation of a GPU uint8 mask, matching cv2.dilate's default border."""
    return cp_ndimage.grey_dilation(mask, footprint=cp.asarray(footprint > 0), mode="constant", cval=0)


def divide_and_stretch(image: Any, background: Any, low_cut: int, high_cut: int) -> Any:
    """cv2.divide(image, background, scale=255) then the float32 contrast stretch, on GPU."""
    source = image.astype(cp.float32)
    divisor = background.astype(cp.float32)
    normalized = cp.clip(cp.rint(source * cp.float32(255.0) / divisor), 0, 255).astype(cp.uint8)
    stretched = (normalized.astype(cp.float32) - cp.float32(low_cut)) * cp.float32(255.0 / max(1, high_cut - low_cut))
    return cp.clip(stretched, 0, 255).astype(cp.uint8)


def self_test() -> None:
    """Compile and run the CUDA kernels on tiny inputs; raise on any failure."""
    binary = np.zeros((32, 32), np.uint8)
    binary[10, 4:28] = 255
    counts = projection_row_counts(binary, np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]), 0, 32)
    if int(counts[0, 10]) != 24 or int(counts.sum()) != 24:
        raise RuntimeError("CUDA projection self-test produced wrong counts")
    device = cp.asarray(binary)
    count, _labels, stats = connected_components(device > 0)
    if count != 2 or stats[1].tolist() != [4, 10, 24, 1, 24]:
        raise RuntimeError("CUDA labelling self-test produced wrong components")
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    if not bool(cp.array_equal(warp_affine_cubic(device, identity, 255), device)):
        raise RuntimeError("CUDA warp self-test produced wrong output")
    cp.cuda.Stream.null.synchronize()
