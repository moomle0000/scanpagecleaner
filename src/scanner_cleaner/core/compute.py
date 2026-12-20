"""Compute backend detection, selection, and safe GPU-to-CPU fallback."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import threading
from typing import Callable, TypeVar

import cv2

from . import cuda_ops

logger = logging.getLogger(__name__)
T = TypeVar("T")
_lock = threading.RLock()
_active_backend = "cpu"
_active_device = "CPU"
_opencl_detected_device = ""
_gpu_operation_succeeded = False
CUDA_INSTALL_HINT = "install NVIDIA support with: uv sync --extra cuda"
DEFAULT_PAGE_WORKERS = 4  # Automatic page-level parallelism cap (measured sweet spot).


@dataclass(frozen=True)
class ComputeInfo:
    """Detected hardware and selected runtime backend."""
    backend: str
    device: str
    opencl_available: bool
    cuda_device_count: int
    note: str = ""
    cuda_device: str = ""
    cuda_unavailable_reason: str = ""

    @property
    def label(self) -> str:
        """Return a concise user-facing label for the active path."""
        return f"{self.device} ({self.backend})" if self.backend != "CPU" else self.device


def _detect_cuda() -> tuple[int, str, str]:
    """Return (device count, device name, reason unavailable) for CuPy CUDA."""
    if cuda_ops.cp is None:
        return 0, "", f"CuPy is not installed ({cuda_ops.import_error()}); {CUDA_INSTALL_HINT}"
    try:
        count, name = cuda_ops.device_info()
    except cuda_ops.error_types() as error:
        return 0, "", f"NVIDIA driver/CUDA runtime error: {error}"
    return (count, name, "") if count else (0, "", "No CUDA-capable NVIDIA GPU detected")


def detect_hardware() -> ComputeInfo:
    """Report OpenCL and CUDA devices without requiring either backend."""
    global _opencl_detected_device
    opencl_available = False
    device_name = ""
    try:
        opencl_available = bool(cv2.ocl.haveOpenCL())
        if opencl_available:
            cv2.ocl.setUseOpenCL(True)
            opencl_available = bool(cv2.ocl.useOpenCL())
            if opencl_available:
                device = cv2.ocl.Device_getDefault()
                device_name = f"{device.vendorName()} {device.name()}".strip()
                _opencl_detected_device = device_name
    except (cv2.error, AttributeError, RuntimeError) as error:
        logger.info("OpenCL detection failed: %s", error)
        opencl_available = False
        _opencl_detected_device = ""

    cuda_count, cuda_name, cuda_reason = _detect_cuda()
    notes = [f"OpenCL device detected: {device_name}" if opencl_available else "",
             f"CUDA device detected: {cuda_name}" if cuda_count else cuda_reason]
    return ComputeInfo("CPU", "CPU", opencl_available, cuda_count,
                       "; ".join(note for note in notes if note), cuda_name, cuda_reason)


def _validate_cuda() -> str:
    """Compile and run the CUDA kernels once; return an error message or ""."""
    try:
        cuda_ops.self_test()
    except cuda_ops.error_types() as error:
        return f"CUDA self-test failed: {error}"
    return ""


def configure_backend(requested: str) -> ComputeInfo:
    """Select a runtime backend; auto prefers a validated NVIDIA CUDA GPU, else CPU."""
    global _active_backend, _active_device, _gpu_operation_succeeded
    hardware = detect_hardware()
    note = ""
    selected = "CPU"
    device_label = "CPU"

    if requested in {"cuda", "auto"} and hardware.cuda_device_count:
        failure = _validate_cuda()
        if failure:
            note = f"{failure}; using CPU fallback"
        else:
            selected, device_label = "CUDA", hardware.cuda_device
    elif requested == "cuda":
        note = f"CUDA unavailable ({hardware.cuda_unavailable_reason}); using CPU fallback"
    # Full-pipeline OpenCL was measured slower than CPU workers, so auto never picks it.
    if requested == "opencl" and hardware.opencl_available:
        selected, device_label = "OpenCL", _opencl_detected_device
    elif requested == "opencl":
        note = "OpenCL unavailable; using CPU fallback"

    with _lock:
        _active_backend, _active_device = selected, device_label
        _gpu_operation_succeeded = False
        try:
            cv2.ocl.setUseOpenCL(selected == "OpenCL")
            if selected == "OpenCL" and not cv2.ocl.useOpenCL():
                raise RuntimeError("OpenCL initialization did not activate")
        except (cv2.error, AttributeError, RuntimeError) as error:
            logger.warning("Could not initialize OpenCL; falling back to CPU: %s", error)
            _active_backend, _active_device = "CPU", "CPU"
            note = f"OpenCL initialization failed; using CPU fallback ({error})"
            selected, device_label = "CPU", "CPU"

    logger.info("Selected compute backend: %s", device_label if selected == "CPU" else f"{device_label} ({selected})")
    return ComputeInfo(selected, device_label, hardware.opencl_available,
                       hardware.cuda_device_count, note, hardware.cuda_device)


def page_worker_count(requested: int, page_count: int, backend: str) -> int:
    """Choose bounded page-level workers for ``backend`` (``requested`` 0 = automatic).

    CUDA pages overlap CPU labelling with GPU kernels, so CUDA keeps multiple
    workers. OpenCV's OpenCL queue and fallback toggle are process-global, so
    OpenCL stays single-threaded to avoid driver contention.
    """
    if backend == "OpenCL":
        return 1
    cpu_limit = max(1, os.cpu_count() or 1)
    workers = min(requested, cpu_limit) if requested else min(DEFAULT_PAGE_WORKERS, cpu_limit)
    return max(1, min(workers, page_count))


def opencl_enabled() -> bool:
    """Return whether this process currently uses OpenCL operations."""
    return _active_backend == "OpenCL" and cv2.ocl.useOpenCL()


def cuda_enabled() -> bool:
    """Return whether this process currently routes supported operations to CUDA."""
    return _active_backend == "CUDA"


def active_backend() -> tuple[str, str]:
    """Return the backend/device whose GPU operations have actually run."""
    with _lock:
        if _active_backend in {"OpenCL", "CUDA"} and not _gpu_operation_succeeded:
            return "CPU", "CPU"
        return _active_backend, _active_device


def _run_gpu_or_cpu(backend: str, enabled: bool, errors: tuple[type[BaseException], ...],
                    operation: Callable[[], T], fallback: Callable[[], T]) -> T:
    """Run a GPU operation; on driver/runtime failure disable the backend and use CPU."""
    global _active_backend, _active_device, _gpu_operation_succeeded
    if not enabled:
        return fallback()
    try:
        result = operation()
        with _lock:
            _gpu_operation_succeeded = True
        return result
    except errors as error:
        if isinstance(error, InterruptedError):  # Cancellation, not a GPU failure.
            raise
        logger.warning("%s operation failed; retrying on CPU: %s", backend, error)
        with _lock:
            _active_backend, _active_device = "CPU", "CPU"
            _gpu_operation_succeeded = False
            try:
                cv2.ocl.setUseOpenCL(False)
            except (cv2.error, AttributeError):
                pass
        return fallback()


def run_opencl_or_cpu(operation: Callable[[], T], fallback: Callable[[], T]) -> T:
    """Run an OpenCL operation and retry the untouched CPU implementation on driver errors."""
    return _run_gpu_or_cpu("OpenCL", opencl_enabled(), (cv2.error, RuntimeError, MemoryError),
                           operation, fallback)


def run_cuda_or_cpu(operation: Callable[[], T], fallback: Callable[[], T]) -> T:
    """Run a CUDA operation and retry the untouched CPU implementation on CUDA errors."""
    return _run_gpu_or_cpu("CUDA", cuda_enabled(), cuda_ops.error_types(), operation, fallback)
