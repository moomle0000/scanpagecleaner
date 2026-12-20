"""Compute backend detection, selection, and safe OpenCL fallback."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
from typing import Callable, TypeVar

import cv2

logger = logging.getLogger(__name__)
T = TypeVar("T")
_lock = threading.RLock()
_active_backend = "cpu"
_active_device = "CPU"
_opencl_detected_device = ""
_opencl_operation_succeeded = False


@dataclass(frozen=True)
class ComputeInfo:
    """Detected hardware and selected runtime backend."""
    backend: str
    device: str
    opencl_available: bool
    cuda_device_count: int
    note: str = ""

    @property
    def label(self) -> str:
        """Return a concise user-facing label for the active path."""
        return f"{self.device} ({self.backend})" if self.backend != "CPU" else self.device


def detect_hardware() -> ComputeInfo:
    """Report OpenCL and optional CUDA devices without requiring either backend."""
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

    try:
        cuda_count = int(cv2.cuda.getCudaEnabledDeviceCount())
    except (cv2.error, AttributeError, RuntimeError):
        cuda_count = 0
    return ComputeInfo("CPU", "CPU", opencl_available, cuda_count,
                       f"OpenCL device detected: {device_name}" if opencl_available else "")


def configure_backend(requested: str) -> ComputeInfo:
    """Select a runtime backend; auto follows measured CPU-first performance."""
    global _active_backend, _active_device, _opencl_operation_succeeded
    hardware = detect_hardware()
    note = ""
    selected = "CPU"
    device_label = "CPU"

    # The full-pipeline benchmark favors CPU page parallelism; OpenCL remains
    # selectable for pixel-heavy stages and is not forced by auto.
    if requested == "opencl" and hardware.opencl_available:
        selected, device_label = "OpenCL", _opencl_detected_device
    elif requested == "opencl":
        note = "OpenCL unavailable; using CPU fallback"
    elif requested == "cuda":
        if hardware.cuda_device_count:
            # No CUDA kernels are enabled in this standard opencv-python build;
            # never label CPU work as GPU work.
            note = "CUDA device detected, but no validated CUDA pipeline kernels are available; using CPU"
        else:
            note = "CUDA unavailable; using CPU fallback"

    with _lock:
        _active_backend, _active_device = selected, device_label
        _opencl_operation_succeeded = False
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
                       hardware.cuda_device_count, note)


def opencl_enabled() -> bool:
    """Return whether this process currently uses OpenCL operations."""
    return _active_backend == "OpenCL" and cv2.ocl.useOpenCL()


def active_backend() -> tuple[str, str]:
    """Return the backend/device currently active after any runtime fallback."""
    with _lock:
        if _active_backend == "OpenCL" and not _opencl_operation_succeeded:
            return "CPU", "CPU"
        return _active_backend, _active_device


def run_opencl_or_cpu(operation: Callable[[], T], fallback: Callable[[], T]) -> T:
    """Run an OpenCL operation and retry the untouched CPU implementation on driver errors."""
    global _active_backend, _active_device, _opencl_operation_succeeded
    if not opencl_enabled():
        return fallback()
    try:
        result = operation()
        with _lock:
            _opencl_operation_succeeded = True
        return result
    except (cv2.error, RuntimeError, MemoryError) as error:
        logger.warning("OpenCL operation failed; retrying on CPU: %s", error)
        with _lock:
            _active_backend, _active_device = "CPU", "CPU"
            _opencl_operation_succeeded = False
            try:
                cv2.ocl.setUseOpenCL(False)
            except (cv2.error, AttributeError):
                pass
        return fallback()
