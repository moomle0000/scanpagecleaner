"""Headless checks for optional compute selection and CPU fallback."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scanner_cleaner.config.settings import PipelineSettings, load_settings, save_settings
from scanner_cleaner.core import compute
from scanner_cleaner.core.background import normalize_background
from scanner_cleaner.core.pipeline import process_page


def _synthetic_page() -> np.ndarray:
    """Small skewed table page with an inverted header, scanner bar, and dust."""
    rng = np.random.default_rng(7)
    page = np.full((900, 700), 236, np.uint8)
    page[60:110, 50:650] = 25
    cv2.putText(page, "HEADER", (200, 98), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 250, 3)
    for y in range(150, 820, 40):
        cv2.line(page, (50, y), (650, y), 30, 2)
        cv2.putText(page, "row text 123", (70, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 40, 2)
    page[:, :10] = 60
    page[rng.integers(0, 900, 80), rng.integers(0, 700, 80)] = 90
    matrix = cv2.getRotationMatrix2D((350, 450), 1.4, 1.0)
    page = cv2.warpAffine(page, matrix, (700, 900), flags=cv2.INTER_CUBIC, borderValue=236)
    return np.clip(page + rng.normal(0, 3, page.shape), 0, 255).astype(np.uint8)


class ComputeTests(unittest.TestCase):
    def tearDown(self) -> None:
        compute.configure_backend("cpu")

    def test_settings_compute_values_round_trip(self) -> None:
        settings = PipelineSettings(compute_backend="opencl", max_workers=3)
        with self.subTest("JSON compatibility"):
            import tempfile
            from pathlib import Path

            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "settings.json"
                save_settings(settings, path)
                loaded = load_settings(path)
        self.assertEqual(loaded.compute_backend, "opencl")
        self.assertEqual(loaded.max_workers, 3)

    def test_invalid_backend_and_negative_workers_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PipelineSettings(compute_backend="vulkan")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PipelineSettings(max_workers=-1)

    def test_auto_selects_validated_cuda_or_cpu(self) -> None:
        selected = compute.configure_backend("auto")
        expected = "CUDA" if compute.detect_hardware().cuda_device_count else "CPU"
        self.assertEqual(selected.backend, expected)
        # Nothing has run on a GPU yet, so it must not be reported as active.
        self.assertEqual(compute.active_backend(), ("CPU", "CPU"))

    def test_cuda_unavailable_reports_reason_and_uses_cpu(self) -> None:
        with patch.object(compute, "_detect_cuda", return_value=(0, "", "CuPy is not installed")):
            selected = compute.configure_backend("cuda")
        self.assertEqual(selected.backend, "CPU")
        self.assertIn("CuPy is not installed", selected.note)

    def test_cuda_operation_failure_disables_backend_and_falls_back(self) -> None:
        with patch.object(compute, "cuda_enabled", return_value=True):
            value = compute.run_cuda_or_cpu(
                lambda: (_ for _ in ()).throw(RuntimeError("simulated CUDA failure")),
                lambda: "cpu-result",
            )
        self.assertEqual(value, "cpu-result")
        self.assertEqual(compute.active_backend(), ("CPU", "CPU"))

    def test_page_workers_bounded_and_opencl_single(self) -> None:
        self.assertEqual(compute.page_worker_count(0, 50, "OpenCL"), 1)
        self.assertEqual(compute.page_worker_count(8, 3, "CUDA"), 3)
        self.assertGreaterEqual(compute.page_worker_count(0, 50, "CPU"), 1)

    def test_cuda_pipeline_matches_cpu_exactly(self) -> None:
        if not compute.detect_hardware().cuda_device_count:
            self.skipTest("No CUDA device / CuPy available")
        page = _synthetic_page()
        compute.configure_backend("cpu")
        baseline = process_page(page, PipelineSettings())
        selected = compute.configure_backend("cuda")
        if selected.backend != "CUDA":
            self.skipTest(selected.note or "CUDA could not be initialized")
        accelerated = process_page(page, PipelineSettings())
        self.assertEqual(compute.active_backend()[0], "CUDA")
        self.assertAlmostEqual(accelerated.angle, baseline.angle)
        self.assertEqual(accelerated.info, baseline.info)
        np.testing.assert_array_equal(accelerated.image, baseline.image)

    def test_opencl_operation_failure_disables_backend_and_falls_back(self) -> None:
        compute.configure_backend("opencl")
        with patch.object(compute, "opencl_enabled", return_value=True):
            value = compute.run_opencl_or_cpu(
                lambda: (_ for _ in ()).throw(RuntimeError("simulated driver failure")),
                lambda: "cpu-result",
            )
        self.assertEqual(value, "cpu-result")
        self.assertEqual(compute.active_backend(), ("CPU", "CPU"))

    def test_opencl_background_result_is_numerically_close_to_cpu(self) -> None:
        hardware = compute.detect_hardware()
        if not hardware.opencl_available:
            self.skipTest("No OpenCL runtime available")
        rng = np.random.default_rng(2026)
        image = np.clip(rng.normal(232, 9, (240, 320)), 0, 255).astype(np.uint8)
        compute.configure_backend("cpu")
        baseline = normalize_background(image)
        selected = compute.configure_backend("opencl")
        if selected.backend != "OpenCL":
            self.skipTest(selected.note or "OpenCL could not be initialized")
        accelerated = normalize_background(image)
        difference = np.abs(baseline.astype(np.int16) - accelerated.astype(np.int16))
        self.assertLessEqual(float(difference.mean()), 0.02)
        self.assertLessEqual(int(difference.max()), 2)


if __name__ == "__main__":
    unittest.main()
