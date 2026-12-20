"""Headless checks for optional compute selection and CPU fallback."""
import unittest
from unittest.mock import patch

import numpy as np

from scanner_cleaner.config.settings import PipelineSettings, load_settings, save_settings
from scanner_cleaner.core import compute
from scanner_cleaner.core.background import normalize_background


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

    def test_auto_selects_supported_measured_cpu_strategy(self) -> None:
        selected = compute.configure_backend("auto")
        self.assertEqual(selected.backend, "CPU")
        self.assertEqual(compute.active_backend(), ("CPU", "CPU"))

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
