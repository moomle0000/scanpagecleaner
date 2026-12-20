"""Bit-exact parity of each CUDA primitive with its OpenCV CPU counterpart (skipped without CUDA)."""
import unittest

import cv2
import numpy as np

from scanner_cleaner.core import arrays, compute, cuda_ops
from scanner_cleaner.core.blemish_removal import remove_specks


def _cuda_available() -> bool:
    try:
        return compute.detect_hardware().cuda_device_count > 0 and not compute._validate_cuda()
    except cuda_ops.error_types():
        return False


@unittest.skipUnless(_cuda_available(), "No validated CUDA device / CuPy available")
class CudaKernelParityTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(11)
        noise = rng.integers(0, 256, (731, 517)).astype(np.uint8)
        self.image = cv2.GaussianBlur(noise, (0, 0), 1.5)
        self.image[100:140, :] = 20
        self.gpu = cuda_ops.cp.asarray(self.image)

    def assert_same(self, cpu: np.ndarray, gpu) -> None:
        np.testing.assert_array_equal(cpu, arrays.to_host(gpu))

    def test_rotate_cubic_matches_opencv(self) -> None:
        for angle in (-3.21, -0.4, 0.54, 2.9):
            matrix = cv2.getRotationMatrix2D((517 / 2, 731 / 2), angle, 1.0)
            self.assert_same(arrays.rotate_cubic(self.image, matrix, 255),
                             arrays.rotate_cubic(self.gpu, matrix, 255))

    def test_resizes_match_opencv(self) -> None:
        self.assert_same(arrays.resize_area(self.image, (211, 298)), arrays.resize_area(self.gpu, (211, 298)))
        self.assert_same(arrays.resize_area(self.image, None, fx=0.37, fy=0.37),
                         arrays.resize_area(self.gpu, None, fx=0.37, fy=0.37))
        small = arrays.resize_area(self.image, (120, 170))
        self.assert_same(arrays.resize_linear(small, (517, 731)),
                         arrays.resize_linear(cuda_ops.cp.asarray(small), (517, 731)))

    def test_connected_component_stats_match_opencv(self) -> None:
        mask = self.image < 110
        count, _labels, stats = arrays.connected_components(mask)
        gpu_count, _gpu_labels, gpu_stats = arrays.connected_components(cuda_ops.cp.asarray(mask))
        self.assertEqual(count, gpu_count)
        # Label numbering may differ; the set of components and their stats may not.
        np.testing.assert_array_equal(stats[0], gpu_stats[0])
        self.assertEqual(sorted(map(tuple, stats[1:].tolist())), sorted(map(tuple, gpu_stats[1:].tolist())))


class SpeckRemovalTests(unittest.TestCase):
    def test_isolated_speck_removed_and_punctuation_kept(self) -> None:
        page = np.full((200, 200), 255, np.uint8)
        page[50:60, 40:120] = 0  # Substantial ink (a word).
        page[62, 121] = 0  # Dot within the protection ellipse of the word: kept.
        page[150, 150] = 0  # Isolated dust: removed.
        cleaned = remove_specks(page, 6)
        self.assertEqual(int(cleaned[150, 150]), 255)
        self.assertEqual(int(cleaned[62, 121]), 0)
        np.testing.assert_array_equal(cleaned[50:60, 40:120], 0)


if __name__ == "__main__":
    unittest.main()
