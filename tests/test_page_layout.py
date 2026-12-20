"""Headless checks for blank-page detection, scanner-bar removal, and the uniform A4 layout."""
import os
import tempfile
import unittest

import cv2
import numpy as np

from scanner_cleaner.core.edge_removal import remove_scanner_edges
from scanner_cleaner.core.page_layout import PageInfo, compose_page, content_coverage, layout_book, plan_layout
from scanner_cleaner.io.image_io import read_gray, write_png

SOURCE = (2067, 2924)  # A4 at 250 dpi (width, height).


def _text_page(lines: int) -> np.ndarray:
    page = np.full((SOURCE[1], SOURCE[0]), 255, np.uint8)
    for index in range(lines):
        cv2.putText(page, "The quick brown fox jumps over", (200, 300 + 60 * index),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
    return page


class CoverageTests(unittest.TestCase):
    def test_blank_page_with_dust_scores_near_zero(self) -> None:
        page = np.full((SOURCE[1], SOURCE[0]), 255, np.uint8)
        rng = np.random.default_rng(1)
        page[rng.integers(0, SOURCE[1], 300), rng.integers(0, SOURCE[0], 300)] = 0  # Specks.
        self.assertLess(content_coverage(page, SOURCE), 0.005)

    def test_sparse_text_page_is_not_blank(self) -> None:
        self.assertGreater(content_coverage(_text_page(8), SOURCE), 0.04)


class ScannerBarTests(unittest.TestCase):
    def test_full_width_bars_joined_by_vertical_lines_are_removed(self) -> None:
        page = _text_page(5)
        page[35:65, :] = 20  # Top bar.
        page[2714:2744, :] = 20  # Bottom bar.
        page[:, 180:182] = 60  # Scanner line joining both bars into one component.
        cleaned = remove_scanner_edges(page, 225)
        self.assertTrue((cleaned[30:70, 300:] == 255).all())
        self.assertTrue((cleaned[2710:2748, 300:] == 255).all())
        self.assertLess(int(cleaned[300:360, 200:900].min()), 50)  # Text kept.

    def test_tall_inverted_header_in_edge_zone_is_kept(self) -> None:
        page = _text_page(3)
        page[10:90, :] = 20  # 80 px header band: taller than any scanner bar limit.
        cleaned = remove_scanner_edges(page, 225)
        self.assertTrue((cleaned[20:80, 100:200] == 20).all())


class LayoutTests(unittest.TestCase):
    def test_blank_removed_and_majority_portrait_kept(self) -> None:
        infos = [PageInfo(SOURCE, (100, 100, 1900, 2700), 0.30),
                 PageInfo(SOURCE, (0, 0, 10, 10), 0.01),
                 PageInfo((2924, 2067), (100, 100, 2800, 1900), 0.25)]
        sizes = [(1800, 2600), (10, 10), (2700, 1800)]
        layout = plan_layout(infos, sizes, "A4", 250, True, 0.04)
        self.assertEqual(layout.removed, [1])
        self.assertEqual(layout.kept, [0, 2])
        self.assertEqual(layout.canvas_size, (2067, 2923))  # Portrait wins the tie.

    def test_every_page_becomes_the_same_a4_canvas(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            paths, infos = [], []
            for index, (width, height) in enumerate(((1700, 2500), (1750, 1200), (900, 2600), (2600, 1700))):
                path = os.path.join(temporary, f"p{index}.png")
                write_png(path, np.zeros((height, width), np.uint8))
                paths.append(path)
                infos.append(PageInfo(SOURCE, (50, 60, 50 + width, 60 + height), 0.3))
            final, layout = layout_book(paths, infos, os.path.join(temporary, "out"), "A4", 250, True, 0.04)
            shapes = {read_gray(path).shape for path in final}
            self.assertEqual(shapes, {(2923, 2067)})
            self.assertEqual(len(final), 4)

    def test_short_content_keeps_its_vertical_position(self) -> None:
        layout = plan_layout([PageInfo(SOURCE, (0, 0, 1800, 2600), 0.3)], [(1800, 2600)], "A4", 250, True, 0.04)
        top_block = np.zeros((400, 1500), np.uint8)
        canvas = compose_page(top_block, PageInfo(SOURCE, (200, 150, 1700, 550), 0.05), layout)
        rows = np.flatnonzero((canvas < 128).any(axis=1))
        self.assertLess(rows[0], canvas.shape[0] * 0.25)


if __name__ == "__main__":
    unittest.main()
