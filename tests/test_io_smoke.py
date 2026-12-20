"""Unicode-safe image I/O and PDF round-trip smoke tests."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pymupdf as fitz

from scanner_cleaner.io.image_io import read_gray, write_png
from scanner_cleaner.io.pdf_io import assemble_pdf, extract_pdf


class ImagePdfSmokeTests(unittest.TestCase):
    def test_unicode_png_and_pdf_page_count_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "scans_日本語"
            root.mkdir()
            source = np.full((240, 320), 255, dtype=np.uint8)
            source[60:180, 45:275] = 30
            source[90:150, 75:245] = 245
            png_paths = []
            for index in range(3):
                path = root / f"ページ-{index + 1}.png"
                write_png(path, source)
                np.testing.assert_array_equal(read_gray(path), source)
                png_paths.append(str(path))

            output = root / "cleaned.pdf"
            self.assertEqual(assemble_pdf(png_paths, str(output)), 3)
            with fitz.open(output) as document:
                self.assertEqual(document.page_count, 3)

    def test_pdf_extraction_preserves_page_count(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.pdf"
            document = fitz.open()
            for page_index in range(3):
                page = document.new_page(width=300, height=400)
                page.insert_text((30, 40), f"Page {page_index + 1}")
            document.save(source)
            document.close()

            extracted = extract_pdf(str(source), str(root / "rendered"), dpi=100)
            self.assertEqual(len(extracted), 3)
            self.assertTrue(all(read_gray(path).size > 0 for path in extracted))


if __name__ == "__main__":
    unittest.main()
