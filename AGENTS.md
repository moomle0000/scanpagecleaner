# Agent and contributor guide

## Project purpose

Scan Page Cleaner is a modular desktop application for non-destructive 2D cleanup of flat scans, especially dense tables and songbooks with inverted black-and-white header bands. Do not replace the workflow with 3D page dewarping; geometry and headers must remain stable.

## Folder & Module Structure

The current codebase follows this modular layout, including headless smoke tests under `tests/`.

```text
main.py                              # Thin entry point: launches GUI or CLI
src/scanner_cleaner/
├── config/
│   ├── settings.py                  # Typed settings and JSON persistence
│   └── presets.py                   # Named quality defaults
├── io/
│   ├── image_io.py                  # Unicode-safe image reads and writes
│   └── pdf_io.py                    # Natural sorting, page-at-a-time extraction, PDF assembly
├── core/
│   ├── deskew.py
│   ├── edge_removal.py
│   ├── background.py
│   ├── blemish_removal.py
│   ├── crop.py
│   ├── compute.py                    # Hardware detection, backend selection, safe fallback
│   └── pipeline.py                  # Pure OpenCV/NumPy processing; zero GUI imports
├── gui/
│   ├── worker.py                    # Background batch worker and thread-safe event signals
│   ├── main_window.py
│   └── panels/
│       ├── input_panel.py
│       ├── steps_panel.py
│       ├── settings_panel.py
│       ├── preview_panel.py
│       └── progress_panel.py
└── cli.py                           # Headless CLI runner using the same pipeline
tests/                               # Unit and smoke tests for core and I/O
```

The listed application modules and folders are present. Keep `main.py` as a thin launcher. UI modules may call the core pipeline; the core and I/O layers must not depend on CustomTkinter or any other UI library.

Compute acceleration is optional. OpenCL uses the OpenCV T-API (`cv2.UMat`) when explicitly selected and supported by the installed OpenCV build and graphics driver. Intel/NVIDIA/AMD support depends on a working vendor OpenCL runtime; `opencv-python` alone does not install GPU drivers. CUDA is reported when available but only used when validated CUDA pipeline operations exist. Always retain a correct CPU fallback. `auto` currently selects CPU page-level parallelism because measurements on the reference Intel UHD 630 system showed that to be faster than full-pipeline OpenCL.

## Clean Code & Maintainability Rules

- **Single Responsibility (no monolithic files):** Keep each file focused on one clear job. If a file exceeds about 250–300 lines or a function becomes hard to read, split it into small, cohesive helpers or modules.
- **Strict dependency direction:** `gui` and `cli` → `core/pipeline` → `core/*`, `io/*`, `config/*`. Never introduce circular imports, and never import UI libraries inside `core/` or `io/`.
- **No duplication (DRY):** Reuse shared helpers (including connected-component utilities, path handling, and validation) instead of copy-pasting logic.
- **No magic numbers:** Put tunable thresholds in named constants or fields in `settings.py`, with brief comments explaining their effect.
- **Typing & docstrings:** Add Python type hints and short, practical docstrings to public classes and functions; use clear, descriptive names.
- **Workflow for future edits:** Inspect relevant modules first, keep changes strictly inside the proper layer, avoid unrelated refactoring, and run import/smoke checks after editing code.

## Ordered processing

1. Load image / extract PDF pages.
2. Deskew with long horizontal lines and max-angle guard.
3. Scanner edge removal pass 1.
4. Background / shadow normalization.
5. Scanner edge removal pass 2.
6. Smart dust cleanup and optional gentle enhancement.
7. Safe crop and optional uniform PDF canvas.
8. Assemble and verify a single output PDF.

The default preset is **Songbook / Tables**. Other presets are **Text Document**, **Light Touch**, and **Deep Clean**. Preserve grayscale by default so white text in dark headers and antialiased strokes remain readable. Margin content must not be erased just because it is close to an edge.

## Required technical constraints

1. **Unicode-safe image I/O:** always read with `np.fromfile` + `cv2.imdecode`; always write with `cv2.imencode` + `.tofile()`. Never call `cv2.imread` or `cv2.imwrite`.
2. **OpenCV compatibility:** flatten `cv2.HoughLinesP` results using `np.asarray(lines).reshape(-1, 4)`.
3. **Content protection:** retain 2D connected-component checks for scanner-bar cleanup; do not globally threshold output except when the explicit Sauvola option is enabled. Preserve white text and antialiased strokes in dark, inverted headers; do not erase margin content just because it is close to an edge.
4. **Vectorized components:** avoid Python loops across all connected-component labels/pixels. Restrict loops to small candidate edge regions where necessary.
5. **Memory:** process one rendered page at a time and write intermediates to disk; support books of 200+ pages without retaining all rendered pages in memory.
6. **Testing:** keep tests and CLI headless. Run syntax checks, core/I/O tests, and PDF/image page-count round trips after pipeline/I/O changes. Compare accelerated output numerically with the CPU baseline.
7. **Compute:** keep hardware detection, backend selection, and fallback in `core/compute.py`; use typed `compute_backend` (`auto`, `opencl`, `cuda`, `cpu`) and `max_workers` settings. Never claim a GPU backend is active unless its operations actually ran. Limit OpenCL batch concurrency when driver contention or fallback state requires it.

## Reference benchmark (synthetic, 2026-12-20)

Measured on an Intel Core i3-9100 (4 cores / 4 threads), 19.82 GiB RAM (4.37 GiB available at probe), Intel UHD Graphics 630, OpenCV 5.1.0, OpenCL 3.0 Intel NEO; no CUDA devices. Input was ten deterministic 2125×2750 grayscale table pages with an inverted header and mild skew; these are synthetic because no representative scan/PDF files are present in the repository. Times are a local diagnostic, not a promised speedup for all books:

| Mode | Batch time | ms/page | Throughput | Quality vs sequential CPU |
|---|---:|---:|---:|---|
| Sequential CPU (OpenCV default 4 threads) | 18.774 s | 1877.4 | 0.53 pages/s | Baseline |
| CPU, 2 page workers (OpenCV 1 thread) | 15.497 s | 1549.7 | 0.65 pages/s | Identical (MAE 0) |
| CPU, 4 page workers (OpenCV 1 thread) | 13.855 s | 1385.5 | 0.72 pages/s | Identical (MAE 0) |
| OpenCL, 1 worker | 21.489 s | 2148.9 | 0.47 pages/s | MAE 0.0013, max diff 2, PSNR 74.91 dB |
| Auto, 4 CPU workers | 13.018 s | 1301.8 | 0.77 pages/s | Identical (MAE 0) |

Times are medians of two runs for the full-pipeline repeat comparison. Auto delivered 0.77 versus 0.53 pages/s sequential (1.44× throughput); four workers beat two and OpenCL was slower than CPU. A previous four-process test completed in 10.73 s once, but process startup/serialization and run variation make bounded threads the current choice. Stage medians on one dense page: deskew 1328.7 ms, edge passes 135.3/125.6 ms, background 73.4 ms, smart dust 107.7 ms, crop 120.7 ms. PDF extraction was about 20.4 ms/page; PNG encoding about 21.7 ms/page; final 10-page PDF assembly/verification 0.639 s. Deskew/Hough line detection is the measured bottleneck, followed by connected-component edge/dust/crop work—not PDF I/O. OpenCL improved the isolated background pixel kernel modestly (~32.1 to 28.4 ms/page) but made the complete pipeline slower due to transfer/unsupported-operation overhead. These are synthetic-page measurements, not a guarantee for real books.

## Commands

Launch GUI:

```powershell
uv run python main.py
```

Headless batch:

```powershell
uv run python main.py --cli "E:\Scans\input.pdf" --dpi 250
uv run python main.py --cli "E:\Scans\images" --output "E:\Scans\cleaned.pdf"
uv run python main.py --cli "E:\Scans\input.pdf" --backend auto --workers 0
```

Checks:

```powershell
uv run python -m unittest discover -s tests -v
uv run python -m compileall -q main.py src tests
```
