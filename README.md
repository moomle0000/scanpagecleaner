# Scan Page Cleaner

A Windows-friendly desktop application for cleaning flat-scanned songbooks, tables, and text pages. It preserves grayscale antialiasing and dark inverted headers, processes one page at a time, and always exports one verified PDF.

## Quick start

Install [uv](https://docs.astral.sh/uv/) if needed, then launch the GUI from this folder:

```powershell
uv run python main.py
```

`uv` resolves the dependencies declared in `pyproject.toml`. Pick **PDF File** or **Images / Folder**, choose the destination PDF, inspect a preview, then select **Start cleaning**. PDF pages are rendered at 250 DPI by default (adjustable from 72–600 DPI). Images accept PNG, JPEG, TIFF, BMP, and WebP and are naturally sorted (`page-2` before `page-10`).

The output defaults to `<input_name>_cleaned.pdf` in the input's folder. The optional keep-images checkbox saves processed intermediate PNGs beside the PDF. PDF page size can be Original, Auto (max), A4, or Letter. Output page count is verified before success is reported.

## CLI

The headless runner uses the same processing modules:

```powershell
uv run python main.py --cli "E:\Scans\Book.pdf" --dpi 250 --preset "Songbook / Tables"
uv run python main.py --cli "E:\Scans\Pages" --output "E:\Scans\Book_cleaned.pdf" --page-size A4
```

Available presets: **Songbook / Tables** (default), **Text Document**, **Light Touch**, and **Deep Clean**. Additional options include gentle denoising, subtle sharpening, optional adaptive Sauvola B&W, per-stage enable checkboxes, and a dust sensitivity slider. Preset and tuning settings can be saved to or loaded from JSON.

## Processing order

1. Load input / extract PDF pages (or natural-sort image inputs).
2. Deskew long horizontal lines within a safe maximum angle.
3. Remove scanner borders and streaks (pass 1), with 2D connected-component protection.
4. Normalize background illumination and shadows while keeping dark header bars grayscale.
5. Run scanner-edge cleanup again after normalization.
6. Remove isolated specks while protecting nearby punctuation; optional denoise/sharpen/adaptive B&W.
7. Safely crop outer whitespace without trimming content already near source margins.
8. Assemble and verify one final PDF.

## Modular layout

```text
main.py                         Thin GUI/CLI entry point
src/scanner_cleaner/
  config/                       Settings dataclass, JSON helpers, presets
  io/                           Unicode-safe image and streaming PDF I/O
  core/                         OpenCV/NumPy pipeline stages (no GUI imports)
    compute.py                  OpenCL/CUDA detection, selection, CPU fallback
  gui/                          Window, worker, and focused UI panels
  cli.py                        Headless runner
tests/                          Core and I/O smoke tests
```

Run checks with:

```powershell
uv run python -m unittest discover -s tests -v
uv run python -m compileall -q main.py src tests
```

## Performance and compute backends

The GUI exposes **Auto**, **GPU - OpenCL (Intel/NVIDIA/AMD)**, **GPU - CUDA (NVIDIA)**, and **CPU Multi-Core**, plus a worker count (`0` = automatic). The CLI accepts `--backend auto|opencl|cuda|cpu` and `--workers N`. Auto uses bounded CPU page-level parallelism; OpenCL is optional and uses OpenCV `UMat` for supported pixel-heavy stages. Intel, NVIDIA, and AMD OpenCL require a working vendor driver/runtime. CUDA is optional and is used only where the installed OpenCV build has validated CUDA operations. Unsupported devices, driver failures, and OpenCL errors fall back to CPU.

Reference repeat benchmark (2026-12-20): Intel Core i3-9100 (4 cores), Intel UHD Graphics 630/OpenCL 3.0, OpenCV 5.1.0; two runs per setting on 10 synthetic 2125×2750 grayscale table pages. Sequential CPU (OpenCV default 4 threads): **18.774 s (1877.4 ms/page)**; 2 CPU page workers (OpenCV 1 thread): **15.497 s (1549.7 ms/page)**; 4 CPU page workers: **13.855 s (1385.5 ms/page)**; OpenCL single worker: **21.489 s (2148.9 ms/page)**; Auto with 4 CPU workers: **13.018 s (1301.8 ms/page)**. Auto measured **1.44× sequential throughput** (0.77 vs 0.53 pages/s); OpenCL was slower overall. CPU outputs were pixel-identical; OpenCL was very close (MAE 0.0013, max difference 2, PSNR 74.91 dB). One earlier four-process run reached 10.73 s but startup and run variation were significant. The benchmark uses synthetic pages because no sample scans are included in this repository, so profile actual books before drawing broader conclusions. Deskew/Hough detection dominated at about 1.33 s/page; PDF extraction was about 20 ms/page and PNG saving about 22 ms/page.

## Safety notes

- Image reads use `np.fromfile` + `cv2.imdecode`; PNG writes use `cv2.imencode` + `.tofile()` for Unicode paths on Windows.
- Hough line output is normalized with `np.asarray(lines).reshape(-1, 4)`.
- No 3D dewarping or aggressive global binarization is applied by default.
- Processing and PDF extraction/export are page-streamed; the GUI worker runs away from the UI event loop.
- Bad images, blank pages, cancellation, and output page-count mismatches produce actionable errors/status rather than silent success.
