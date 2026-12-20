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
8. Lay out the book: drop blank pages (content covers < 4% of the page, i.e. ≥ 96% empty; toggle "Remove blank pages" or `--keep-blank-pages`), choose portrait or landscape by majority of pages (pages are never rotated), and place every page on the same **A4** canvas (default; Letter also available) at one book-wide scale so text size stays consistent. Pages too large for that scale shrink to fit; short content keeps its vertical position. Full-width scanner bars near the top/bottom are removed beforehand so they neither count as content nor widen crops.
9. Assemble and verify one final PDF.

## Modular layout

```text
main.py                         Thin GUI/CLI entry point
src/scanner_cleaner/
  config/                       Settings dataclass, JSON helpers, presets
  io/                           Unicode-safe image and streaming PDF I/O
  core/                         OpenCV/NumPy pipeline stages (no GUI imports)
    compute.py                  OpenCL/CUDA detection, selection, CPU fallback
    page_layout.py              Blank pages, orientation vote, uniform A4/Letter canvas
    arrays.py                   Backend-neutral primitives (NumPy->OpenCV, CuPy->CUDA)
    cuda_ops.py                 Optional CuPy operations on GPU-resident pages
    cuda_kernels.py             CUDA C kernels replicating OpenCV 5.x arithmetic
    resize_tables.py            OpenCV resize tap tables for the CUDA kernels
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

The GUI exposes **Auto**, **GPU - OpenCL (Intel/NVIDIA/AMD)**, **GPU - CUDA (NVIDIA)**, and **CPU Multi-Core**, plus a worker count (`0` = automatic). The CLI accepts `--backend auto|opencl|cuda|cpu` and `--workers N`. Unsupported devices, driver failures, and GPU errors fall back to CPU.

**NVIDIA CUDA.** The standard `opencv-python` wheel has no CUDA support, so CUDA runs through [CuPy](https://cupy.dev/). Install it once (it bundles the CUDA 13 runtime and NVRTC; only a current NVIDIA driver is required):

```powershell
uv sync --extra cuda
uv run python main.py --cli "E:\Scans\Book.pdf" --backend cuda
```

On CUDA each page is **GPU-resident**: it is uploaded once, every stage runs on the GPU (cubic deskew rotation, projection-angle search, connected-component labelling and stats, label masks, speck dilation, INTER_AREA/INTER_LINEAR resizes, background division, crop bounds), and the finished page is downloaded once. Only tiny arrays touch the CPU: the 900 px deskew sample (Otsu, plus the occasional Hough fallback), the 500 px background estimate (dilate/median), and per-component stats. Each page worker uses its own CUDA stream. The kernels replicate OpenCV 5.x arithmetic (operation order, FMA use, rounding), are self-tested before selection, and produce **pixel-identical** output to the CPU path. A CUDA error reprocesses that page on CPU. **Auto** selects CUDA when a validated NVIDIA GPU is present, otherwise bounded CPU page parallelism; it never picks OpenCL, which was measured slower than CPU workers. OpenCL uses OpenCV `UMat` for background normalization and stays single-worker.

PDF rendering (MuPDF) and PNG encoding are CPU-only work. Rendering therefore runs in parallel worker processes (PyMuPDF is not thread-safe), and the final PDF embeds the processed PNGs losslessly via `img2pdf` without re-compression. In Windows Task Manager, CUDA work appears under the GPU's **Cuda**/**Compute** engine graph, not the default **3D** graph.

Real-book benchmark (2026-12-20): AMD Ryzen 7 5800X (8C/16T), NVIDIA GeForce RTX 3060 Ti (driver 617.42), OpenCV 5.1.0, CuPy 14.3.0; a 164-page scanned book rendered at 250 DPI (2067×2924 px), full CLI run including extraction and export. Before this work (CPU-side labelling, serial rendering, PyMuPDF export): 68.0 s with CUDA × 4 workers. Now: CUDA × 16 workers **17.4 s**, CUDA × 4 workers 19.1 s, CPU × 16 workers 24.5 s; all 164 output pages identical between CUDA and CPU (102 MB PDF). Phases (CUDA × 4): extraction 6.3 s, page processing 7.3 s (45 ms/page; GPU stage time ~47 ms/page vs ~440 ms/page single-threaded CPU), PDF assembly 2.5 s.

Reference repeat benchmark (2026-12-20): Intel Core i3-9100 (4 cores), Intel UHD Graphics 630/OpenCL 3.0, OpenCV 5.1.0; two runs per setting on 10 synthetic 2125×2750 grayscale table pages. Sequential CPU (OpenCV default 4 threads): **18.774 s (1877.4 ms/page)**; 2 CPU page workers (OpenCV 1 thread): **15.497 s (1549.7 ms/page)**; 4 CPU page workers: **13.855 s (1385.5 ms/page)**; OpenCL single worker: **21.489 s (2148.9 ms/page)**; Auto with 4 CPU workers: **13.018 s (1301.8 ms/page)**. Auto measured **1.44× sequential throughput** (0.77 vs 0.53 pages/s); OpenCL was slower overall. CPU outputs were pixel-identical; OpenCL was very close (MAE 0.0013, max difference 2, PSNR 74.91 dB). One earlier four-process run reached 10.73 s but startup and run variation were significant. The benchmark uses synthetic pages because no sample scans are included in this repository, so profile actual books before drawing broader conclusions. Deskew/Hough detection dominated at about 1.33 s/page; PDF extraction was about 20 ms/page and PNG saving about 22 ms/page.

## Safety notes

- Image reads use `np.fromfile` + `cv2.imdecode`; PNG writes use `cv2.imencode` + `.tofile()` for Unicode paths on Windows.
- Hough line output is normalized with `np.asarray(lines).reshape(-1, 4)`.
- No 3D dewarping or aggressive global binarization is applied by default.
- Processing and PDF extraction/export are page-streamed; the GUI worker runs away from the UI event loop.
- Bad images, blank pages, cancellation, and output page-count mismatches produce actionable errors/status rather than silent success.
