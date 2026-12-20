"""Background batch runner; communicates with UI via a thread-safe event queue."""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from queue import Queue

import cv2

from scanner_cleaner.core.pipeline import STEP_NAMES, process_page
from scanner_cleaner.core.compute import active_backend, configure_backend
from scanner_cleaner.io.image_io import read_gray, write_png
from scanner_cleaner.io.pdf_io import assemble_pdf, extract_pdf


class ProcessingWorker(threading.Thread):
    """Run extraction, page processing, and PDF export away from the UI thread."""
    def __init__(self, mode: str, inputs: list[str], output: str, dpi: int,
                 settings, keep_intermediates: bool, page_size: str,
                 events: Queue, cancel_event: threading.Event):
        super().__init__(daemon=True)
        self.mode, self.inputs, self.output, self.dpi = mode, inputs, output, dpi
        self.settings, self.keep_intermediates, self.page_size = settings, keep_intermediates, page_size
        self.events, self.cancel_event = events, cancel_event
        self.active_backend = "CPU"
        self._last_reported_backend = "CPU"

    def _send(self, *event) -> None:
        self.events.put(event)

    def _cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def run(self) -> None:
        temporary = tempfile.mkdtemp(prefix="scan-page-cleaner-")
        started = time.monotonic()
        try:
            compute = configure_backend(self.settings.compute_backend)
            self.active_backend = compute.backend
            self._send("compute", compute.backend, compute.device, compute.note)
            paths = self._load_input(temporary)
            outputs = self._process_pages(paths, temporary, started)
            count = self._export(outputs)
            if count != len(paths):
                raise RuntimeError(f"Page count mismatch: input {len(paths)}, output {count}")
            self._preserve_intermediates(temporary)
            self._send("done", self.output, count)
        except InterruptedError:
            self._send("cancelled")
        except Exception as error:
            self._send("error", str(error))
        finally:
            shutil.rmtree(temporary, ignore_errors=True)

    def _load_input(self, temporary: str) -> list[str]:
        self._send("step", "Load Input / Extract PDF Pages", "Running")
        if self.mode == "PDF File":
            paths = extract_pdf(self.inputs[0], os.path.join(temporary, "source"), self.dpi, self._cancelled)
        else:
            paths = self.inputs
        self._send("step", "Load Input / Extract PDF Pages", "Done")
        if not paths:
            raise ValueError("No input pages were found")
        return paths

    def _process_pages(self, paths: list[str], temporary: str, started: float) -> list[str]:
        output_dir = os.path.join(temporary, "processed")
        os.makedirs(output_dir)
        requested_workers = self.settings.max_workers
        cpu_limit = max(1, os.cpu_count() or 1)
        workers = min(requested_workers, cpu_limit) if requested_workers else min(4, cpu_limit)
        workers = min(workers, len(paths))
        # OpenCV's OpenCL queue and failure fallback are process-global. Keep GPU
        # execution single-threaded to avoid driver contention and unsafe toggles.
        if self.active_backend in {"OpenCL", "CUDA"}:
            workers = 1
        cv2.setNumThreads(1 if workers > 1 else 0)
        self._send("compute_workers", workers)

        output_paths = [os.path.join(output_dir, f"page-{index + 1:05d}.png")
                        for index in range(len(paths))]
        stage_lock = threading.Lock()
        stage_counts = {name: 0 for name in STEP_NAMES}
        stage_started: set[str] = set()

        def report_stage(name: str, state: str) -> None:
            """Report aggregate batch stage state instead of racing page states."""
            with stage_lock:
                if state == "Running":
                    if name not in stage_started:
                        stage_started.add(name)
                        self._send("step", name, "Running")
                    return
                stage_counts[name] += 1
                if stage_counts[name] == len(paths):
                    final_state = "Skipped" if name not in stage_started else "Done"
                    self._send("step", name, final_state)

        def process_one(index: int) -> int:
            if self._cancelled():
                raise InterruptedError("Processing cancelled")
            image = read_gray(paths[index])
            result, _ = process_page(
                image, self.settings,
                report_stage,
                self._cancelled,
            )
            write_png(output_paths[index], result)
            return index

        completed = 0
        next_index = 0
        futures: dict[Future[int], int] = {}
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="scan-page") as executor:
            while next_index < min(workers, len(paths)):
                future = executor.submit(process_one, next_index)
                futures[future] = next_index
                next_index += 1
            while futures:
                if self._cancelled():
                    for future in futures:
                        future.cancel()
                    raise InterruptedError("Processing cancelled")
                finished, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in finished:
                    futures.pop(future)
                    future.result()
                    completed += 1
                    active, device = active_backend()
                    if active != self._last_reported_backend:
                        self._last_reported_backend = active
                        self._send("compute_runtime", active, device)
                    elapsed = time.monotonic() - started
                    eta = elapsed / completed * (len(paths) - completed)
                    self._send("progress", completed / len(paths),
                               f"Page {completed} / {len(paths)} · elapsed {elapsed:.0f}s · ETA {eta:.0f}s")
                    if next_index < len(paths):
                        next_future = executor.submit(process_one, next_index)
                        futures[next_future] = next_index
                        next_index += 1
        return output_paths

    def _export(self, outputs: list[str]) -> int:
        self._send("step", "Export Final PDF", "Running")
        parent = os.path.dirname(os.path.abspath(self.output))
        os.makedirs(parent, exist_ok=True)
        count = assemble_pdf(outputs, self.output, self.page_size, self._cancelled)
        self._send("step", "Export Final PDF", "Done")
        return count

    def _preserve_intermediates(self, temporary: str) -> None:
        if not self.keep_intermediates:
            return
        retained = Path(self.output).with_suffix("").with_name(Path(self.output).stem + "_intermediate")
        if retained.exists():
            retained = retained.with_name(retained.name + f"_{int(time.time())}")
        shutil.copytree(os.path.join(temporary, "processed"), retained)
        source_images = os.path.join(temporary, "source")
        if os.path.isdir(source_images):
            shutil.copytree(source_images, retained / "source")
        self._send("log", f"Intermediate page images retained in {retained}")
