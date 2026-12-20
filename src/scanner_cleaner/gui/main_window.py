"""Application window wiring focused panels to the processing worker."""
from __future__ import annotations

import os
import queue
import threading
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from scanner_cleaner.config.settings import load_settings, save_settings
from scanner_cleaner.core.pipeline import process_page
from scanner_cleaner.gui.panels.input_panel import InputPanel
from scanner_cleaner.gui.panels.preview_panel import PreviewPanel
from scanner_cleaner.gui.panels.progress_panel import ProgressPanel
from scanner_cleaner.gui.panels.settings_panel import SettingsPanel
from scanner_cleaner.gui.panels.steps_panel import StepsPanel
from scanner_cleaner.gui.worker import ProcessingWorker


class MainWindow(ctk.CTk):
    """Top-level UI; delegates image processing and batch work to core/worker."""
    def __init__(self):
        super().__init__()
        self.title("Scan Page Cleaner")
        self.geometry("1280x880")
        self.minsize(1050, 720)
        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")
        self.events: queue.Queue = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker: ProcessingWorker | None = None
        self.active_compute = ("CPU", "CPU")
        self.compute_workers = 1
        self.grid_columnconfigure(0, weight=1); self.grid_rowconfigure(1, weight=1)
        self._build_layout()
        self.after(100, self._poll_events)

    def _build_layout(self):
        header = ctk.CTkFrame(self, corner_radius=0); header.grid(row=0, column=0, sticky="ew")
        ctk.CTkLabel(header, text="Scan Page Cleaner", font=ctk.CTkFont(size=25, weight="bold")).pack(side="left", padx=20, pady=14)
        ctk.CTkLabel(header, text="Clean scans safely. Export one print-ready PDF.", text_color=("#64748b", "#94a3b8")).pack(side="left", padx=10)
        workspace = ctk.CTkFrame(self, fg_color="transparent"); workspace.grid(row=1, column=0, sticky="nsew", padx=14, pady=12)
        workspace.grid_columnconfigure(0, weight=0, minsize=350); workspace.grid_columnconfigure(1, weight=1); workspace.grid_rowconfigure(0, weight=1)
        sidebar = ctk.CTkScrollableFrame(workspace, width=340); sidebar.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.input_panel = InputPanel(sidebar, self._input_changed); self.input_panel.pack(fill="x", padx=5, pady=5)
        self.settings_panel = SettingsPanel(sidebar); self.settings_panel.pack(fill="x", padx=5, pady=6)
        self.steps_panel = StepsPanel(sidebar); self.steps_panel.pack(fill="x", padx=5, pady=6)
        actions = ctk.CTkFrame(sidebar, fg_color="transparent"); actions.pack(fill="x", padx=7, pady=6)
        ctk.CTkButton(actions, text="Save settings…", command=self._save_settings).pack(side="left", fill="x", expand=True, padx=2)
        ctk.CTkButton(actions, text="Load settings…", command=self._load_settings).pack(side="left", fill="x", expand=True, padx=2)

        main = ctk.CTkFrame(workspace); main.grid(row=0, column=1, sticky="nsew")
        main.grid_columnconfigure(0, weight=1); main.grid_rowconfigure(0, weight=1)
        self.preview = PreviewPanel(main); self.preview.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        nav = ctk.CTkFrame(main, fg_color="transparent"); nav.grid(row=1, column=0, sticky="ew", padx=8)
        ctk.CTkButton(nav, text="‹ Previous", width=100, command=lambda: self._navigate(-1)).pack(side="left", padx=4)
        ctk.CTkButton(nav, text="Next ›", width=100, command=lambda: self._navigate(1)).pack(side="left", padx=4)
        ctk.CTkButton(nav, text="Preview current page", command=self._preview_page).pack(side="left", padx=10)
        self.zoom_button = ctk.CTkButton(nav, text="Zoom preview", width=110, command=self._toggle_zoom)
        self.zoom_button.pack(side="left", padx=4)
        self.page_size = ctk.StringVar(value="Original")
        ctk.CTkLabel(nav, text="PDF canvas").pack(side="left", padx=(10, 4))
        ctk.CTkOptionMenu(nav, variable=self.page_size, values=["Original", "Auto (max)", "A4", "Letter"], width=110).pack(side="left")
        self.progress_panel = ProgressPanel(main, self.start, self.cancel)
        self.progress_panel.grid(row=2, column=0, sticky="ew", padx=8, pady=8)

    def _input_changed(self):
        self.preview.set_source(self.input_panel.input_mode(), self.input_panel.paths)
        if not self.input_panel.paths:
            self.preview.clear()
        else:
            self._preview_page()

    def _navigate(self, delta: int):
        try:
            source = self.preview.navigate(delta)
            if source is not None:
                self.preview.display(0, source)
                self._preview_page(source)
        except Exception as error:
            messagebox.showerror("Could not load page", str(error))

    def _preview_page(self, source=None):
        if not self.input_panel.paths: return
        try:
            original = source if source is not None else self.preview.show_source()
            result, _ = process_page(original.copy(), self.settings_panel.current_settings())
            self.preview.display(0, original); self.preview.display(1, result)
        except Exception as error:
            messagebox.showerror("Preview failed", str(error))

    def _toggle_zoom(self):
        zoomed = self.preview.toggle_zoom()
        self.zoom_button.configure(text="Fit preview" if zoomed else "Zoom preview")
        self._preview_page()

    def start(self):
        paths = self.input_panel.paths
        output = self.input_panel.output.get().strip()
        if not paths:
            messagebox.showwarning("Input required", "Choose a PDF or image input first."); return
        if not output or not output.lower().endswith(".pdf"):
            messagebox.showwarning("Output required", "Choose an output path ending in .pdf."); return
        if any(Path(output).resolve() == Path(path).resolve() for path in paths):
            messagebox.showwarning("Invalid output", "The PDF output cannot overwrite an input image."); return
        try:
            dpi = int(self.input_panel.dpi.get())
            if not 72 <= dpi <= 600: raise ValueError
        except (ValueError, TypeError):
            messagebox.showwarning("Invalid DPI", "PDF DPI must be a whole number from 72 to 600."); return
        self.steps_panel.reset(); self.cancel_event.clear()
        self.progress_panel.start_button.configure(state="disabled")
        self.progress_panel.cancel_button.configure(state="normal")
        self.progress_panel.open_pdf_button.configure(state="disabled")
        self.progress_panel.open_folder_button.configure(state="disabled")
        self.worker = ProcessingWorker(self.input_panel.input_mode(), paths, output, dpi,
                                       self.settings_panel.current_settings(), self.input_panel.keep.get(),
                                       self.page_size.get(), self.events, self.cancel_event)
        self.worker.start()

    def cancel(self):
        self.cancel_event.set(); self.progress_panel.status.set("Cancelling…")

    def _poll_events(self):
        try:
            while True:
                event = self.events.get_nowait(); kind = event[0]
                if kind == "step": self.steps_panel.set_status(event[1], event[2])
                elif kind == "progress": self.progress_panel.bar.set(event[1]); self.progress_panel.status.set(event[2])
                elif kind == "compute":
                    _, backend, device, note = event
                    self.active_compute = (backend, device)
                    self._update_compute_label(selected=True)
                    if note: self.progress_panel.append(note)
                elif kind == "compute_workers":
                    self.compute_workers = event[1]
                    self._update_compute_label()
                    self.progress_panel.append(f"Page workers: {event[1]}")
                elif kind == "compute_runtime":
                    self.active_compute = (event[1], event[2])
                    self._update_compute_label()
                elif kind == "log": self.progress_panel.append(event[1])
                elif kind == "done":
                    _, path, count = event
                    self._finish(); self.progress_panel.output_path = path
                    self.progress_panel.bar.set(1); self.progress_panel.status.set(f"Complete · {count} pages exported and verified")
                    self.progress_panel.append(f"Created {path}")
                    self.progress_panel.open_pdf_button.configure(state="normal")
                    self.progress_panel.open_folder_button.configure(state="normal")
                    self._show_first_output_page(path)
                elif kind == "cancelled":
                    self._finish(); self.progress_panel.status.set("Cancelled"); self.progress_panel.append("Cancelled; temporary files were removed.")
                elif kind == "error":
                    self._finish(); self.progress_panel.status.set("Failed"); self.progress_panel.append("ERROR: " + event[1])
                    messagebox.showerror("Processing failed", event[1])
        except queue.Empty:
            pass
        self.after(100, self._poll_events)

    def _update_compute_label(self, selected: bool = False) -> None:
        """Show the selected active device and effective page-worker count."""
        backend, device = self.active_compute
        if backend == "CPU":
            label = f"Active: CPU ({self.compute_workers} workers)"
        elif selected:
            label = f"Selected: {device} ({backend}); waiting for first accelerated operation"
        else:
            label = f"Active: {device} ({backend})"
        self.progress_panel.compute_status.set(label)

    def _finish(self):
        self.progress_panel.start_button.configure(state="normal")
        self.progress_panel.cancel_button.configure(state="disabled")

    def _show_first_output_page(self, path):
        try:
            import pymupdf as fitz
            import numpy as np
            with fitz.open(path) as document:
                pixmap = document[0].get_pixmap(matrix=fitz.Matrix(1.4, 1.4), colorspace=fitz.csGRAY, alpha=False)
                self.preview.display(1, np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width))
        except Exception as error:
            self.progress_panel.append(f"Could not refresh output preview: {error}")

    def _save_settings(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON settings", "*.json")])
        if path:
            try: save_settings(self.settings_panel.current_settings(), path)
            except OSError as error: messagebox.showerror("Settings save failed", str(error))

    def _load_settings(self):
        path = filedialog.askopenfilename(filetypes=[("JSON settings", "*.json")])
        if path:
            try: self.settings_panel.set_settings(load_settings(path))
            except (OSError, ValueError, TypeError) as error: messagebox.showerror("Settings load failed", str(error))


def launch_gui() -> None:
    """Create and run the desktop application."""
    MainWindow().mainloop()
