"""Before/after image preview with page navigation and fit-to-panel scaling."""
import customtkinter as ctk
import pymupdf as fitz
import numpy as np
from PIL import Image

from scanner_cleaner.io.image_io import read_gray


class PreviewPanel(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(master)
        self.before_image = self.after_image = None
        self.zoomed = False
        self.index = 0; self.paths = []; self.mode = "PDF File"
        self.panels = []
        for column, title in enumerate(("Before", "After preview")):
            ctk.CTkLabel(self, text=title, font=ctk.CTkFont(size=15, weight="bold")).grid(row=0, column=column, pady=7)
            panel = ctk.CTkLabel(self, text="Select an input", fg_color=("#f1f5f9", "#202938"), corner_radius=8)
            panel.grid(row=1, column=column, sticky="nsew", padx=6, pady=4); self.panels.append(panel)
        self.grid_columnconfigure((0, 1), weight=1); self.grid_rowconfigure(1, weight=1)
        self.page_label = ctk.CTkLabel(self, text="Page — / —"); self.page_label.grid(row=2, column=0, columnspan=2, pady=4)

    def set_source(self, mode: str, paths: list[str]):
        self.mode, self.paths, self.index = mode, paths, 0
        self.show_source()

    def show_source(self):
        if not self.paths: return None
        self.page_label.configure(text=f"Page {self.index + 1} / {self.page_count()}")
        if self.mode == "Images / Folder": return read_gray(self.paths[self.index])
        with fitz.open(self.paths[0]) as document:
            pixmap = document[self.index].get_pixmap(matrix=fitz.Matrix(1.5, 1.5), colorspace=fitz.csGRAY, alpha=False)
            return np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width)

    def page_count(self):
        if not self.paths: return 0
        if self.mode == "Images / Folder": return len(self.paths)
        with fitz.open(self.paths[0]) as document: return document.page_count

    def navigate(self, delta: int):
        if self.page_count(): self.index = (self.index + delta) % self.page_count()
        return self.show_source()

    def display(self, panel_index: int, array: np.ndarray):
        bounds = (900, 820) if self.zoomed else (550, 500)
        image = Image.fromarray(array); image.thumbnail(bounds, Image.Resampling.LANCZOS)
        preview = ctk.CTkImage(light_image=image, dark_image=image, size=image.size)
        self.panels[panel_index].configure(image=preview, text="")
        if panel_index == 0: self.before_image = preview
        else: self.after_image = preview

    def clear(self):
        """Forget source paths and clear both preview panes."""
        self.paths = []
        self.index = 0
        self.page_label.configure(text="Page — / —")
        for panel, text in zip(self.panels, ("Select an input", "Preview will appear here")):
            panel.configure(image=None, text=text)

    def toggle_zoom(self) -> bool:
        """Toggle preview between fit and enlarged view; return the new zoom state."""
        self.zoomed = not self.zoomed
        return self.zoomed
