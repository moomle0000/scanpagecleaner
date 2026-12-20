"""Input mode, source chooser, and destination controls."""
from pathlib import Path
from tkinter import filedialog

import customtkinter as ctk


class InputPanel(ctk.CTkFrame):
    def __init__(self, master, on_change):
        super().__init__(master)
        self.on_change = on_change
        self.mode = ctk.StringVar(value="PDF File")
        self.paths: list[str] = []
        self.output = ctk.StringVar()
        self.summary = ctk.StringVar(value="Choose a source file or folder.")
        ctk.CTkLabel(self, text="INPUT", font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=12, pady=(10, 4))
        row = ctk.CTkFrame(self, fg_color="transparent"); row.pack(fill="x", padx=8)
        for mode in ("PDF File", "Images / Folder"):
            ctk.CTkRadioButton(row, text=mode, variable=self.mode, value=mode,
                               command=self._mode_changed).pack(side="left", padx=4)
        ctk.CTkButton(self, text="Choose input…", command=self.choose).pack(fill="x", padx=12, pady=8)
        ctk.CTkLabel(self, textvariable=self.summary, wraplength=315, justify="left").pack(anchor="w", padx=12, pady=4)
        self.dpi = ctk.IntVar(value=250)
        self.dpi_frame = ctk.CTkFrame(self, fg_color="transparent"); self.dpi_frame.pack(fill="x", padx=12)
        ctk.CTkLabel(self.dpi_frame, text="PDF render DPI").pack(side="left")
        ctk.CTkEntry(self.dpi_frame, textvariable=self.dpi, width=70).pack(side="right")
        ctk.CTkLabel(self, text="OUTPUT PDF", font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=12, pady=(10, 4))
        output_row = ctk.CTkFrame(self, fg_color="transparent"); output_row.pack(fill="x", padx=10)
        ctk.CTkEntry(output_row, textvariable=self.output).pack(side="left", fill="x", expand=True)
        ctk.CTkButton(output_row, text="…", width=36, command=self.choose_output).pack(side="right", padx=(5, 0))
        self.keep = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(self, text="Keep intermediate PNG images", variable=self.keep).pack(anchor="w", padx=12, pady=8)

    def _mode_changed(self):
        if self.mode.get() == "PDF File": self.dpi_frame.pack(fill="x", padx=12)
        else: self.dpi_frame.pack_forget()
        self.paths.clear(); self.output.set(""); self.summary.set("Choose a source file or folder."); self.on_change()

    def choose(self):
        if self.mode.get() == "PDF File":
            path = filedialog.askopenfilename(filetypes=[("PDF", "*.pdf")])
            if not path: return
            self.paths = [path]
            self.output.set(str(Path(path).with_name(Path(path).stem + "_cleaned.pdf")))
            self.summary.set(Path(path).name)
        else:
            from tkinter import messagebox
            folder = messagebox.askyesnocancel("Choose images", "Yes: choose a folder. No: choose image files.")
            if folder is None: return
            if folder:
                selected = filedialog.askdirectory()
                from scanner_cleaner.io.pdf_io import discover_images
                self.paths = discover_images([selected]) if selected else []
            else:
                selected = filedialog.askopenfilenames(filetypes=[("Images", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp")])
                from scanner_cleaner.io.pdf_io import discover_images
                self.paths = discover_images(selected)
            if not self.paths: return
            parent = Path(self.paths[0]).parent
            self.output.set(str(parent / f"{parent.name}_cleaned.pdf"))
            self.summary.set(f"{len(self.paths)} naturally sorted images\n{Path(self.paths[0]).name} … {Path(self.paths[-1]).name}")
        self.on_change()

    def choose_output(self):
        path = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=[("PDF", "*.pdf")])
        if path: self.output.set(path)

    def input_mode(self) -> str: return self.mode.get()
