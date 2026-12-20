"""Progress bar, activity log, controls, and completed-output actions."""
import os
from pathlib import Path
import customtkinter as ctk


class ProgressPanel(ctk.CTkFrame):
    def __init__(self, master, on_start, on_cancel):
        super().__init__(master)
        self.on_start, self.on_cancel = on_start, on_cancel
        self.status = ctk.StringVar(value="Ready")
        self.bar = ctk.CTkProgressBar(self); self.bar.pack(fill="x", padx=10, pady=(8, 3)); self.bar.set(0)
        ctk.CTkLabel(self, textvariable=self.status, anchor="w").pack(fill="x", padx=10)
        self.compute_status = ctk.StringVar(value="Compute: not selected")
        ctk.CTkLabel(self, textvariable=self.compute_status, anchor="w").pack(fill="x", padx=10)
        self.log = ctk.CTkTextbox(self, height=95); self.log.pack(fill="x", padx=10, pady=5)
        buttons = ctk.CTkFrame(self, fg_color="transparent"); buttons.pack(pady=(0, 7))
        self.start_button = ctk.CTkButton(buttons, text="Start cleaning", command=on_start); self.start_button.pack(side="left", padx=4)
        self.cancel_button = ctk.CTkButton(buttons, text="Cancel", state="disabled", fg_color="#a94343", command=on_cancel); self.cancel_button.pack(side="left", padx=4)
        self.open_pdf_button = ctk.CTkButton(buttons, text="Open PDF", state="disabled", command=self.open_pdf); self.open_pdf_button.pack(side="left", padx=4)
        self.open_folder_button = ctk.CTkButton(buttons, text="Open folder", state="disabled", command=self.open_folder); self.open_folder_button.pack(side="left", padx=4)
        self.output_path = ""

    def append(self, text: str): self.log.insert("end", text + "\n"); self.log.see("end")
    def open_pdf(self):
        if self.output_path and os.path.exists(self.output_path): os.startfile(self.output_path)
    def open_folder(self):
        if self.output_path and os.path.exists(self.output_path): os.startfile(str(Path(self.output_path).parent))
