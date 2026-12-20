"""Ordered stage checklist and live status labels."""
import customtkinter as ctk

from scanner_cleaner.core.page_layout import LAYOUT_STEP
from scanner_cleaner.core.pipeline import STEP_NAMES


class StepsPanel(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(master)
        ctk.CTkLabel(self, text="ORDERED PIPELINE", font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=10, pady=7)
        self.labels = {}
        for name in ["Load Input / Extract PDF Pages", *STEP_NAMES, LAYOUT_STEP, "Export Final PDF"]:
            row = ctk.CTkFrame(self, fg_color="transparent"); row.pack(fill="x", padx=5, pady=2)
            ctk.CTkLabel(row, text=name, anchor="w", wraplength=240, justify="left").pack(side="left", fill="x", expand=True)
            status = ctk.CTkLabel(row, text="Pending", width=58); status.pack(side="right")
            self.labels[name] = status

    def set_status(self, step: str, state: str):
        colors = {"Pending": ("#64748b", "#94a3b8"), "Running": ("#b7791f", "#e6a23c"),
                  "Done": ("#25865c", "#46c78d"), "Skipped": ("#64748b", "#94a3b8")}
        if step in self.labels:
            self.labels[step].configure(text=state, text_color=colors.get(state, "#64748b"))

    def reset(self):
        for label in self.labels.values(): label.configure(text="Pending", text_color=("#64748b", "#94a3b8"))
