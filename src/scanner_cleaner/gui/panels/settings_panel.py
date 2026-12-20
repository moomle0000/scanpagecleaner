"""Preset selector and compact processing tuning controls."""
import customtkinter as ctk

from scanner_cleaner.config.presets import PRESETS
from scanner_cleaner.config.settings import PipelineSettings

STAGE_FIELDS = {
    "Deskew": "deskew", "Scanner Edge & Streak Removal (Pass 1)": "scanner_pass1",
    "Background Normalization & Shadow Removal": "background",
    "Scanner Edge & Streak Removal (Pass 2)": "scanner_pass2",
    "Smart Dust, Dots & Blemish Removal": "dust",
    "Safe Content Crop & Uniform Canvas Centering": "crop",
}


class SettingsPanel(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(master)
        self.preset = ctk.StringVar(value="Songbook / Tables")
        self.settings = PRESETS[self.preset.get()]
        ctk.CTkLabel(self, text="CLEANUP SETTINGS", font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=10, pady=(8, 4))
        ctk.CTkOptionMenu(self, variable=self.preset, values=list(PRESETS), command=self._select_preset).pack(fill="x", padx=10, pady=4)
        ctk.CTkLabel(self, text="PERFORMANCE / COMPUTE", font=ctk.CTkFont(weight="bold")).pack(anchor="w", padx=10, pady=(8, 2))
        self.backend_values = {
            "Auto": "auto",
            "GPU - OpenCL (Intel/NVIDIA/AMD)": "opencl",
            "GPU - CUDA (NVIDIA)": "cuda",
            "CPU Multi-Core": "cpu",
        }
        self.backend_labels = {value: label for label, value in self.backend_values.items()}
        self.backend = ctk.StringVar(value=self.backend_labels[self.settings.compute_backend])
        ctk.CTkOptionMenu(self, variable=self.backend, values=list(self.backend_values)).pack(fill="x", padx=10, pady=3)
        worker_row = ctk.CTkFrame(self, fg_color="transparent")
        worker_row.pack(fill="x", padx=10, pady=2)
        ctk.CTkLabel(worker_row, text="Workers (0 = auto)").pack(side="left")
        self.workers = ctk.StringVar(value="0")
        ctk.CTkEntry(worker_row, textvariable=self.workers, width=60).pack(side="right")
        self.stage_vars = {}
        for label, field in STAGE_FIELDS.items():
            value = ctk.BooleanVar(value=getattr(self.settings, field)); self.stage_vars[label] = value
            ctk.CTkCheckBox(self, text=label, variable=value, font=ctk.CTkFont(size=12)).pack(anchor="w", padx=10, pady=3)
        self.speck = ctk.IntVar(value=self.settings.speck_sensitivity)
        ctk.CTkLabel(self, text="Dust sensitivity").pack(anchor="w", padx=10, pady=(6, 0))
        ctk.CTkSlider(self, from_=0, to=16, number_of_steps=16, variable=self.speck).pack(fill="x", padx=10, pady=4)
        self.denoise = ctk.BooleanVar(value=False); self.sharpen = ctk.BooleanVar(value=False); self.sauvola = ctk.BooleanVar(value=False)
        for title, variable in (("Gentle denoise", self.denoise), ("Subtle ink sharpening", self.sharpen), ("Adaptive B&W (Sauvola)", self.sauvola)):
            ctk.CTkCheckBox(self, text=title, variable=variable).pack(anchor="w", padx=10, pady=2)
        self.remove_blank = ctk.BooleanVar(value=self.settings.remove_blank_pages)
        ctk.CTkCheckBox(self, text="Remove blank pages (≥96% empty)", variable=self.remove_blank).pack(anchor="w", padx=10, pady=2)

    def _select_preset(self, name):
        self.settings = PRESETS[name]
        for label, field in STAGE_FIELDS.items(): self.stage_vars[label].set(getattr(self.settings, field))
        self.speck.set(self.settings.speck_sensitivity)
        self.denoise.set(self.settings.denoise); self.sharpen.set(self.settings.sharpen); self.sauvola.set(self.settings.sauvola)
        self.remove_blank.set(self.settings.remove_blank_pages)

    def current_settings(self) -> PipelineSettings:
        values = self.settings.to_dict()
        values["preset"] = self.preset.get()
        values["compute_backend"] = self.backend_values[self.backend.get()]
        try:
            values["max_workers"] = max(0, int(self.workers.get()))
        except ValueError:
            values["max_workers"] = 0
        for label, field in STAGE_FIELDS.items(): values[field] = bool(self.stage_vars[label].get())
        values.update(speck_sensitivity=int(self.speck.get()), denoise=self.denoise.get(),
                      sharpen=self.sharpen.get(), sauvola=self.sauvola.get(),
                      remove_blank_pages=bool(self.remove_blank.get()))
        return PipelineSettings(**values)

    def set_settings(self, settings: PipelineSettings):
        self.settings = settings
        if settings.preset in PRESETS: self.preset.set(settings.preset)
        self.backend.set(self.backend_labels.get(settings.compute_backend, "Auto"))
        self.workers.set(str(settings.max_workers))
        for label, field in STAGE_FIELDS.items(): self.stage_vars[label].set(getattr(settings, field))
        self.speck.set(settings.speck_sensitivity); self.denoise.set(settings.denoise)
        self.sharpen.set(settings.sharpen); self.sauvola.set(settings.sauvola)
        self.remove_blank.set(settings.remove_blank_pages)
