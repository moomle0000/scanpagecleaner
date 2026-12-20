"""Named quality presets."""
from .settings import PipelineSettings

PRESETS = {
    "Songbook / Tables": PipelineSettings(),
    "Text Document": PipelineSettings(low_cut=78, high_cut=218, speck_sensitivity=8),
    "Light Touch": PipelineSettings(scanner_pass2=False, low_cut=45, high_cut=238,
                                     speck_sensitivity=2, padding=45),
    "Deep Clean": PipelineSettings(low_cut=85, high_cut=215, speck_sensitivity=12,
                                   denoise=True, sharpen=True),
}
