"""OMap-Mac V4: optical-mapping analysis for MiCAM ULTIMA .rsd recordings.

Analyses action-potential duration (APD) and calcium-transient parameters
from SciMedia MiCAM ULTIMA / MiCAM05 optical-mapping data on macOS.

V2 applies the dark interface theme (``omap/ui/omap_theme.qss``); the
analysis is unchanged from V1 and produces identical numbers.
"""

from .rsd_io import (
    Recording, DualRecording, load_recording, find_channel_pair,
    list_recordings, guess_vm_ca, parse_header,
)
from .preprocess import PreprocessOptions, Processed, preprocess
from . import analysis

__version__ = "3.0.0"

__all__ = [
    "Recording", "DualRecording", "load_recording", "find_channel_pair",
    "list_recordings", "guess_vm_ca", "parse_header",
    "PreprocessOptions", "Processed", "preprocess", "analysis",
]
