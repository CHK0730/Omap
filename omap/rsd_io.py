"""
rsd_io.py -- Reader for SciMedia MiCAM ULTIMA / MiCAM05 optical-mapping data.

A recording is described by a text header (.rsh) that lists a reference
image (.rsm) and a sequence of raw data blocks (.rsd).  All image data is
stored as little-endian signed 16-bit integers.

Header fields that matter
-------------------------
    DataXsize   bytes per image row  ->  width  = DataXsize // 2
    DataYsize   image height (rows)  ->  height = DataYsize
    frame_number   total number of frames across all .rsd blocks
    sample_time    milliseconds per frame (e.g. "1.00 msec")
    dual_cam       non-zero for dual-camera (voltage + calcium) recordings
    cam2_mirror    1 -> camera-B image is left-right mirrored vs camera-A

Dual-camera layout
------------------
The two cameras are written as *separate* base names that share the same
acquisition_date and differ only by a trailing letter, e.g.::

    MC050809-000A.rsh   (camera A)
    MC050809-000B.rsh   (camera B)

One camera records transmembrane voltage (Vm), the other intracellular
calcium (Ca).  ``load_recording`` returns a :class:`Recording` for a single
base name; :func:`find_channel_pair` locates the matching A/B partner.

Embedded metadata
-----------------
The left-most few columns of every frame hold an embedded frame counter /
timestamp (a saw-tooth ramp), not tissue signal.  ``metadata_cols`` marks how
many columns to ignore; downstream masking uses it.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np

# Columns on the left edge that hold the embedded timestamp/counter.
DEFAULT_METADATA_COLS = 8


@dataclass
class Recording:
    """A single-camera optical-mapping recording."""

    base: str                       # full path without the trailing "(n).rsd"
    name: str                       # base file name, e.g. "MC050809-000A"
    header: dict                    # raw header key -> value (strings)
    width: int
    height: int
    frame_interval_ms: float        # milliseconds between frames
    data: np.ndarray                # (T, H, W) float32
    reference: np.ndarray | None    # (H, W) reference image, or None
    channel_letter: str = ""        # "A" / "B" / ""
    metadata_cols: int = DEFAULT_METADATA_COLS
    dual_cam: bool = False
    cam2_mirror: bool = False

    @property
    def n_frames(self) -> int:
        return int(self.data.shape[0])

    @property
    def duration_ms(self) -> float:
        return self.n_frames * self.frame_interval_ms

    @property
    def fps(self) -> float:
        return 1000.0 / self.frame_interval_ms

    def time_axis(self) -> np.ndarray:
        return np.arange(self.n_frames) * self.frame_interval_ms

    def tissue_mask_columns(self) -> np.ndarray:
        """Boolean (H, W) mask that removes the metadata columns."""
        m = np.ones((self.height, self.width), dtype=bool)
        if self.metadata_cols > 0:
            m[:, : self.metadata_cols] = False
        return m


# --------------------------------------------------------------------------- #
# Header parsing
# --------------------------------------------------------------------------- #
def _read_text(path: str) -> str:
    with open(path, "rb") as fh:
        raw = fh.read()
    # headers are ASCII with CR/LF line endings
    return raw.decode("latin-1")


def parse_header(rsh_path: str) -> dict:
    """Parse a .rsh header file into a dict, plus a ``_files`` list."""
    text = _read_text(rsh_path)
    header: dict = {}
    files: list[str] = []
    in_list = False
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith("data-file-list"):
            in_list = True
            continue
        if in_list:
            files.append(line)
            continue
        if line.startswith("//"):
            header["_comment"] = line[2:].strip()
            continue
        if "=" in line:
            key, _, val = line.partition("=")
            header[key.strip()] = val.strip()
    header["_files"] = files
    return header


def _num(text: str) -> float:
    m = re.search(r"[-+]?\d*\.?\d+", text)
    return float(m.group()) if m else 0.0


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_recording(rsh_path: str,
                   metadata_cols: int = DEFAULT_METADATA_COLS,
                   max_frames: int | None = None) -> Recording:
    """Load a recording from its .rsh header path.

    Parameters
    ----------
    rsh_path
        Path to the ``.rsh`` header file.
    metadata_cols
        Number of left-edge columns to flag as embedded metadata.
    max_frames
        If given, stop after this many frames (useful for quick previews).
    """
    rsh_path = os.path.abspath(rsh_path)
    folder = os.path.dirname(rsh_path)
    header = parse_header(rsh_path)

    width = int(_num(header.get("DataXsize", "0"))) // 2
    height = int(_num(header.get("DataYsize", "0")))
    if width <= 0 or height <= 0:
        raise ValueError(f"Bad image dimensions in {rsh_path}: "
                         f"DataXsize={header.get('DataXsize')} "
                         f"DataYsize={header.get('DataYsize')}")

    frame_interval = _num(header.get("sample_time", "1")) or 1.0
    dual_cam = int(_num(header.get("dual_cam", "0"))) != 0
    cam2_mirror = int(_num(header.get("cam2_mirror", "0"))) != 0

    frame_px = width * height
    rsm_files = [f for f in header["_files"] if f.lower().endswith(".rsm")]
    rsd_files = [f for f in header["_files"] if f.lower().endswith(".rsd")]

    # Reference image
    reference = None
    if rsm_files:
        rsm_path = os.path.join(folder, rsm_files[0])
        if os.path.exists(rsm_path):
            ref = np.fromfile(rsm_path, dtype="<i2")
            if ref.size >= frame_px:
                reference = ref[:frame_px].reshape(height, width).astype(np.float32)

    # Data blocks
    chunks: list[np.ndarray] = []
    total = 0
    for fname in rsd_files:
        path = os.path.join(folder, fname)
        if not os.path.exists(path):
            continue
        raw = np.fromfile(path, dtype="<i2")
        n = raw.size // frame_px
        if n == 0:
            continue
        block = raw[: n * frame_px].reshape(n, height, width)
        chunks.append(block)
        total += n
        if max_frames is not None and total >= max_frames:
            break

    if not chunks:
        raise ValueError(f"No .rsd data found for {rsh_path}")

    data = np.concatenate(chunks, axis=0).astype(np.float32)
    if max_frames is not None:
        data = data[:max_frames]

    name = os.path.splitext(os.path.basename(rsh_path))[0]
    letter = name[-1] if name and name[-1] in "AB" else ""

    return Recording(
        base=os.path.join(folder, name),
        name=name,
        header=header,
        width=width,
        height=height,
        frame_interval_ms=frame_interval,
        data=data,
        reference=reference,
        channel_letter=letter,
        metadata_cols=metadata_cols,
        dual_cam=dual_cam,
        cam2_mirror=cam2_mirror,
    )


def find_channel_pair(rsh_path: str) -> str | None:
    """Given one camera's .rsh, return the partner camera's .rsh path.

    Cameras share a base name and differ only by the trailing A/B letter.
    Returns ``None`` if no partner file exists.
    """
    rsh_path = os.path.abspath(rsh_path)
    folder = os.path.dirname(rsh_path)
    name = os.path.splitext(os.path.basename(rsh_path))[0]
    if not name or name[-1] not in "AB":
        return None
    partner_letter = "B" if name[-1] == "A" else "A"
    partner = name[:-1] + partner_letter + ".rsh"
    partner_path = os.path.join(folder, partner)
    return partner_path if os.path.exists(partner_path) else None


def list_recordings(folder: str) -> list[str]:
    """Return sorted .rsh header paths in a folder."""
    out = []
    for f in os.listdir(folder):
        if f.lower().endswith(".rsh"):
            out.append(os.path.join(folder, f))
    return sorted(out)


@dataclass
class DualRecording:
    """A voltage + calcium pair loaded from two cameras."""

    vm: Recording
    ca: Recording
    swapped: bool = False           # True if auto-assignment swapped A/B
    meta: dict = field(default_factory=dict)


def guess_vm_ca(rec_a: Recording, rec_ca: Recording) -> tuple[Recording, Recording]:
    """Heuristically assign (Vm, Ca) to two simultaneous recordings.

    Calcium transients decay markedly more slowly than the action-potential
    repolarisation, so the calcium channel has a larger low-frequency /
    high-frequency power ratio.  We compare the two and label the slower
    channel as calcium.  Manual override is always available in the GUI.
    """
    from .preprocess import quick_channel_slowness

    slow_a = quick_channel_slowness(rec_a)
    slow_b = quick_channel_slowness(rec_ca)
    if slow_a >= slow_b:
        # rec_a is slower -> calcium
        return rec_ca, rec_a
    return rec_a, rec_ca
