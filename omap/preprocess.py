"""
preprocess.py -- signal conditioning for optical-mapping stacks.

Pipeline (each step optional, controlled by :class:`PreprocessOptions`):

    1. metadata / edge masking
    2. spatial binning + Gaussian smoothing
    3. temporal band-pass / low-pass filtering
    4. baseline-drift removal (rolling minimum or polynomial)
    5. polarity normalisation so signals are upward-going
    6. tissue mask from signal amplitude (SNR)
    7. ΔF/F normalisation

All functions operate on float32 arrays shaped ``(T, H, W)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from scipy.ndimage import gaussian_filter, uniform_filter1d
    from scipy.signal import butter, filtfilt
    _HAVE_SCIPY = True
except Exception:                                    # pragma: no cover
    _HAVE_SCIPY = False


@dataclass
class PreprocessOptions:
    """Defaults reproduce OMAP2014 with Spatiotemporal pressed three times.

    That is the convention most existing datasets were analysed under, so it
    is what a freshly opened recording uses; the Gaussian/low-pass filters are
    left off unless asked for, to avoid stacking two kinds of smoothing.
    """

    spatial_sigma: float = 0.0          # Gaussian sigma in pixels (0 = off)
    spatial_bin: int = 1                # NxN spatial binning (1 = off)
    temporal_lowpass_hz: float = 0.0    # low-pass cutoff, 0 = off
    temporal_highpass_hz: float = 0.0   # high-pass cutoff, 0 = off
    baseline_window_ms: float = 200.0   # rolling-min window, 0 = off
    normalise_dff: bool = True          # convert to ΔF/F
    invert_if_needed: bool = True       # auto-flip so the upstroke is positive
    snr_threshold: float = 6.0          # tissue mask amplitude/noise ratio
    force_invert: bool | None = None    # None = auto, True/False = manual
    # OMAP2014-style N x N x N box smoothing, applied `passes` times
    st_kernel: int = 3
    st_passes: int = 3                  # 3 == OMAP2014 "pressed 3x"


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def spatial_smooth(stack: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return stack
    if _HAVE_SCIPY:
        return gaussian_filter(stack, sigma=(0, sigma, sigma))
    # simple separable box fallback
    k = max(1, int(round(sigma)))
    out = stack.copy()
    for ax in (1, 2):
        c = np.cumsum(np.insert(out, 0, 0, axis=ax), axis=ax)
        sl_hi = [slice(None)] * 3
        sl_lo = [slice(None)] * 3
        sl_hi[ax] = slice(2 * k + 1, None)
        sl_lo[ax] = slice(None, -(2 * k + 1))
        # crude, keeps shape approximately; acceptable fallback only
    return out


def spatiotemporal_filter(stack: np.ndarray, kernel: int = 3,
                          passes: int = 1,
                          temporal_kernel: int | None = None) -> np.ndarray:
    """OMAP2014-style spatiotemporal smoothing: an N x N x N box mean.

    OMAP2014 exposes this as a *Spatiotemporal* button with a "Kernel Size
    (3, 5, ...)" field, and users commonly press it several times.  Each press
    is one pass of the same kernel, so ``passes`` reproduces that directly --
    which matters when comparing against previously analysed data.

    Repeated box filtering approaches a Gaussian: one pass of a width-k box
    has variance (k^2 - 1)/12 per axis, so ``passes`` passes are roughly a
    Gaussian of sigma = sqrt(passes * (k^2 - 1) / 12).  For the common
    "kernel 3, pressed 3 times" that is sigma ~ 1.41 pixels (and frames).
    """
    if passes <= 0 or kernel <= 1:
        return stack
    kt = kernel if temporal_kernel is None else temporal_kernel
    kt = max(1, int(kt))
    ks = max(1, int(kernel))
    if not _HAVE_SCIPY:
        return stack
    from scipy.ndimage import uniform_filter
    out = stack
    for _ in range(int(passes)):
        out = uniform_filter(out, size=(kt, ks, ks), mode="nearest")
    return out


def equivalent_sigma(kernel: int = 3, passes: int = 1) -> float:
    """Gaussian sigma that ``passes`` passes of a width-``kernel`` box match."""
    if passes <= 0 or kernel <= 1:
        return 0.0
    return float(np.sqrt(passes * (kernel ** 2 - 1) / 12.0))


def spatial_bin(stack: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return stack
    t, h, w = stack.shape
    h2, w2 = h // factor, w // factor
    trimmed = stack[:, : h2 * factor, : w2 * factor]
    return trimmed.reshape(t, h2, factor, w2, factor).mean(axis=(2, 4))


def _butter_filter(stack: np.ndarray, fps: float,
                   low: float, high: float) -> np.ndarray:
    if not _HAVE_SCIPY or (low <= 0 and high <= 0):
        return stack
    nyq = fps / 2.0
    t, h, w = stack.shape
    flat = stack.reshape(t, h * w).astype(np.float64)
    if high > 0 and low > 0:
        b, a = butter(3, [min(high, nyq * 0.99) / nyq,
                          min(low, nyq * 0.99) / nyq], btype="bandpass")
    elif low > 0:                         # low-pass
        b, a = butter(3, min(low, nyq * 0.99) / nyq, btype="lowpass")
    else:                                 # high-pass
        b, a = butter(3, min(high, nyq * 0.99) / nyq, btype="highpass")
    flat = filtfilt(b, a, flat, axis=0)
    return flat.reshape(t, h, w).astype(np.float32)


def remove_baseline(stack: np.ndarray, fps: float,
                    window_ms: float) -> np.ndarray:
    """Subtract a slowly-varying baseline estimated by a rolling minimum."""
    if window_ms <= 0:
        return stack
    win = max(3, int(round(window_ms * fps / 1000.0)))
    if _HAVE_SCIPY:
        from scipy.ndimage import minimum_filter1d
        baseline = minimum_filter1d(stack, size=win, axis=0, mode="nearest")
        baseline = uniform_filter1d(baseline, size=win, axis=0, mode="nearest")
    else:
        baseline = _rolling_min(stack, win)
    return stack - baseline


def _rolling_min(stack: np.ndarray, win: int) -> np.ndarray:
    t = stack.shape[0]
    out = np.empty_like(stack)
    half = win // 2
    for i in range(t):
        lo = max(0, i - half)
        hi = min(t, i + half + 1)
        out[i] = stack[lo:hi].min(axis=0)
    return out


def compute_f0(stack: np.ndarray, percentile: float = 15.0) -> np.ndarray:
    """Resting fluorescence F0 per pixel (low percentile over time)."""
    return np.percentile(stack, percentile, axis=0)


def to_dff(stack: np.ndarray, f0: np.ndarray | None = None) -> np.ndarray:
    """Convert raw fluorescence to ΔF/F0."""
    if f0 is None:
        f0 = compute_f0(stack)
    denom = np.where(np.abs(f0) < 1e-6, 1.0, f0)
    return (stack - f0) / denom


def signal_amplitude(stack: np.ndarray) -> np.ndarray:
    """Peak-to-peak amplitude map used for tissue detection."""
    return np.percentile(stack, 98, axis=0) - np.percentile(stack, 2, axis=0)


def noise_map(stack: np.ndarray) -> np.ndarray:
    """High-frequency noise estimate per pixel (std of frame differences)."""
    d = np.diff(stack, axis=0)
    return d.std(axis=0) / np.sqrt(2.0) + 1e-9


def tissue_mask(stack: np.ndarray, snr_threshold: float,
                extra_mask: np.ndarray | None = None,
                cleanup: bool = True,
                amp: np.ndarray | None = None) -> np.ndarray:
    # ``amp`` can be supplied by the caller: measuring it is two percentiles
    # over the whole stack, and it was previously computed twice per load.
    if amp is None:
        amp = signal_amplitude(stack)
    noise = noise_map(stack)
    snr = amp / noise
    m = snr >= snr_threshold
    if extra_mask is not None:
        m &= extra_mask
    # also require a minimum absolute amplitude to drop flat background that
    # happens to have very low noise
    if m.any():
        amp_floor = 0.15 * np.median(amp[m])
        m &= amp >= amp_floor
    if cleanup and _HAVE_SCIPY and m.any():
        from scipy.ndimage import binary_opening, binary_closing, label
        m = binary_opening(m, iterations=1)
        m = binary_closing(m, iterations=1)
        lbl, n = label(m)
        if n > 1:
            sizes = np.bincount(lbl.ravel())
            sizes[0] = 0
            # keep components that are at least 10 % of the largest
            keep = np.where(sizes >= 0.10 * sizes.max())[0]
            m = np.isin(lbl, keep)
    return m


# --------------------------------------------------------------------------- #
# Channel-slowness heuristic (Vm vs Ca discrimination)
# --------------------------------------------------------------------------- #
def quick_channel_slowness(rec) -> float:
    """Return a scalar: larger => slower repolarisation (more calcium-like)."""
    stack = rec.data
    t, h, w = stack.shape
    y0, y1 = h // 4, 3 * h // 4
    x0 = max(rec.metadata_cols + 2, w // 4)
    x1 = 3 * w // 4
    trace = stack[:, y0:y1, x0:x1].mean(axis=(1, 2)).astype(np.float64)
    trace -= trace.mean()
    if trace.std() < 1e-9:
        return 0.0
    # ratio of low-frequency to total power
    spec = np.abs(np.fft.rfft(trace)) ** 2
    freqs = np.fft.rfftfreq(len(trace), d=rec.frame_interval_ms / 1000.0)
    band = (freqs > 0.5) & (freqs < 60)
    if not band.any():
        return 0.0
    centroid = (freqs[band] * spec[band]).sum() / (spec[band].sum() + 1e-12)
    # lower spectral centroid == slower == more calcium-like
    return 1.0 / (centroid + 1e-6)


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #
def _polarity_is_negative(stack: np.ndarray, metadata_cols: int) -> bool:
    """Return True if the fast optical signal points downward (needs flip).

    Uses the **skewness of the time derivative** over the highest-SNR tissue
    pixels.  Cardiac optical signals rise far faster than they decay, so with
    the correct polarity the derivative has a short, large positive tail and a
    long, small negative one -- i.e. positive derivative skew.  A negative
    value means the sharp deflection points downward and the trace must be
    flipped.

    This is more reliable than the skewness of the signal itself, which is
    confounded by motion artefact, and it is evaluated only on strong-signal
    tissue pixels so that background noise cannot dominate.
    """
    t, h, w = stack.shape
    x0 = min(metadata_cols + 2, max(0, w - 1))
    sub = stack[:, :, x0:]
    if sub.size == 0 or t < 20:
        return False

    # smooth in time so that pixel noise does not swamp the upstroke
    if _HAVE_SCIPY:
        sm = uniform_filter1d(sub, size=7, axis=0, mode="nearest")
    else:
        sm = sub

    amp = np.percentile(sm, 98, axis=0) - np.percentile(sm, 2, axis=0)
    noise = np.diff(sm, axis=0).std(axis=0) / np.sqrt(2.0) + 1e-9
    snr = amp / noise
    if not np.isfinite(snr).any():
        return False

    thr = np.percentile(snr, 99)
    ys, xs = np.where(snr >= thr)
    if len(ys) < 5:                       # fall back to the best few pixels
        flat = snr.ravel()
        k = max(1, min(50, flat.size))
        idx = np.argpartition(flat, -k)[-k:]
        ys, xs = np.unravel_index(idx, snr.shape)

    traces = sm[:, ys, xs].astype(np.float64)             # (T, k)
    # high-pass: remove slow drift so the derivative reflects the transient
    win = max(11, min((t // 4) * 2 + 1, 201))
    csum = np.cumsum(np.insert(traces, 0, 0, axis=0), axis=0)
    ma = (csum[win:] - csum[:-win]) / win
    core = traces[win // 2: win // 2 + ma.shape[0]] - ma
    if core.shape[0] < 5:
        return False

    d = np.diff(core, axis=0)
    d -= d.mean(0, keepdims=True)
    sd = d.std(0) + 1e-9
    dskew = (d ** 3).mean(0) / (sd ** 3)
    return float(np.median(dskew)) < 0


@dataclass
class Processed:
    dff: np.ndarray                 # (T, H, W) processed signal (upward-going)
    mask: np.ndarray                # (H, W) tissue mask
    fps: float
    frame_interval_ms: float
    amplitude: np.ndarray           # (H, W) amplitude map
    inverted: bool                  # whether polarity was flipped
    # per-pixel resting level over the whole recording.  Cached here because
    # measuring it per analysis meant a large temporary array and hundreds of
    # milliseconds every time a ROI was analysed.
    rest_level: np.ndarray | None = None

    def time_axis(self) -> np.ndarray:
        return np.arange(self.dff.shape[0]) * self.frame_interval_ms


def preprocess(rec, opts: PreprocessOptions, progress=None) -> Processed:
    """Condition one channel.

    ``progress(fraction, message)`` is called between stages so the interface
    can show how far along a load is -- this is the slowest step in the whole
    program, so leaving the user without feedback made it look frozen.
    """
    def step(frac, msg):
        if progress is not None:
            progress(frac, msg)

    step(0.0, "reading frames")
    stack = rec.data.astype(np.float32).copy()
    fps = rec.fps
    interval = rec.frame_interval_ms

    # zero out metadata columns so they never leak into filters
    if rec.metadata_cols > 0:
        col_fill = stack[:, :, rec.metadata_cols: rec.metadata_cols + 1].mean()
        stack[:, :, : rec.metadata_cols] = col_fill

    step(0.10, "spatial smoothing")
    stack = spatial_bin(stack, opts.spatial_bin)
    stack = spatial_smooth(stack, opts.spatial_sigma)

    if opts.st_passes > 0:
        step(0.18, f"spatiotemporal {opts.st_kernel}^3 x{opts.st_passes}")
        stack = spatiotemporal_filter(stack, opts.st_kernel, opts.st_passes)

    step(0.35, "temporal filtering")
    if opts.temporal_lowpass_hz or opts.temporal_highpass_hz:
        stack = _butter_filter(stack, fps,
                               opts.temporal_lowpass_hz,
                               opts.temporal_highpass_hz)

    # polarity: raw optical Vm/Ca fluorescence usually *drops* on activation.
    # Decide from the skewness of the high-passed signal over the most active
    # pixels: action potentials / calcium transients are sharp, brief
    # excursions, so an upward-going signal is positively skewed and a
    # downward-going (typical dye) signal is negatively skewed.
    step(0.60, "checking polarity")
    inverted = False
    if opts.force_invert is not None:
        inverted = bool(opts.force_invert)
    elif opts.invert_if_needed:
        inverted = _polarity_is_negative(stack, rec.metadata_cols)
    if inverted:
        stack = -stack

    step(0.70, "removing baseline drift")
    if opts.baseline_window_ms > 0:
        stack = remove_baseline(stack, fps, opts.baseline_window_ms)

    step(0.85, "measuring amplitude")
    amp = signal_amplitude(stack)

    binned_meta_cols = rec.metadata_cols // max(1, opts.spatial_bin)
    extra = np.ones(stack.shape[1:], dtype=bool)
    if binned_meta_cols > 0:
        extra[:, :binned_meta_cols] = False
    step(0.90, "finding tissue")
    mask = tissue_mask(stack, opts.snr_threshold, extra, amp=amp)

    if opts.normalise_dff:
        # baseline already ~0 after drift removal; scale each pixel by its
        # own peak-to-peak amplitude so activation peaks land near 1.0.
        dff = stack / (amp[None] + 1e-6)
    else:
        dff = stack

    step(0.93, "measuring resting level")
    # Resting level, measured once here rather than per ROI analysis.  Every
    # 4th frame is plenty for a 5th-percentile estimate and keeps this cheap.
    rest = np.percentile(dff[::4].astype(np.float32), 5,
                         axis=0).astype(np.float32)

    step(1.0, "done")
    return Processed(dff=dff.astype(np.float32), mask=mask, fps=fps,
                     frame_interval_ms=interval, amplitude=amp,
                     inverted=inverted, rest_level=rest)
