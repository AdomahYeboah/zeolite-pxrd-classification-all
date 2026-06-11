"""preprocessing module for zeolite PXRD classification."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import savgol_filter, find_peaks_cwt, find_peaks
from ._config import (TTH_GRID, TTH_MIN, TTH_MAX, STEP, N_GRID, FWHM, SIGMA_DEG,
                      SG_WINDOW, SG_ORDER, SNIP_ITER, OVIEDO_WINDOW, OVIEDO_WIDTHS, OVIEDO_NOISE_PCT)
from .simulation import _load_raw_xy

def _antialias_resample(tth_raw, y_raw, tth_out):
    if len(tth_raw) < 8:
        return np.interp(tth_out, tth_raw, y_raw, left=0.0, right=0.0).astype(np.float32)
    raw_step = float(np.median(np.diff(tth_raw)))
    if raw_step >= STEP * 0.75:
        return np.interp(tth_out, tth_raw, y_raw, left=0.0, right=0.0).astype(np.float32)
    decimation = STEP / raw_step
    box_width  = max(3, int(np.ceil(decimation)))
    y_blur     = uniform_filter1d(y_raw.astype(np.float64), size=box_width, mode="nearest")
    y_out      = np.zeros(len(tth_out), dtype=np.float64)
    for i, t in enumerate(tth_out):
        frac = (t - tth_raw[0]) / raw_step
        j0   = int(np.floor(frac))
        ws = wv = 0.0
        for dj in range(-1, 3):
            j = j0 + dj
            if 0 <= j < len(y_blur):
                w   = _lanczos2_kernel(np.array([frac - j]))[0]
                wv += w * y_blur[j]; ws += abs(w)
        y_out[i] = wv / ws if ws > 1e-12 else 0.0
    return np.clip(y_out, 0.0, None).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# [METHOD 1] STOCHASTIC LOW-ANGLE MASKING LAYER
# ══════════════════════════════════════════════════════════════════════════════


def _lanczos2_kernel(x):
    x   = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    mask = np.abs(x) < 2.0
    xm = x[mask]
    with np.errstate(invalid="ignore", divide="ignore"):
        sx  = np.where(xm == 0.0, 1.0, np.sin(np.pi * xm)      / (np.pi * xm))
        sx2 = np.where(xm == 0.0, 1.0, np.sin(np.pi * xm / 2.0) / (np.pi * xm / 2.0))
    out[mask] = sx * sx2
    return out



def _oviedo_peak_extract(y_smooth, window=OVIEDO_WINDOW):
    """
    Apply Oviedo et al. CWT peak extraction with local background subtraction.
    Directly adapted from the exp_data_processing() function in autoXRD.
    """
    n = len(y_smooth)
    out = np.zeros(n, dtype=np.float32)

    try:
        peak_positions = find_peaks_cwt(y_smooth,
                                         widths=OVIEDO_WIDTHS,
                                         noise_perc=OVIEDO_NOISE_PCT)
    except Exception:
        # Fallback: simple peak detection
        peaks, _ = find_peaks(y_smooth, height=y_smooth.max()*0.05,
                               distance=max(2, int(0.3/STEP)))
        peak_positions = peaks.tolist()

    if len(peak_positions) < 2:
        # No peaks found -- return SG-smoothed + normalised
        return y_smooth.astype(np.float32)

    for k in range(len(peak_positions)-1):
        pk = peak_positions[k+1]
        z0 = max(0,   pk - window//2)
        z1 = min(n-1, pk + window//2)
        segment = y_smooth[z0:z1]
        if len(segment) == 0:
            continue
        # Local minimum baseline (lowest 20% of points in window)
        n_base = max(1, len(segment)//5)
        baseline = float(np.partition(segment, n_base-1)[:n_base].max())
        out[z0:z1] = np.maximum(0., segment - baseline)

    return out.astype(np.float32)


def _safe_normalise(y, mode="max"):
    """Normalise; returns zeros if constant. mode: 'max' or 'minmax'."""
    y = np.clip(y, 0, None).astype(np.float32)
    if mode == "minmax":
        lo, hi = y.min(), y.max()
        return ((y - lo) / (hi - lo + 1e-9)).astype(np.float32)
    m = y.max()
    return (y / m).astype(np.float32) if m > 0 else y
# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE 1: raw
# Interpolate to TTH_GRID + max-normalise. No background or smoothing.
# ══════════════════════════════════════════════════════════════════════════════

def _snip_background(y, iterations=SNIP_ITER):
    y_bg = np.log(np.log(np.sqrt(np.abs(y) + 1) + 1) + 1)
    n = len(y_bg)
    for i in range(1, iterations + 1):
        y_new = y_bg.copy()
        for j in range(i, n - i):
            y_new[j] = min(y_bg[j], (y_bg[j - i] + y_bg[j + i]) / 2)
        y_bg = y_new
    y_bg = (np.exp(np.exp(y_bg) - 1) - 1) ** 2 - 1
    return np.clip(y_bg, 0, None).astype(np.float32)



def preprocess_current(path):
    tth_raw, y_raw = _load_raw_xy(path)
    y = _antialias_resample(tth_raw, y_raw, TTH_GRID)
    if len(y) != N_GRID:
        y = np.interp(TTH_GRID, np.linspace(TTH_MIN, TTH_MAX, len(y)), y,
                      left=0., right=0.).astype(np.float32)
    is_const = float(np.ptp(y)) < 0.02 * max(1., float(y.max()))
    y = np.clip(y - _snip_background(y), 0, None)
    y = np.clip(savgol_filter(y, SG_WINDOW, SG_ORDER), 0, None)
    if is_const:
        s = float(y.std())
        if s > 1e-9:
            y = np.clip((y-y.mean())/s*0.10, 0, None)
        return y.astype(np.float32)
    return _safe_normalise(y, "max")


def preprocess_exp(path):
    data = np.loadtxt(path)
    if data.ndim > 1:
        y = _antialias_resample(data[:, 0].astype(np.float64),
                                 data[:, 1].astype(np.float64), TTH_GRID)
    else:
        y = data.astype(np.float32)
    if len(y) != N_GRID:
        y = np.interp(TTH_GRID, np.linspace(TTH_MIN, TTH_MAX, len(y)), y,
                      left=0.0, right=0.0).astype(np.float32)
    is_const = float(np.ptp(y)) < 0.02 * max(1.0, float(y.max()))
    y = np.clip(y - _snip_background(y), 0, None)
    y = np.clip(savgol_filter(y, SG_WINDOW, SG_ORDER), 0, None)
    if is_const:
        s = float(y.std())
        if s > 1e-9:
            y = np.clip((y - y.mean()) / s * 0.10, 0, None)
        return y.astype(np.float32)
    m = y.max()
    return (y / m).astype(np.float32) if m > 0 else y.astype(np.float32)



def preprocess_oviedo(path):
    """
    Oviedo et al. (2019) preprocessing.
    Interpolate -> SG(31,3) -> CWT peak extraction -> min-max normalise.
    Uses plain np.interp (not anti-alias) to match the original autoXRD code.
    """
    tth_raw, y_raw = _load_raw_xy(path)
    y = np.interp(TTH_GRID, tth_raw, y_raw, left=0., right=0.).astype(np.float32)
    y_sm = savgol_filter(y, 31, 3)     # autoXRD default: window=31, order=3
    y_pk = _oviedo_peak_extract(y_sm)
    return _safe_normalise(y_pk, "minmax")


def preprocess_oviedo_sg(path):
    y_pk = preprocess_oviedo(path)
    y    = np.clip(savgol_filter(y_pk, SG_WINDOW, SG_ORDER), 0, None)
    return _safe_normalise(y, "minmax")


def preprocess_raw(path):
    tth_raw, y_raw = _load_raw_xy(path)
    y = np.interp(TTH_GRID, tth_raw, y_raw, left=0., right=0.).astype(np.float32)
    return _safe_normalise(y, "max")


def preprocess_sg_only(path):
    tth_raw, y_raw = _load_raw_xy(path)
    y = _antialias_resample(tth_raw, y_raw, TTH_GRID)
    y = np.clip(savgol_filter(y, SG_WINDOW, SG_ORDER), 0, None)
    return _safe_normalise(y, "max")


def preprocess_sim_current(y_sim):
    """Simulated patterns: SG smooth + min-shift + max-normalise."""
    y = savgol_filter(y_sim.copy(), SG_WINDOW, SG_ORDER)
    y = np.clip(y - y.min(), 0, None)
    return _safe_normalise(y, "max")


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE 5: oviedo
# Oviedo et al. (2019) autoXRD-style CWT peak extraction.
#
# Reference: Oviedo et al., npj Comput. Mater. 5, 60 (2019).
# Steps:
#   1. Interpolate to grid (plain np.interp -- matches original autoXRD code).
#   2. SG smooth (window=31, order=3 -- matches autoXRD defaults).
#   3. CWT peak detection with scipy.signal.find_peaks_cwt.
#   4. For each detected peak, compute a local minimum background and subtract.
#   5. Min-max normalise the resulting peak-extracted pattern.
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_sim_oviedo(y_sim):
    """
    Oviedo et al. applied to simulated patterns.
    SG smooth -> CWT peak extraction -> min-max normalise.
    """
    y_sm = savgol_filter(y_sim.copy(), 31, 3)
    y_pk = _oviedo_peak_extract(y_sm)
    return _safe_normalise(y_pk, "minmax")


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE 6: oviedo_sg
# Oviedo et al. + additional SG smooth on the peak-extracted output.
# Tests whether smoothing the already peak-extracted pattern helps.
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_sim_oviedo_sg(y_sim):
    y_pk = preprocess_sim_oviedo(y_sim)
    y    = np.clip(savgol_filter(y_pk, SG_WINDOW, SG_ORDER), 0, None)
    return _safe_normalise(y, "minmax")


# ── Pipeline registry ─────────────────────────────────────────────────────────

def preprocess_sim_raw(y_sim):
    """No-op for simulated patterns: already on TTH_GRID, already max-normalised."""
    y = y_sim.copy()
    return _safe_normalise(y, "max")


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE 2: snip_only
# AA-resample + SNIP background subtraction + max-normalise. No SG smooth.
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_sim_sg_only(y_sim):
    y = np.clip(savgol_filter(y_sim.copy(), SG_WINDOW, SG_ORDER), 0, None)
    return _safe_normalise(y, "max")


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE 4: current  (AA-resample + SNIP + SG + max-normalise)
# The full pipeline from CNN_fin.ipynb [FIX-1 through FIX-4].
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_sim_snip_only(y_sim):
    """Simulated: apply SNIP to remove any residual baseline."""
    y = np.clip(y_sim - _snip_background(y_sim), 0, None)
    return _safe_normalise(y, "max")


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE 3: sg_only
# AA-resample + SG smooth + max-normalise. No SNIP background subtraction.
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_snip_only(path):
    tth_raw, y_raw = _load_raw_xy(path)
    y = _antialias_resample(tth_raw, y_raw, TTH_GRID)
    y = np.clip(y - _snip_background(y), 0, None)
    return _safe_normalise(y, "max")


def smooth_sim(y):
    y = savgol_filter(y.copy(), SG_WINDOW, SG_ORDER)
    y = np.clip(y - y.min(), 0, None)
    m = y.max()
    return (y / m).astype(np.float32) if m > 0 else y


# ══════════════════════════════════════════════════════════════════════════════
# CIF SIMULATION WORKER
# ══════════════════════════════════════════════════════════════════════════════


