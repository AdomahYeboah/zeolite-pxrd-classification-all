"""data module for zeolite PXRD classification."""

import numpy as np
from glob import glob
from scipy.signal import savgol_filter
from ._config import (TTH_GRID, TTH_MIN, TTH_MAX, STEP, N_GRID, FWHM, SIGMA_DEG,
                      ENV_SG_WIN, SG_ORDER, NOISE_SG_WIN, TARGET_FRAMEWORKS)
from .preprocessing import preprocess_exp, smooth_sim
from .simulation import ensure_xy, load_xy, label_from_path, load_xy_raw

_noise_pool = []
_mult_envs = []

def _extract_mult_envelopes(patterns):
    global _mult_envs
    _mult_envs = []
    for pat in patterns:
        win = min(ENV_SG_WIN, N_GRID - 2 if N_GRID % 2 == 0 else N_GRID - 1)
        env = np.clip(savgol_filter(pat, win, SG_ORDER), 0, None)
        mu  = env.mean()
        if mu > 1e-6:
            _mult_envs.append((env / mu).astype(np.float32))
    return _mult_envs


def _extract_noise_residuals(patterns, n_segs=15):
    global _noise_pool
    _noise_pool, seg_len = [], N_GRID // 4
    for pat in patterns:
        smooth   = savgol_filter(pat, NOISE_SG_WIN, SG_ORDER)
        residual = pat - smooth - (pat - smooth).mean()
        for _ in range(n_segs):
            start = np.random.randint(0, max(1, N_GRID - seg_len))
            seg   = residual[start:start + seg_len].copy()
            seg  -= seg.mean()
            _noise_pool.append(seg.astype(np.float32))
    return _noise_pool


def _sample_noise(n):
    global _noise_pool
    if not _noise_pool:
        return np.random.normal(0, 0.01, n).astype(np.float32)
    seg = _noise_pool[np.random.randint(len(_noise_pool))]
    if len(seg) >= n:
        return seg[np.random.randint(0, len(seg) - n + 1):][:n]
    return np.tile(seg, int(np.ceil(n / len(seg))))[:n]


# ══════════════════════════════════════════════════════════════════════════════
# AUGMENTATION PHYSICS FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════


def load_labeled_exp(folder):
    x, y, paths = [], [], []
    for p in sorted(glob(f"{folder}/*.xy")):
        lbl = label_from_path(p)
        if lbl in TARGET_FRAMEWORKS:
            x.append(preprocess_exp(p)); y.append(lbl); paths.append(p)
    return np.array(x, dtype=np.float32), np.array(y), np.array(paths)


# ══════════════════════════════════════════════════════════════════════════════
# NOISE & ENVELOPE POOLS
# ══════════════════════════════════════════════════════════════════════════════


def load_labeled_exp_raw(folder):
    """Load experimental .xy files as raw arrays + labels + paths."""
    x, y, paths = [], [], []
    for p in sorted(glob(f"{folder}/*.xy")):
        lbl = label_from_path(p)
        if lbl in TARGET_FRAMEWORKS:
            x.append(load_xy_raw(p)); y.append(lbl); paths.append(p)
    return np.array(x, dtype=np.float32), np.array(y), np.array(paths)

def load_raw_sim(xy_files):
    """Load simulated .xy files as raw intensity arrays (before any pipeline)."""
    x, y = [], []
    for p in sorted(xy_files):
        lbl = label_from_path(p)
        if lbl in TARGET_FRAMEWORKS:
            x.append(load_xy_raw(p)); y.append(lbl)
    return np.array(x, dtype=np.float32), np.array(y)


def load_target_patterns(xy_files):
    x, y = [], []
    for p in sorted(xy_files):
        lbl = label_from_path(p)
        if lbl in TARGET_FRAMEWORKS:
            x.append(load_xy(p)); y.append(lbl)
    return np.array(x, dtype=np.float32), np.array(y)


