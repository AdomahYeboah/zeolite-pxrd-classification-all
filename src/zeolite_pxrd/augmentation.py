"""augmentation module for zeolite PXRD classification."""

import numpy as np
from scipy.signal import savgol_filter, find_peaks
from ._config import (TTH_GRID, TTH_MIN, TTH_MAX, STEP, N_GRID, FWHM, SIGMA_DEG,
                      FRAMEWORK_PHYSICS, RANDOM_SEED, NOISE_SCALE, SHIFT_MAX,
                      TARGET_FRAMEWORKS, N_AUG_SIM_BY_FW, N_AUG_EXP_BY_FW)
from .preprocessing import smooth_sim
from .data import _sample_noise, _mult_envs as mult_envs
from .simulation import _pseudo_voigt_kernel

def _add_gaussian_hump(y, params, high_limit=TTH_MAX-2):
    c = np.clip(np.random.normal(params["center_mean"], params["center_std"]),
                TTH_MIN + 0.5, high_limit)
    a = np.random.uniform(params["amp_min"],          params["amp_max"])
    s = np.random.uniform(params["width_sigma_min"],  params["width_sigma_max"])
    return np.clip(y + (a * np.exp(-0.5 * ((TTH_GRID - c) / s)**2)).astype(np.float32), 0, None)


def _augment_exp_raw(x_raw, fw, exp_preproc_result, sim_preproc_fn):
    """
    Augment a pre-processed experimental pattern using physics augmentation,
    then re-apply pipeline normalisation.
    Note: jitter omitted for experimental patterns.
    """
    y = exp_preproc_result.copy()
    y = phi_lattice_strain(y,fw); y=phi_zero_displacement(y)
    y = phi_broad(y,fw); y=phi_orient(y,fw)
    y = phi_fer_boost(y,fw); y=phi_mfi_boost(y,fw)
    y = phi_peak_dropout(y,fw); y=phi_suppress(y,fw); y=phi_hi_amplify(y,fw)
    shift=np.random.uniform(-SHIFT_MAX,SHIFT_MAX)
    y=np.interp(TTH_GRID,TTH_GRID+shift,y,left=0.,right=0.).astype(np.float32)
    y=phi_amorph(y,fw); y=phi_la_hump(y,fw); y=phi_impurity(y)
    if mult_envs and np.random.random()<0.45:
        env=mult_envs[np.random.randint(len(mult_envs))]; alpha=np.random.uniform(0.2,0.75)
        y=y*(alpha*env+(1.-alpha))
    y=y+np.random.uniform(*NOISE_SCALE)*_sample_noise(N_GRID)
    y=np.clip(y,0,None)
    return sim_preproc_fn(y)

def _augment_raw(x_raw, fw, sim_preproc_fn):
    """
    Apply physics augmentation on the raw pattern, then apply the pipeline's
    sim_preproc_fn at the end so the CNN always sees pipeline-consistent input.
    """
    y = x_raw.copy()
    y = phi_lattice_strain(y,fw); y=phi_zero_displacement(y)
    y = phi_broad(y,fw); y=phi_orient(y,fw)
    y = phi_fer_boost(y,fw); y=phi_mfi_boost(y,fw)
    y = phi_peak_dropout(y,fw); y=phi_suppress(y,fw); y=phi_hi_amplify(y,fw)
    shift=np.random.uniform(-SHIFT_MAX,SHIFT_MAX)
    y=np.interp(TTH_GRID,TTH_GRID+shift,y,left=0.,right=0.).astype(np.float32)
    y=phi_amorph(y,fw); y=phi_la_hump(y,fw); y=phi_impurity(y)
    if mult_envs and np.random.random()<0.45:
        env=mult_envs[np.random.randint(len(mult_envs))]; alpha=np.random.uniform(0.2,0.75)
        y=y*(alpha*env+(1.-alpha))
    y=phi_jitter(y)
    y=y+np.random.uniform(*NOISE_SCALE)*_sample_noise(N_GRID)
    y=np.clip(y,0,None)
    # Apply the pipeline's sim normalisation step
    return sim_preproc_fn(y)


def _cosine_taper(si, ei, sv):
    t = np.ones(N_GRID, dtype=np.float32)
    rl = ei - si
    if rl > 0:
        t[:si] = sv
        t[si:ei] = sv + (1.0-sv)*(0.5 - 0.5*np.cos(np.pi*np.arange(rl)/rl))
    return t


def _gauss_hump(y, p, hi=TTH_MAX-2):
    c=np.clip(np.random.normal(p["center_mean"],p["center_std"]),TTH_MIN+.5,hi)
    a=np.random.uniform(p["amp_min"],p["amp_max"]); s=np.random.uniform(p["width_sigma_min"],p["width_sigma_max"])
    return np.clip(y+(a*np.exp(-0.5*((TTH_GRID-c)/s)**2)).astype(np.float32),0,None)


def augment_exp_full(x, fw):
    """Full physics augmentation for experimental patterns (no resample jitter)."""
    y = x.copy()
    y = phi_lattice_strain(y, fw)
    y = phi_zero_displacement(y)
    y = phi_broad(y, fw)
    y = phi_orient(y, fw)
    y = phi_fer_diagnostic_boost(y, fw)
    y = phi_mfi_triplet_boost(y, fw)
    y = phi_peak_dropout(y, fw)
    y = phi_suppress(y, fw)
    y = phi_hi_amplify(y, fw)
    shift = np.random.uniform(-SHIFT_MAX, SHIFT_MAX)
    y = np.interp(TTH_GRID, TTH_GRID+shift, y, left=0.0, right=0.0).astype(np.float32)
    y = phi_amorph(y, fw)
    y = phi_low_angle_hump(y, fw)
    y = phi_impurity_peaks(y)
    if mult_envs and np.random.random() < 0.45:
        env = mult_envs[np.random.randint(len(mult_envs))]
        alpha = np.random.uniform(0.2, 0.75)
        y = y * (alpha*env + (1.0-alpha))
    y = y + np.random.uniform(*NOISE_SCALE) * _sample_noise(N_GRID)
    y = smooth_sim(np.clip(y, 0, None))
    y = phi_slope_drift(y)
    return y.astype(np.float32)


def augment_exp_minimal(x, fw):
    """Minimal augmentation for experimental patterns."""
    y = phi_broad(x.copy(), fw)
    shift = np.random.uniform(-SHIFT_MAX, SHIFT_MAX)
    y = np.interp(TTH_GRID, TTH_GRID+shift, y, left=0.0, right=0.0).astype(np.float32)
    return y.astype(np.float32)


def augment_experimental_set(X_exp, y_exp, encoder):
    xs, ys = [], []
    for x, ye in zip(X_exp, y_exp):
        fw = TARGET_FRAMEWORKS[int(ye)]
        xs.append(x); ys.append(int(ye))
        for _ in range(N_AUG_EXP_BY_FW.get(fw, 20)):
            yy = x.copy()
            yy = phi_lattice_strain(yy, fw)
            yy = phi_zero_displacement(yy)
            yy = phi_broad(yy, fw)
            yy = phi_orient(yy, fw)
            yy = phi_fer_diagnostic_boost(yy, fw)
            yy = phi_mfi_triplet_boost(yy, fw)
            yy = phi_peak_dropout(yy, fw)
            yy = phi_suppress(yy, fw)
            yy = phi_hi_amplify(yy, fw)
            shift = np.random.uniform(-SHIFT_MAX, SHIFT_MAX)
            yy = np.interp(TTH_GRID, TTH_GRID+shift, yy, left=0.0, right=0.0).astype(np.float32)
            yy = phi_amorph(yy, fw)
            yy = phi_low_angle_hump(yy, fw)
            yy = phi_impurity_peaks(yy)
            if mult_envs and np.random.random() < 0.45:
                env   = mult_envs[np.random.randint(len(mult_envs))]
                alpha = np.random.uniform(0.2, 0.75)
                yy    = yy * (alpha * env + (1.0 - alpha))
            yy = yy + np.random.uniform(*NOISE_SCALE) * _sample_noise(N_GRID)
            yy = smooth_sim(np.clip(yy, 0, None))
            yy = phi_slope_drift(yy)
            xs.append(yy.astype(np.float32)); ys.append(int(ye))
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.int32)


def augment_sim(x, fw):
    y = x.copy()
    y = phi_lattice_strain(y, fw)
    y = phi_zero_displacement(y)
    y = phi_broad(y, fw)
    y = phi_orient(y, fw)
    y = phi_fer_diagnostic_boost(y, fw)
    y = phi_mfi_triplet_boost(y, fw)
    y = phi_peak_dropout(y, fw)
    y = phi_suppress(y, fw)
    y = phi_hi_amplify(y, fw)
    shift = np.random.uniform(-SHIFT_MAX, SHIFT_MAX)
    y = np.interp(TTH_GRID, TTH_GRID + shift, y, left=0.0, right=0.0).astype(np.float32)
    y = phi_amorph(y, fw)
    y = phi_low_angle_hump(y, fw)
    y = phi_impurity_peaks(y)
    if mult_envs and np.random.random() < 0.45:
        env   = mult_envs[np.random.randint(len(mult_envs))]
        alpha = np.random.uniform(0.2, 0.75)
        y     = y * (alpha * env + (1.0 - alpha))
    y = phi_resample_jitter(y)
    y = y + np.random.uniform(*NOISE_SCALE) * _sample_noise(N_GRID)
    y = smooth_sim(np.clip(y, 0, None))
    y = phi_slope_drift(y)
    return y.astype(np.float32)


def augment_sim_full(x, fw):
    """Full physics-informed augmentation (all switches ON + resample jitter)."""
    y = x.copy()
    y = phi_lattice_strain(y, fw)
    y = phi_zero_displacement(y)
    y = phi_broad(y, fw)
    y = phi_orient(y, fw)
    y = phi_fer_diagnostic_boost(y, fw)
    y = phi_mfi_triplet_boost(y, fw)
    y = phi_peak_dropout(y, fw)
    y = phi_suppress(y, fw)
    y = phi_hi_amplify(y, fw)
    shift = np.random.uniform(-SHIFT_MAX, SHIFT_MAX)
    y = np.interp(TTH_GRID, TTH_GRID+shift, y, left=0.0, right=0.0).astype(np.float32)
    y = phi_amorph(y, fw)
    y = phi_low_angle_hump(y, fw)
    y = phi_impurity_peaks(y)
    if mult_envs and np.random.random() < 0.45:
        env = mult_envs[np.random.randint(len(mult_envs))]
        alpha = np.random.uniform(0.2, 0.75)
        y = y * (alpha*env + (1.0-alpha))
    y = phi_resample_jitter(y)
    y = y + np.random.uniform(*NOISE_SCALE) * _sample_noise(N_GRID)
    y = smooth_sim(np.clip(y, 0, None))
    y = phi_slope_drift(y)
    return y.astype(np.float32)


def augment_sim_minimal(x, fw):
    """Minimal augmentation: pseudo-Voigt broadening + 2theta shift only."""
    y = phi_broad(x.copy(), fw)
    shift = np.random.uniform(-SHIFT_MAX, SHIFT_MAX)
    y = np.interp(TTH_GRID, TTH_GRID+shift, y, left=0.0, right=0.0).astype(np.float32)
    y = smooth_sim(np.clip(y, 0, None))
    return y.astype(np.float32)


def augment_simulated_set(X_base, y_base, encoder):
    xs, ys = [], []
    for x, ye in zip(X_base, y_base):
        fw = TARGET_FRAMEWORKS[int(ye)]
        xs.append(smooth_sim(x)); ys.append(int(ye))
        for _ in range(N_AUG_SIM_BY_FW.get(fw, 20)):
            xs.append(augment_sim(x, fw)); ys.append(int(ye))
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.int32)


# ══════════════════════════════════════════════════════════════════════════════
# CNN ARCHITECTURE — MULTISCALE METRIC + METHOD 1
# ══════════════════════════════════════════════════════════════════════════════


def phi_amorph(y, fw):
    ap = FRAMEWORK_PHYSICS[fw]["amorphous"]
    if np.random.random() <= ap["apply_prob"]: y = _add_gaussian_hump(y, ap)
    ap2 = FRAMEWORK_PHYSICS[fw].get("amorphous2")
    if ap2 is not None and np.random.random() <= ap2["apply_prob"]: y = _add_gaussian_hump(y, ap2)
    return y.astype(np.float32)


def phi_broad(y, fw):
    bp = FRAMEWORK_PHYSICS[fw]["broadening"]
    return np.clip(np.convolve(y,
        _pseudo_voigt_kernel(np.random.uniform(bp["fwhm_min"], bp["fwhm_max"]),
                              np.random.uniform(bp["eta_min"],  bp["eta_max"])),
        mode="same"), 0, None).astype(np.float32)


def phi_fer_boost(y, fw):
    fb=FRAMEWORK_PHYSICS[fw].get("fer_diagnostic_boost")
    if fb is None or np.random.random()>fb["apply_prob"]: return y
    field=np.ones(N_GRID,dtype=np.float32)
    for c in fb["centers"]: field+=(np.random.uniform(fb["factor_min"],fb["factor_max"])-1)*np.exp(-0.5*((TTH_GRID-c)/fb["sigma"])**2).astype(np.float32)
    return np.clip(y*field,0,None).astype(np.float32)


def phi_fer_diagnostic_boost(y, fw):
    fb = FRAMEWORK_PHYSICS[fw].get("fer_diagnostic_boost")
    if fb is None or np.random.random() > fb["apply_prob"]: return y
    field = np.ones(N_GRID, dtype=np.float32)
    for c in fb["centers"]:
        field += (np.random.uniform(fb["factor_min"], fb["factor_max"])-1.0) * \
                 np.exp(-0.5*((TTH_GRID-c)/fb["sigma"])**2).astype(np.float32)
    return np.clip(y * field, 0, None).astype(np.float32)


def phi_hi_amplify(y, fw):
    ha = FRAMEWORK_PHYSICS[fw].get("hi_amplify")
    if ha is None or np.random.random() > ha["apply_prob"]: return y
    factor = np.random.uniform(ha["factor_min"], ha["factor_max"])
    return np.clip(y * (1.0 + (factor-1.0)*np.exp(-0.5*((TTH_GRID-ha["center"])/ha["sigma"])**2)).astype(np.float32), 0, None)


def phi_impurity(y):
    if np.random.random()>0.28: return y
    out=y.copy()
    for _ in range(np.random.randint(1,4)):
        c,a,s=np.random.uniform(TTH_MIN+1,TTH_MAX-1),np.random.uniform(0.02,0.16),np.random.uniform(0.06,0.22)
        out+=(a*np.exp(-0.5*((TTH_GRID-c)/s)**2)).astype(np.float32)
    return np.clip(out,0,None).astype(np.float32)


def phi_impurity_peaks(y):
    if np.random.random() > 0.28: return y
    out = y.copy()
    for _ in range(np.random.randint(1, 4)):
        c, a, s = (np.random.uniform(TTH_MIN+1, TTH_MAX-1),
                   np.random.uniform(0.02, 0.16),
                   np.random.uniform(0.06, 0.22))
        out += (a * np.exp(-0.5*((TTH_GRID-c)/s)**2)).astype(np.float32)
    return np.clip(out, 0, None).astype(np.float32)


def phi_jitter(y):
    if np.random.random()>0.40: return y
    uf=np.random.choice([3,5,7,10])
    yf=np.interp(np.linspace(TTH_MIN,TTH_MAX,N_GRID*uf),TTH_GRID,y)
    off=np.random.randint(0,uf); yc=yf[np.arange(off,N_GRID*uf,uf)[:N_GRID]]
    if len(yc)<N_GRID: yc=np.pad(yc,(0,N_GRID-len(yc)),mode="edge")
    m=yc.max(); return (yc/m).astype(np.float32) if m>0 else yc.astype(np.float32)


def phi_la_hump(y, fw):
    la=FRAMEWORK_PHYSICS[fw].get("low_angle_hump")
    if la is None or np.random.random()>la["apply_prob"]: return y
    return _gauss_hump(y,la,14.)


def phi_lattice_strain(y, fw):
    if np.random.random() > 0.65: return y
    eps_scale = {"FAU": 0.0015, "FER": 0.0025, "LTA": 0.0035, "MFI": 0.0030}[fw]
    x   = (TTH_GRID - TTH_MIN) / (TTH_MAX - TTH_MIN)
    eps = np.random.normal(0.0, eps_scale) + np.random.normal(0.0, eps_scale*0.5)*(x-0.5)
    theta   = np.deg2rad(TTH_GRID / 2.0)
    shifted = 2.0 * np.rad2deg(np.arcsin(np.clip(np.sin(theta) / (1.0+eps), -0.9999, 0.9999)))
    return np.interp(TTH_GRID, shifted, y, left=0.0, right=0.0).astype(np.float32)


def phi_low_angle_hump(y, fw):
    la = FRAMEWORK_PHYSICS[fw].get("low_angle_hump")
    if la is None or np.random.random() > la["apply_prob"]: return y
    return _add_gaussian_hump(y, la, 14.0)


def phi_mfi_boost(y, fw):
    mb=FRAMEWORK_PHYSICS[fw].get("mfi_triplet_boost")
    if mb is None or np.random.random()>mb["apply_prob"]: return y
    field=np.ones(N_GRID,dtype=np.float32)
    for c in mb["centers"]: field+=(np.random.uniform(mb["factor_min"],mb["factor_max"])-1)*np.exp(-0.5*((TTH_GRID-c)/mb["sigma"])**2).astype(np.float32)
    return np.clip(y*field,0,None).astype(np.float32)


def phi_mfi_triplet_boost(y, fw):
    mb = FRAMEWORK_PHYSICS[fw].get("mfi_triplet_boost")
    if mb is None or np.random.random() > mb["apply_prob"]: return y
    field = np.ones(N_GRID, dtype=np.float32)
    for c in mb["centers"]:
        field += (np.random.uniform(mb["factor_min"], mb["factor_max"])-1.0) * \
                 np.exp(-0.5*((TTH_GRID-c)/mb["sigma"])**2).astype(np.float32)
    return np.clip(y * field, 0, None).astype(np.float32)


def phi_orient(y, fw):
    op = FRAMEWORK_PHYSICS[fw]["orientation"]
    r  = np.random.uniform(op["r_min"], op["r_max"])
    y_sm = savgol_filter(y, 11, 3)
    peaks = [i for i in range(1, len(y_sm)-1)
             if y_sm[i] > y_sm[i-1] and y_sm[i] > y_sm[i+1] and y_sm[i] > 0.05]
    if not peaks: return y
    phi_a = np.random.uniform(0, np.pi/2, len(peaks))
    w = (r**2 * np.cos(phi_a)**2 + np.sin(phi_a)**2 / r)**(-1.5)
    w /= w.mean()
    sp    = max(1, int(0.5 / STEP))
    field = np.ones(N_GRID, dtype=np.float32)
    for pk, ww in zip(peaks, w):
        field += (ww - 1.0) * np.exp(-0.5 * ((np.arange(N_GRID) - pk) / sp)**2)
    return np.clip(y * field, 0, None).astype(np.float32)


def phi_peak_dropout(y, fw):
    if np.random.random() > {"FAU": 0.20, "FER": 0.25, "LTA": 0.25, "MFI": 0.42}[fw]: return y
    y_sm = savgol_filter(y, 11, 3)
    peaks, _ = find_peaks(y_sm, height=max(0.04, y_sm.max()*0.08),
                          distance=max(2, int(0.25/STEP)))
    if not len(peaks): return y
    mask = np.ones(N_GRID, dtype=np.float32)
    for pk in np.random.choice(peaks, size=np.random.randint(1, min(4, len(peaks))+1), replace=False):
        w = np.random.uniform(0.18, 0.55) / STEP
        d = np.random.uniform(0.25, 0.85)
        mask *= (1.0 - d * np.exp(-0.5*((np.arange(N_GRID)-pk)/w)**2)).astype(np.float32)
    return np.clip(y * mask, 0, None).astype(np.float32)


def phi_resample_jitter(y):
    if np.random.random() > 0.40: return y
    uf     = np.random.choice([3, 5, 7, 10])
    y_fine = np.interp(np.linspace(TTH_MIN, TTH_MAX, N_GRID*uf), TTH_GRID, y)
    offset = np.random.randint(0, uf)
    yc     = y_fine[np.arange(offset, N_GRID*uf, uf)[:N_GRID]]
    if len(yc) < N_GRID:
        yc = np.pad(yc, (0, N_GRID - len(yc)), mode="edge")
    m = yc.max()
    return (yc / m).astype(np.float32) if m > 0 else yc.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# AUGMENTATION PIPELINES
# ══════════════════════════════════════════════════════════════════════════════


def phi_slope_drift(y):
    if np.random.random() > 0.40: return y
    t = TTH_GRID - TTH_MIN; amp = np.random.uniform(0.05, 0.65)
    mode = np.random.choice(["linear", "quadratic", "concave"])
    drift = amp*(t/t.max()) if mode=="linear" else (amp*(t/t.max())**2 if mode=="quadratic"
            else amp*(1 - 4*((t/t.max())-0.5)**2))
    out = y + drift.astype(np.float32)
    return (out / out.max()).astype(np.float32) if out.max() > 0 else out.astype(np.float32)


def phi_suppress(y, fw):
    sp = FRAMEWORK_PHYSICS[fw].get("low_suppress")
    if sp and np.random.random() < sp["apply_prob"]:
        sv = np.random.uniform(sp["suppress_min"], sp["suppress_max"])
        y  = y * _cosine_taper(int((sp["suppress_start_deg"]-TTH_MIN)/STEP),
                                int((sp["suppress_end_deg"]-TTH_MIN)/STEP), sv)
    return y.astype(np.float32)


def phi_zero_displacement(y):
    if np.random.random() > 0.50: return y
    theta = np.deg2rad(TTH_GRID / 2.0)
    return np.interp(TTH_GRID,
        TTH_GRID + np.random.uniform(-0.04, 0.04) + np.random.uniform(-0.035, 0.035)*np.cos(theta),
        y, left=0.0, right=0.0).astype(np.float32)


