"""simulation module for zeolite PXRD classification."""

import numpy as np
from ._config import TTH_GRID, TTH_MIN, TTH_MAX, STEP, N_GRID, FWHM, SIGMA_DEG

def _load_raw_xy(path):
    """Load .xy -> (tth_raw, y_raw) arrays, or (TTH_GRID, y) if single column."""
    data = np.loadtxt(path)
    if data.ndim < 2:
        return TTH_GRID.copy(), data.astype(np.float64)
    return data[:,0].astype(np.float64), data[:,1].astype(np.float64)


def _pseudo_voigt_kernel(fwhm_deg, eta):
    half_win = max(3, int(4 * fwhm_deg / STEP))
    x        = np.arange(-half_win, half_win + 1) * STEP
    sigma, gamma = fwhm_deg / 2.3548, fwhm_deg / 2.0
    kernel = eta / (1.0 + (x / gamma)**2) + (1 - eta) * np.exp(-0.5 * (x / sigma)**2)
    return (kernel / kernel.sum()).astype(np.float32)


def _pv_kernel(fwhm, eta):
    hw = max(3, int(4*fwhm/STEP)); x = np.arange(-hw, hw+1)*STEP
    s,g = fwhm/2.3548, fwhm/2.
    k = eta/(1.+(x/g)**2) + (1-eta)*np.exp(-0.5*(x/s)**2)
    return (k/k.sum()).astype(np.float32)


def _simulate_batch(jobs, worker, desc, batch_size=50):
    pending = [(s, o) for s, o in jobs if not os.path.exists(o)]
    log.info(f"{desc}: {len(pending)} to simulate, {len(jobs)-len(pending)} cached")
    for start in range(0, len(pending), batch_size):
        chunk = pending[start:start + batch_size]
        subprocess.run([sys.executable, worker],
                       input="\n".join(f"{s}|{o}" for s, o in chunk),
                       capture_output=True, text=True)


def _write_worker(path):
    with open(path, "w") as f:
        f.write(textwrap.dedent(f"""\
            import sys, os, numpy as np
            from pymatgen.io.cif import CifParser
            from pymatgen.analysis.diffraction.xrd import XRDCalculator
            TTH_GRID  = np.arange({TTH_MIN}, {TTH_MAX} + {STEP}, {STEP})
            SIGMA_DEG = {FWHM} / 2.3548
            calc = XRDCalculator(wavelength="CuKa")
            def simulate(src):
                try:
                    structure = CifParser(src).parse_structures(primitive=True)[0]
                except Exception:
                    return None
                pat = calc.get_pattern(structure, two_theta_range=({TTH_MIN}, {TTH_MAX}))
                if len(pat.x) == 0: return None
                y = np.zeros(len(TTH_GRID), dtype=np.float32)
                for t, i in zip(pat.x, pat.y):
                    y += i * np.exp(-0.5*((TTH_GRID - t)/SIGMA_DEG)**2)
                m = y.max()
                return (y/m).astype(np.float32) if m > 0 else y
            done = skipped = 0
            for line in sys.stdin:
                line = line.strip()
                if not line: continue
                src, out = line.split("|")
                if os.path.exists(out): done += 1; continue
                y = simulate(src)
                if y is not None:
                    np.savetxt(out, np.column_stack([TTH_GRID, y])); done += 1
                else: skipped += 1
            print(f"done={{done}} skipped={{skipped}}", flush=True)
        """))


def ensure_xy(src_dir, tmp_dir, drive_dir, desc, worker,
              src_ext=".cif", out_suffix=".xy", batch_size=50):
    os.makedirs(drive_dir, exist_ok=True)
    srcs = sorted(glob(f"{src_dir}/*{src_ext}"))
    assert srcs, f"No {src_ext} in {src_dir}"
    drive_jobs = [(s, os.path.join(drive_dir,
                   os.path.basename(s).replace(src_ext, out_suffix))) for s in srcs]
    missing = [(s, o) for s, o in drive_jobs if not os.path.exists(o)]
    if missing:
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_jobs = [(s, os.path.join(tmp_dir,
                     os.path.basename(s).replace(src_ext, out_suffix))) for s, _ in missing]
        _simulate_batch(tmp_jobs, worker, desc, batch_size)
        for (_, d), (_, t) in zip(missing, tmp_jobs):
            if os.path.exists(t): shutil.move(t, d)
    found = sorted(glob(f"{drive_dir}/*{out_suffix}"))
    log.info(f"{desc}: {len(found)} .xy files ready")
    assert found
    return found


def label_from_path(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem.split("_")[0].split("(")[0].strip().upper()


def load_xy(path):
    data = np.loadtxt(path)
    if data.ndim < 2:
        return data.astype(np.float32)
    tth_raw, y_raw = data[:, 0].astype(np.float64), data[:, 1].astype(np.float64)
    if len(tth_raw) == N_GRID:
        return y_raw.astype(np.float32)
    return _antialias_resample(tth_raw, y_raw, TTH_GRID)


def load_xy_raw(path):
    """Load .xy -> raw (N_GRID,) array WITHOUT any preprocessing."""
    data = np.loadtxt(path)
    if data.ndim < 2: return data.astype(np.float32)
    tth_raw, y_raw = data[:,0].astype(np.float64), data[:,1].astype(np.float64)
    if len(tth_raw) == N_GRID: return y_raw.astype(np.float32)
    return _antialias_resample(tth_raw, y_raw, TTH_GRID)


