# Zeolite PXRD Classification

Physics-informed multiscale CNN for zeolite framework identification (FAU / FER / LTA / MFI) from powder X-ray diffraction patterns.

## Pipeline

```
CIF structures  →  Simulated XRD  →  Physics-informed augmentation  →  CNN training  →  Evaluation
       (IZA/COD)      (pseudo-Voigt)    (broadening, orientation,           (multiscale       (ablation,
                                         amorphous, low-angle, etc.)         metric A-CNN)      Grad-CAM)
```

## Repository Structure

```
src/zeolite_pxrd/       # Python package (importable modules)
├── _config.py          # Shared constants and hyperparameters
├── simulation.py       # XRD pattern simulation from CIFs
├── preprocessing.py    # Lanczos antialiasing, SNIP baseline, Savitzky-Golay
├── augmentation.py     # Physics-informed augmentation transforms
├── data.py             # Data loading and noise extraction
├── models.py           # CNN architecture + LowAngleMasking layer
├── training.py         # Training loops, cross-validation, ablation
└── visualization.py    # Grad-CAM and result plotting

notebooks/              # Run-ready experiment scripts
├── 01_full_ablation.py
├── 02_preprocessing_ablation.py
└── 03_gradcam_analysis.py

data/
├── cifs/cod/           # COD CIF files (you provide)
├── cifs/iza/           # IZA framework CIF files (you provide)
├── simulated/          # Generated .xy patterns (regenerate via simulate.py)
└── experimental/       # Zeotec experimental data (local only, gitignored)

config.yaml             # Centralised configuration
```

## Setup

```bash
pip install -r requirements.txt
```

Place your CIF files in `data/cifs/cod/` and `data/cifs/iza/`. Place your experimental Zeotec data in `data/experimental/` (or configure paths in `config.yaml`).

## Execution Order

Run all commands from the project root. Steps 1–3 are prerequisites; Step 4 is the main experiment.

### 1. Simulate diffraction patterns from CIFs

```bash
python -c "
from zeolite_pxrd.simulation import ensure_xy
ensure_xy('data/cifs/iza',  'data/simulated/iza_xy',  None, 'IZA', 'worker.py')
ensure_xy('data/cifs/cod',  'data/simulated/cod_xy',  None, 'COD', 'worker.py')
"
```

Generates Gaussian-broadened `.xy` patterns on the canonical 901-point grid (5–50°, 0.05° step).

### 2. Calibrate physics parameters (optional, diagnostic)

```bash
python scripts/calibrate_framework_physics.py \
    --cif-dir data/cifs \
    --sim-xy-dir data/simulated \
    --exp-xy-dir data/experimental \
    --out-dir results/calibration
```

Derives the `FRAMEWORK_PHYSICS` parameter values from experimental patterns. Stages 1–3 print per-file statistics, overlay plots, and per-framework analysis. Not required if using the pre-configured values in `_config.py` — exists to reproduce or re-calibrate the parameter set.

### 3. Preprocess experimental data

If your experimental data is in raw diffractometer format, run the preprocessing pipeline (Lanczos-2 anti-aliased resampling, SNIP background subtraction, Savitzky–Golay smoothing):

```python
from zeolite_pxrd.preprocessing import process_experimental
```

Or use the loader which applies these transforms on-the-fly during training.

### 4. Run experiments

All three experiment scripts live in `notebooks/` and can be launched from the command line:

```bash
# Full ablation study (7 models × 6 conditions) — main result
python notebooks/01_full_ablation.py

# Preprocessing ablation (isolates Lanczos/SNIP/SG contributions)
python notebooks/02_preprocessing_ablation.py

# Grad-CAM interpretability analysis
python notebooks/03_gradcam_analysis.py
```

Outputs (accuracy, F1, MCC, Grad-CAM heatmaps) are saved under `results/`.

### 5. Visualization

```python
from zeolite_pxrd.visualization import plot_gradcam, plot_confusion_matrix
```

Grad-CAM plots and confusion matrices are generated automatically by `03_gradcam_analysis.py`.

## Reference

See the associated MPhil thesis for methodology details and experimental results.

## Citation

```
TODO: add citation once thesis is published
```
