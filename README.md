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

## Usage

```python
from zeolite_pxrd import *

# Simulate patterns from CIFs
iza_xy = ensure_xy("data/cifs/iza", "tmp/iza", None, "IZA", "worker.py")
X, y = load_target_patterns(iza_xy)

# Build multiscale CNN
model = build_multiscale_metric_acnn(n_classes=4)
model.summary()
```

Or run the full ablation study:
```bash
python notebooks/01_full_ablation.py
```

## Reference

See the associated MPhil thesis for methodology details and experimental results.

## Citation

```
TODO: add citation once thesis is published
```
