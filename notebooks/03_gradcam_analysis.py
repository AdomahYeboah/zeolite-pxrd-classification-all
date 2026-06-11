"""
Zeolite XRD — Grad-CAM Analysis
==================================
Load the best CNN (sim_exp_full_aug), compute Grad-CAM heatmaps,
and generate per-class CAM galleries.

Usage:
  python notebooks/03_gradcam_analysis.py
"""
import gc, logging, os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt

from zeolite_pxrd._config import *
from zeolite_pxrd.data import load_target_patterns, load_labeled_exp
from zeolite_pxrd.preprocessing import preprocess_exp
from zeolite_pxrd.models import build_multiscale_metric_acnn
from zeolite_pxrd.visualization import *

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

BASE          = os.environ.get("PROJECT_EXP", "/content/drive/MyDrive/project_exp")
IZA_XY_DRIVE  = os.path.join(BASE, "iza_xy")
COD_XY_DRIVE  = os.path.join(BASE, "cod_xy")
EXP_TEST_DIR  = os.path.join(BASE, "exp_test_xy")
MODEL_PATH    = os.path.join(BASE, "best_multiscale_model.keras")
OUT_DIR       = os.path.join(BASE, "cam_plots")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load data ────────────────────────────────────────────────────────────
X_iza, y_iza_lbl = load_target_patterns(IZA_XY_DRIVE)
X_cod, y_cod_lbl = load_target_patterns(COD_XY_DRIVE)
X_test, y_test_lbl = load_labeled_exp(EXP_TEST_DIR)

X_sim = np.array(X_iza + X_cod, dtype=np.float32).reshape(-1, N_GRID, 1)
X_test_arr = np.array(X_test, dtype=np.float32).reshape(-1, N_GRID, 1)

# ── Load model ───────────────────────────────────────────────────────────
model = build_multiscale_metric_acnn(len(TARGET_FRAMEWORKS))
model.load_weights(MODEL_PATH)
model.trainable = False

# ── Compute CAMs ─────────────────────────────────────────────────────────
for fw_idx, fw in enumerate(TARGET_FRAMEWORKS):
    # Get correct test samples for this framework
    fw_mask = np.array([l == fw for l in y_test_lbl])
    if fw_mask.sum() == 0:
        continue

    X_fw = X_test_arr[fw_mask]
    cams = np.array([compute_cam(model, x.ravel(), class_idx=fw_idx)
                     for x in X_fw])

    fig = plot_class_cam_gallery(X_fw, cams, fw, OUT_DIR)
    plt.savefig(os.path.join(OUT_DIR, f"cam_gallery_{fw}.png"), dpi=200)
    plt.close(fig)

    avg_cam = cams.mean(axis=0)
    fig = plot_average_cams(X_fw, avg_cam, fw, OUT_DIR)
    plt.savefig(os.path.join(OUT_DIR, f"cam_avg_{fw}.png"), dpi=200)
    plt.close(fig)

    print(f"{fw}: {len(X_fw)} test samples, CAMs saved")
    gc.collect()

print(f"\nAll CAM plots saved to {OUT_DIR}")
