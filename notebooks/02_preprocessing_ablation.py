"""
Zeolite XRD — Preprocessing Pipeline Ablation
================================================
Compares SNIP, Savitzky-Golay, Lanczos anti-alias, Oviedo,
and the combined "current" pipeline on a fixed CNN model.

Usage:
  python notebooks/02_preprocessing_ablation.py
"""
import gc, logging, os, sys
import numpy as np
import pandas as pd
import tensorflow as tf
from glob import glob
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import callbacks
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from zeolite_pxrd._config import *
from zeolite_pxrd.data import (load_raw_sim, load_labeled_exp_raw,
                               _extract_noise_residuals, _extract_mult_envelopes)
from zeolite_pxrd.preprocessing import *
from zeolite_pxrd.simulation import ensure_xy, load_xy, _write_worker
from zeolite_pxrd.models import build_resolution_cnn

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

BASE          = os.environ.get("PROJECT_EXP", "/content/drive/MyDrive/project_exp")
IZA_CIF_DIR   = os.path.join(BASE, "IZA_Frameworks")
COD_CIF_DIR   = os.path.join(BASE, "cod_cifs")
UNLABELED_DIR = os.path.join(BASE, "unlabelled_xy")
EXP_TEST_DIR  = os.path.join(BASE, "exp_test_xy")
EXP_TRAIN_DIR = os.path.join(BASE, "exp_label_copy")
IZA_XY_DRIVE  = os.path.join(BASE, "iza_xy")
COD_XY_DRIVE  = os.path.join(BASE, "cod_xy")
IZA_XY_TMP    = "/content/iza_xy_tmp"
COD_XY_TMP    = "/content/cod_xy_tmp"

# ── Simulate patterns ────────────────────────────────────────────────────
WORKER_CIF = "/content/simulate_cif_worker.py"
_write_worker(WORKER_CIF)
iza_xy = ensure_xy(IZA_CIF_DIR, IZA_XY_TMP, IZA_XY_DRIVE, "IZA", WORKER_CIF)
cod_xy = ensure_xy(COD_CIF_DIR, COD_XY_TMP, COD_XY_DRIVE, "COD", WORKER_CIF)

# ── Load all data ────────────────────────────────────────────────────────
X_iza_raw = load_raw_sim(iza_xy)
X_cod_raw = load_raw_sim(cod_xy)
X_exp_raw = load_labeled_exp_raw(EXP_TRAIN_DIR)
unlabelled = sorted(glob(os.path.join(UNLABELED_DIR, "*.xy")))

# ── Define pipelines ─────────────────────────────────────────────────────
PIPELINES = {
    "raw":        ("./raw",         preprocess_raw,       preprocess_sim_raw),
    "snip_only":  ("./snip_only",   preprocess_snip_only, preprocess_sim_snip_only),
    "sg_only":    ("./sg_only",     preprocess_sg_only,   preprocess_sim_sg_only),
    "current":    ("./current",     preprocess_current,   preprocess_sim_current),
    "oviedo":     ("./oviedo",      preprocess_oviedo,    preprocess_sim_oviedo),
    "oviedo_sg":  ("./oviedo_sg",   preprocess_oviedo_sg, preprocess_sim_oviedo_sg),
}

results = []
for name, (out_dir, preproc_exp_fn, preproc_sim_fn) in PIPELINES.items():
    print(f"\n{'='*60}\nPipeline: {name}\n{'='*60}")

    X_sim_a = load_raw_sim(iza_xy)
    X_sim_b = load_raw_sim(cod_xy)
    X_sim = np.concatenate([X_sim_a, X_sim_b], axis=0)
    X_sim = np.array([preproc_sim_fn(p) for p in X_sim], dtype=np.float32)

    X_exp = np.array([preproc_exp_fn(p) for p in X_exp_raw], dtype=np.float32)

    X_all = np.concatenate([X_sim, X_exp], axis=0).reshape(-1, N_GRID, 1)
    y_all = np.concatenate([
        np.zeros(len(X_sim), dtype=np.int32),
        np.ones(len(X_exp), dtype=np.int32),
    ])

    # K-fold CV on fixed CNN
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    fold_scores = []
    for fold, (tr_idx, te_idx) in enumerate(kf.split(X_all, y_all)):
        tf.keras.backend.clear_session(); gc.collect()
        model = build_resolution_cnn(2, N_GRID)
        cb = [callbacks.EarlyStopping(monitor="val_loss", patience=15,
                                       restore_best_weights=True, min_delta=1e-4)]
        model.fit(X_all[tr_idx], y_all[tr_idx],
                  validation_data=(X_all[te_idx], y_all[te_idx]),
                  epochs=EPOCHS, batch_size=BATCH, callbacks=cb, verbose=0)
        probs  = model.predict(X_all[te_idx], verbose=0)
        y_pred = np.argmax(probs, axis=1)
        fold_scores.append({
            "fold": fold,
            "accuracy": accuracy_score(y_all[te_idx], y_pred),
            "f1": f1_score(y_all[te_idx], y_pred, average="macro", zero_division=0),
        })

    avg = {k: np.mean([f[k] for f in fold_scores]) for k in ("accuracy", "f1")}
    print(f"  CV accuracy={avg['accuracy']:.4f}  F1={avg['f1']:.4f}")
    avg["pipeline"] = name
    results.append(avg)
    gc.collect()

df = pd.DataFrame(results)
print("\nSummary:")
print(df[["pipeline", "accuracy", "f1"]].round(4))
df.to_csv("preprocessing_ablation_results.csv", index=False)
