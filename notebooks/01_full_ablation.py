"""
Zeolite XRD — Full Ablation Study
====================================
CNN + KNN / SVM / GBC / Extra Trees / RF

2x2 ablation design across all six model families:
  - Training data: Sim-only (IZA+COD) · Sim + Experimental anchors
  - Augmentation: None · Minimal (broadening+shift) · Full physics-aware

Usage:
  python notebooks/01_full_ablation.py
  # or copy into a Colab cell and run
"""
import gc, logging, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from zeolite_pxrd._config import *
from zeolite_pxrd.data import (load_target_patterns, load_labeled_exp,
                               _extract_noise_residuals, _extract_mult_envelopes)
from zeolite_pxrd.simulation import ensure_xy, load_xy, _write_worker
from zeolite_pxrd.preprocessing import preprocess_exp, smooth_sim
from zeolite_pxrd.models import *
from zeolite_pxrd.training import (build_training_set_for_pipeline,
                                   run_traditional_models, run_cnn_model)
from zeolite_pxrd.visualization import *

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# ── Paths (overridable via os.environ) ──────────────────────────────────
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
OUT_DIR       = os.path.join(BASE, "ablation_output")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Step 1: Simulate patterns ───────────────────────────────────────────
WORKER_CIF = "/content/simulate_cif_worker.py"
_write_worker(WORKER_CIF)

iza_xy = ensure_xy(IZA_CIF_DIR, IZA_XY_TMP, IZA_XY_DRIVE, "IZA", WORKER_CIF)
cod_xy = ensure_xy(COD_CIF_DIR, COD_XY_TMP, COD_XY_DRIVE, "COD", WORKER_CIF)

X_iza, y_iza_lbl = load_target_patterns(iza_xy)
X_cod, y_cod_lbl = load_target_patterns(cod_xy)

# ── Step 2: Load experimental data ──────────────────────────────────────
X_exp_lab, y_exp_lbl = load_labeled_exp(EXP_TRAIN_DIR)
X_test,   y_test_lbl = load_labeled_exp(EXP_TEST_DIR)
unlabelled = sorted(glob(os.path.join(UNLABELED_DIR, "*.xy")))

enc = LabelEncoder()
enc.fit(TARGET_FRAMEWORKS)
y_iza = enc.transform(y_iza_lbl)
y_cod = enc.transform(y_cod_lbl)
y_exp = enc.transform(y_exp_lbl)
y_test = enc.transform(y_test_lbl)

# ── Step 3: Noise & envelope extraction ─────────────────────────────────
noise_pool = _extract_noise_residuals(X_exp_lab, None, unlabelled)
mult_envs  = _extract_mult_envelopes(X_exp_lab)

# ── Step 4: Ablation infrastructure ─────────────────────────────────────
ABLATION_CONDITIONS = {
    "sim_no_aug":      {"use_exp": False, "aug": "none"},
    "sim_minimal_aug": {"use_exp": False, "aug": "minimal"},
    "sim_full_aug":    {"use_exp": False, "aug": "full"},
    "sim_exp_no_aug":      {"use_exp": True,  "aug": "none"},
    "sim_exp_minimal_aug": {"use_exp": True,  "aug": "minimal"},
    "sim_exp_full_aug":    {"use_exp": True,  "aug": "full"},
}

# ── Step 5: Run ablation ────────────────────────────────────────────────
traditional_results = []
cnn_results = []

for cond_name, cfg in ABLATION_CONDITIONS.items():
    print(f"\n{'='*60}\n{cond_name}\n{'='*60}")

    # Build training set
    X_tr, y_tr = build_training_set_for_pipeline(
        X_sim={0: X_iza, 1: X_cod},
        y_sim={0: y_iza, 1: y_cod},
        X_exp=X_exp_lab, y_exp=y_exp,
        use_exp=cfg["use_exp"],
        aug_level=cfg["aug"],
        noise_pool=noise_pool, mult_envs=mult_envs,
        unlabelled=unlabelled,
        sim_aug_per_class=N_AUG_SIM_BY_FW,
        exp_aug_per_class=N_AUG_EXP_BY_FW,
    )

    gc.collect()

    # Traditional ML
    trad = run_traditional_models(X_tr, y_tr, X_test, y_test, TARGET_FRAMEWORKS,
                                  condition_name=cond_name, verbose=True)
    traditional_results.extend(trad)

    gc.collect()

    # CNN — multiscale architecture
    cnn_res = run_cnn_model(
        "multiscale", X_tr, y_tr, X_test, y_test,
        TARGET_FRAMEWORKS, epochs=EPOCHS, patience=PATIENCE,
        batch_size=BATCH, class_weight=CLASS_WEIGHT, condition_name=cond_name,
    )
    cnn_results.append(cnn_res)

    gc.collect()

# ── Step 6: Aggregate results ───────────────────────────────────────────
df_trad = pd.DataFrame(traditional_results)
df_cnn  = pd.DataFrame(cnn_results)
df_all  = pd.concat([df_trad, df_cnn], ignore_index=True)
df_all.to_csv(os.path.join(OUT_DIR, "ablation_master.csv"), index=False)
print("\nResults saved to", os.path.join(OUT_DIR, "ablation_master.csv"))

# ── Step 7: Summary tables ──────────────────────────────────────────────
print("\nBest F1 by condition (traditional):")
pivot_f1 = df_trad.pivot_table(index="condition", columns="model_type", values="f1")
print(pivot_f1.round(4))

if not df_cnn.empty:
    print("\nCNN results:")
    print(df_cnn[["condition", "model_type", "accuracy", "f1"]].round(4))
