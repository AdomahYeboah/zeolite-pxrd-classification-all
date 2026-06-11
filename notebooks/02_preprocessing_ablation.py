"""
Zeolite XRD — Preprocessing Pipeline Ablation
================================================
Compares SNIP, Savitzky-Golay, Lanczos anti-alias, Oviedo,
and the combined "current" pipeline on a fixed CNN model.

Usage:
  python notebooks/02_preprocessing_ablation.py
"""
import gc, logging, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from zeolite_pxrd._config import *
from zeolite_pxrd.data import *
from zeolite_pxrd.preprocessing import *
from zeolite_pxrd.simulation import ensure_xy, load_xy, _write_worker
from zeolite_pxrd.models import build_resolution_cnn
from zeolite_pxrd.training import evaluate_model_full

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

    X_sim = load_raw_sim(iza_xy) + load_raw_sim(cod_xy)
    X_sim = [preproc_sim_fn(p) for p in X_sim]
    y_sim = [0]*242 + [1]*947  # IZA=0, COD=1 (example; adjust for 4-class)

    X_exp = [preproc_exp_fn(p) for p in X_exp_raw]

    X_all = np.array(X_sim + X_exp)
    y_all = np.array(y_sim + list(range(len(X_exp_raw))))

    # Train + eval on fixed CNN
    res = evaluate_model_full(X_all, y_all, build_resolution_cnn, n_splits=5)
    res["pipeline"] = name
    results.append(res)
    gc.collect()

df = pd.DataFrame(results)
print("\nSummary:")
print(df[["pipeline", "accuracy", "f1"]].round(4))
df.to_csv("preprocessing_ablation_results.csv", index=False)
