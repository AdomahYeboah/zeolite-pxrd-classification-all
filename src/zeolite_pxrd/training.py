"""training module for zeolite PXRD classification."""

import gc, logging, os
import numpy as np
import pandas as pd
import tensorflow as tf
from collections import Counter
from glob import glob
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import callbacks
from ._config import *
from .data import load_target_patterns, load_labeled_exp, _extract_noise_residuals, _extract_mult_envelopes, _sample_noise
from .augmentation import augment_simulated_set, augment_experimental_set
from .preprocessing import preprocess_exp, smooth_sim
from .simulation import ensure_xy, load_xy, _simulate_batch, _write_worker
from .models import LowAngleMasking, build_multiscale_metric_acnn, build_multiscale_cnn, build_resolution_cnn

def build_test_set_for_pipeline(pipeline_name):
    """Apply pipeline to test patterns."""
    exp_fn, _ = PIPELINES[pipeline_name]
    return np.array([exp_fn(p) for p in test_paths], dtype=np.float32)

def build_training_set(condition_name):
    """
    Build an augmented training set for the given condition.

    Returns X_tr (N, N_GRID) float32  and  y_tr (N,) int32.
    """
    cfg     = ABLATION_CONDITIONS[condition_name]
    use_exp = cfg["use_exp"]
    aug     = cfg["aug"]     # "none" | "minimal" | "full"


def build_training_set_for_pipeline(pipeline_name):
    """
    Build training set where BOTH simulated and experimental patterns are
    preprocessed using the named pipeline throughout.

    Returns X_tr, y_tr, X_vl (validation = preprocessed simulated val set)
    """
    exp_fn, sim_fn = PIPELINES[pipeline_name]

    # Preprocessed validation set (for EarlyStopping)
    X_vl = np.array([sim_fn(x) for x in X_sim_vl_raw], dtype=np.float32)

    # ── Simulated training ────────────────────────────────────────────────────
    xs, ys = [], []
    for x_raw, yi in zip(X_sim_tr_raw, y_sim_tr):
        fw = TARGET_FRAMEWORKS[int(yi)]
        xs.append(sim_fn(x_raw))          # base pattern, pipeline applied
        ys.append(int(yi))
        for _ in range(N_AUG_SIM_BY_FW.get(fw, 20)):
            xs.append(_augment_raw(x_raw, fw, sim_fn))
            ys.append(int(yi))

    # ── Experimental anchors ─────────────────────────────────────────────────
    # Pre-process experimental patterns from raw
    for x_raw, path, ye in zip(X_anchor_raw, anchor_paths, y_anchor_enc):
        fw  = TARGET_FRAMEWORKS[int(ye)]
        # Apply the experimental preprocessing pipeline from the raw file
        x_proc = exp_fn(path)
        xs.append(x_proc); ys.append(int(ye))
        for _ in range(N_AUG_EXP_BY_FW.get(fw, 20)):
            xs.append(_augment_exp_raw(x_raw, fw, x_proc, sim_fn))
            ys.append(int(ye))

    X_tr = np.array(xs, dtype=np.float32)
    y_tr = np.array(ys, dtype=np.int32)
    log.info(f"[{pipeline_name}] train: {len(X_tr)}  val: {len(X_vl)}  "
             f"label dist: {Counter(y_tr)}")
    return X_tr, y_tr, X_vl



def evaluate_full(y_true, y_pred, probs=None, label="Model", verbose=False):
    """Return a result dict with aggregate + per-class metrics."""
    acc   = accuracy_score(y_true, y_pred)
    f1    = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec  = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec   = recall_score(y_true, y_pred, average="macro", zero_division=0)
    mcc   = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_pred)) > 1 else float("nan")
    kappa = cohen_kappa_score(y_true, y_pred) if len(np.unique(y_pred)) > 1 else float("nan")
    f1_per  = f1_score(y_true, y_pred, average=None, labels=range(n_classes), zero_division=0)
    rec_per = recall_score(y_true, y_pred, average=None, labels=range(n_classes), zero_division=0)
    prec_per= precision_score(y_true, y_pred, average=None, labels=range(n_classes), zero_division=0)

    if verbose:
        print(f"\n{'='*56}")
        print(f"  {label}")
        print(f"{'='*56}")
        print(f"  Acc={acc:.4f}  F1={f1:.4f}  MCC={mcc:.4f}  κ={kappa:.4f}")
        print(classification_report(y_true, y_pred, labels=range(n_classes),
                                     target_names=TARGET_FRAMEWORKS, zero_division=0))

    rec = dict(model=label, accuracy=acc, precision=prec, recall=rec,
               f1=f1, mcc=mcc, kappa=kappa)
    for i, fw in enumerate(TARGET_FRAMEWORKS):
        rec[f"f1_{fw}"]   = float(f1_per[i])
        rec[f"prec_{fw}"] = float(prec_per[i])
        rec[f"rec_{fw}"]  = float(rec_per[i])
    if probs is not None:
        rec["top2"] = top_k_acc(y_true, probs, 2)
        rec["top3"] = top_k_acc(y_true, probs, 3)
    return rec


def evaluate_model(model, X, y, labels, paths, tag):
    probs  = model.predict(X[..., np.newaxis], verbose=0)
    y_pred = np.argmax(probs, axis=1)
    print("\n" + "=" * 68)
    print(f"  EVALUATION — {tag}")
    print("=" * 68)
    print(classification_report(y, y_pred, labels=range(len(labels)),
                                 target_names=labels, zero_division=0))
    acc   = accuracy_score(y, y_pred)
    f1    = f1_score(y, y_pred, average="macro", zero_division=0)
    mcc   = matthews_corrcoef(y, y_pred) if len(np.unique(y_pred)) > 1 else float("nan")
    kappa = cohen_kappa_score(y, y_pred) if len(np.unique(y_pred)) > 1 else float("nan")
    print(f"  Accuracy={acc:.4f}  Macro-F1={f1:.4f}  MCC={mcc:.4f}  κ={kappa:.4f}")
    cm = confusion_matrix(y, y_pred, labels=range(len(labels)))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=labels, yticklabels=labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {tag}")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/cm_{tag.replace(' ','_')}.png", dpi=150)
    plt.close()
    print(f"\n  {'File':35s}  {'True':4s}  {'Pred':4s}  {'Conf':5s}  {'OK':3s}")
    print("  " + "-" * 60)
    for pth, ti, pi, pb in zip(paths, y, y_pred, probs):
        ok = "✓" if ti == pi else "✗"
        print(f"  {os.path.basename(pth):35s}  {labels[ti]:4s}  "
              f"{labels[pi]:4s}  {pb[pi]:.3f}  {ok}")
    return probs, y_pred


# ═════════════════════════════════════════════════════════════════════════════
# K-FOLD CROSS-VALIDATION + FINAL TRAINING
# ══════════════════════════════════════════════════════════════════════════════


def evaluate_model_full(y_true, y_pred, probs, label, verbose=True):
    acc   = accuracy_score(y_true, y_pred)
    f1    = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec  = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec   = recall_score(y_true, y_pred, average="macro", zero_division=0)
    mcc   = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_pred))>1 else float("nan")
    kappa = cohen_kappa_score(y_true, y_pred) if len(np.unique(y_pred))>1 else float("nan")
    f1_per = f1_score(y_true, y_pred, average=None,
                       labels=range(n_classes), zero_division=0)
    if verbose:
        print(f"\n{'='*58}\n  {label}\n{'='*58}")
        print(f"  Acc={acc:.4f}  F1={f1:.4f}  MCC={mcc:.4f}  \u03ba={kappa:.4f}")
        print(classification_report(y_true, y_pred, labels=range(n_classes),
                                     target_names=TARGET_FRAMEWORKS, zero_division=0))
    result = dict(pipeline=label, accuracy=acc, precision=prec, recall=rec,
                  f1=f1, mcc=mcc, kappa=kappa)
    for i, fw in enumerate(TARGET_FRAMEWORKS):
        result[f"f1_{fw}"] = float(f1_per[i])
    top_k = np.argsort(probs, axis=1)[:, -2:]
    result["top2"] = float(np.mean([y_true[i] in top_k[i] for i in range(len(y_true))]))
    return result
# Initialise noise/envelope pools using 'current' pipeline to preprocess unlabeled

def fine_tune_on_experimental_anchors(model, X_sim_aug, y_sim_aug,
                                       X_anchor, y_anchor, model_path):
    if not FINE_TUNE_ON_EXPERIMENTAL_ANCHORS or len(X_anchor) == 0:
        return model, None
    rng = np.random.default_rng(RANDOM_SEED)
    encoder = LabelEncoder().fit(TARGET_FRAMEWORKS)
    X_exp_aug, y_exp_aug = augment_experimental_set(X_anchor, y_anchor, encoder)
    exp_idx    = []
    replay_idx = []
    for cls in range(len(TARGET_FRAMEWORKS)):
        ci = np.flatnonzero(y_exp_aug == cls)
        if len(ci):
            exp_idx.extend(rng.choice(ci, size=min(FINE_TUNE_EXP_PER_CLASS, len(ci)), replace=False))
        ci2 = np.flatnonzero(y_sim_aug == cls)
        if len(ci2):
            replay_idx.extend(rng.choice(ci2, size=min(SIM_REPLAY_PER_CLASS, len(ci2)), replace=False))
    X_ft = np.concatenate([X_exp_aug[exp_idx], X_sim_aug[replay_idx]], axis=0)
    y_ft = np.concatenate([y_exp_aug[exp_idx], y_sim_aug[replay_idx]], axis=0)
    order = rng.permutation(len(X_ft))
    X_ft, y_ft = X_ft[order], y_ft[order]
    log.info(f"Fine-tuning: {X_ft.shape}  labels={Counter(y_ft)}")
    model.compile(optimizer=tf.keras.optimizers.Adam(FINE_TUNE_LR),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    hist = model.fit(
        X_ft[..., np.newaxis], y_ft,
        epochs=FINE_TUNE_EPOCHS, batch_size=min(32, BATCH),
        class_weight=FINE_TUNE_CLASS_WEIGHT,
        callbacks=[callbacks.EarlyStopping(monitor="loss", patience=4,
                                            restore_best_weights=True, min_delta=1e-4)],
        verbose=1,
    )
    model.save(model_path)
    return model, hist


# ══════════════════════════════════════════════════════════════════════════════
# GRAD-CAM
# ══════════════════════════════════════════════════════════════════════════════


def run_cnn_model(X_tr, y_tr, condition_name, results_store, variant="multiscale"):
    tf.keras.backend.clear_session(); gc.collect()
    build_fn = build_multiscale_cnn if variant == "multiscale" else build_resolution_cnn
    model    = build_fn(n_classes, N_GRID)
    tag      = f"CNN-{variant} | {condition_name}"
    model, hist, best_ep = train_cnn(model, X_tr, y_tr, tag)

    probs  = model.predict(X_test[..., np.newaxis], verbose=0)
    y_pred = np.argmax(probs, axis=1)
    rec    = evaluate_full(y_test, y_pred, probs, tag, verbose=True)
    rec["condition"]  = condition_name
    rec["model_type"] = f"CNN_{variant}"
    rec["best_epoch"] = best_ep
    results_store.append(rec)

    del model; gc.collect(); tf.keras.backend.clear_session()
    return results_store


def run_experimental_kfold(X_sim, y_sim, X_exp_all, y_exp_all, exp_paths, fold=5):
    encoder = LabelEncoder().fit(TARGET_FRAMEWORKS)
    kf      = KFold(n_splits=min(fold, len(X_exp_all)), shuffle=True, random_state=3)
    rows    = []
    for k, (tr_idx, te_idx) in enumerate(kf.split(X_exp_all, y_exp_all)):
        log.info(f"Fold {k}")
        X_sim_aug, y_sim_aug = augment_simulated_set(X_sim, y_sim, encoder)
        X_exp_aug, y_exp_aug = augment_experimental_set(X_exp_all[tr_idx],
                                                         y_exp_all[tr_idx], encoder)
        X_tr = np.concatenate([X_sim_aug, X_exp_aug], axis=0)
        y_tr = np.concatenate([y_sim_aug, y_exp_aug], axis=0)
        X_vl = X_exp_all[te_idx]; y_vl = y_exp_all[te_idx]
        mp   = f"{MODEL_DIR}/fold{k}.keras"
        mdl, _ = train_one_model(X_tr, y_tr, X_vl, y_vl, mp, f"fold{k}")
        probs  = mdl.predict(X_vl[..., np.newaxis], verbose=0)
        y_pred = np.argmax(probs, axis=1)
        rows.append({
            "fold": k,
            "accuracy":   accuracy_score(y_vl, y_pred),
            "macro_f1":   f1_score(y_vl, y_pred, average="macro", zero_division=0),
            "mcc":        matthews_corrcoef(y_vl, y_pred) if len(np.unique(y_pred))>1 else float("nan"),
        })
        del X_sim_aug, X_exp_aug, X_tr, y_tr
        tf.keras.backend.clear_session(); gc.collect()
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/kfold_metrics.csv", index=False)
    print(df)
    print(f"Mean CV accuracy: {df['accuracy'].mean():.4f}  ±{df['accuracy'].std():.4f}")
    return rows


def run_traditional_models(X_tr, y_tr, condition_name, results_store, verbose=False):
    """
    Fit KNN, SVM, RF, ExtraTrees, GBC on X_tr/y_tr with a fresh StandardScaler
    and evaluate on the fixed experimental test set X_test / y_test.
    """
    scaler  = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_test)

    model_configs = [
        ("KNN",    KNeighborsClassifier(n_neighbors=3, weights="uniform", metric="euclidean")),
        ("SVM",    SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced",
                       probability=True, random_state=RANDOM_SEED)),
        ("RF",     RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                           random_state=RANDOM_SEED, n_jobs=-1)),
        ("ExTree", ExtraTreesClassifier(n_estimators=300, class_weight="balanced",
                                          random_state=RANDOM_SEED, n_jobs=-1)),
        ("GBC",    GradientBoostingClassifier(n_estimators=250, learning_rate=0.05,
                                                max_depth=5, subsample=0.8,
                                                random_state=RANDOM_SEED)),
    ]

    for name, model in model_configs:
        if name == "GBC":
            sw = compute_sample_weight("balanced", y=y_tr)
            model.fit(X_tr_sc, y_tr, sample_weight=sw)
        else:
            model.fit(X_tr_sc, y_tr)

        y_pred  = model.predict(X_te_sc)
        y_probs = model.predict_proba(X_te_sc)
        label   = f"{name} | {condition_name}"
        rec     = evaluate_full(y_test, y_pred, y_probs, label, verbose=verbose)
        rec["condition"]  = condition_name
        rec["model_type"] = name
        results_store.append(rec)
        print(f"  [{name:6s}] acc={rec['accuracy']:.3f}  F1={rec['f1']:.3f}  MCC={rec['mcc']:.3f}")

    return results_store


def top_k_acc(y_true, probs, k):
    top_k = np.argsort(probs, axis=1)[:, -k:]
    return float(np.mean([y_true[i] in top_k[i] for i in range(len(y_true))]))



def train_cnn(model, X_tr, y_tr, tag):
    cb = [
        callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                 restore_best_weights=True, min_delta=1e-4),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                     patience=max(5, PATIENCE//3), min_lr=1e-5),
    ]
    hist = model.fit(
        X_tr[..., np.newaxis], y_tr,
        validation_data=(X_vl_sm[..., np.newaxis], y_sim_vl),
        epochs=EPOCHS, batch_size=BATCH, class_weight=CLASS_WEIGHT,
        callbacks=cb, verbose=1,
    )
    best_ep = int(np.argmin(hist.history["val_loss"])) + 1
    log.info(f"[{tag}] best_ep={best_ep}  val_loss={min(hist.history['val_loss']):.4f}")
    return model, hist, best_ep



def train_final_and_cam(X_sim, y_sim, X_anchor, y_anchor, X_test, y_test, test_paths):
    encoder = LabelEncoder().fit(TARGET_FRAMEWORKS)
    tr_idx, vl_idx = train_test_split(np.arange(len(X_sim)), test_size=0.2,
                                       random_state=RANDOM_SEED, stratify=y_sim)
    X_sim_aug, y_sim_aug = augment_simulated_set(X_sim[tr_idx], y_sim[tr_idx], encoder)
    X_exp_aug, y_exp_aug = augment_experimental_set(X_anchor, y_anchor, encoder)
    X_tr = np.concatenate([X_sim_aug, X_exp_aug], axis=0)
    y_tr = np.concatenate([y_sim_aug, y_exp_aug], axis=0)
    X_vl = np.array([smooth_sim(x) for x in X_sim[vl_idx]], dtype=np.float32)
    y_vl = y_sim[vl_idx]
    log.info(f"Final training set: {X_tr.shape}  labels={Counter(y_tr)}")
    mp    = f"{MODEL_DIR}/multiscale_final.keras"
    model, hist = train_one_model(X_tr, y_tr, X_vl, y_vl, mp, "final")
    if FINE_TUNE_ON_EXPERIMENTAL_ANCHORS and len(X_anchor) > 0:
        evaluate_model(model, X_test, y_test, TARGET_FRAMEWORKS, test_paths, "holdout_pre_finetune")
    model, _ = fine_tune_on_experimental_anchors(model, X_sim_aug, y_sim_aug, X_anchor, y_anchor, mp)
    probs, pred = evaluate_model(model, X_test, y_test, TARGET_FRAMEWORKS, test_paths, "final_holdout")
    plot_average_cams(model, X_sim, y_sim)
    plot_test_cams(model, X_test, y_test, pred, probs, test_paths)
    plot_class_cam_gallery(model, X_test, y_test, pred, probs, test_paths)
    return model, hist, probs, pred


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════


def train_one_model(X_train, y_train, X_val, y_val, model_path, tag):
    tf.keras.backend.clear_session()
    model = build_multiscale_metric_acnn(len(TARGET_FRAMEWORKS), N_GRID)
    model.summary()
    cb = [
        callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                 restore_best_weights=True, min_delta=1e-4),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=max(5, PATIENCE//3), min_lr=1e-5),
    ]
    hist = model.fit(
        X_train[..., np.newaxis], y_train,
        validation_data=(X_val[..., np.newaxis], y_val),
        epochs=EPOCHS, batch_size=BATCH, class_weight=CLASS_WEIGHT,
        callbacks=cb, verbose=1,
    )
    model.save(model_path)
    best_ep = int(np.argmin(hist.history["val_loss"])) + 1
    log.info(f"{tag} — best_epoch={best_ep}  val_loss={min(hist.history['val_loss']):.4f}")
    return model, hist


