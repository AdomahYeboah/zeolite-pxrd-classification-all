"""training module for zeolite PXRD classification."""

import gc, logging, os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from glob import glob
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             matthews_corrcoef, cohen_kappa_score)
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from tensorflow.keras import callbacks
from ._config import *
from .data import (load_target_patterns, load_labeled_exp,
                   _extract_noise_residuals, _extract_mult_envelopes, _sample_noise)
from .augmentation import augment_simulated_set, augment_experimental_set
from .preprocessing import preprocess_exp, smooth_sim
from .simulation import ensure_xy, load_xy, _simulate_batch, _write_worker
from .models import LowAngleMasking, build_multiscale_metric_acnn, build_multiscale_cnn, build_resolution_cnn
from .visualization import plot_average_cams, plot_test_cams, plot_class_cam_gallery

log = logging.getLogger(__name__)


def build_training_set_for_pipeline(X_sim, y_sim, X_exp, y_exp,
                                     use_exp, aug_level,
                                     noise_pool=None, mult_envs=None,
                                     unlabelled=None,
                                     sim_aug_per_class=None,
                                     exp_aug_per_class=None):
    from .augmentation import augment_sim, augment_sim_minimal, augment_exp_full, augment_exp_minimal
    xs, ys = [], []

    if aug_level == "none":
        for part_key in (0, 1):
            for x, ye in zip(X_sim[part_key], y_sim[part_key]):
                xs.append(x); ys.append(int(ye))
        if use_exp:
            for x, ye in zip(X_exp, y_exp):
                xs.append(x); ys.append(int(ye))
        return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.int32)

    aug_sim_fn = augment_sim if aug_level == "full" else augment_sim_minimal
    aug_exp_fn = augment_exp_full if aug_level == "full" else augment_exp_minimal
    sim_per_fw = sim_aug_per_class or N_AUG_SIM_BY_FW
    exp_per_fw = exp_aug_per_class or N_AUG_EXP_BY_FW

    for part_key in (0, 1):
        for x, ye in zip(X_sim[part_key], y_sim[part_key]):
            fw = TARGET_FRAMEWORKS[int(ye)]
            xs.append(x); ys.append(int(ye))
            for _ in range(sim_per_fw.get(fw, 20)):
                xs.append(aug_sim_fn(x, fw)); ys.append(int(ye))

    if use_exp:
        for x, ye in zip(X_exp, y_exp):
            fw = TARGET_FRAMEWORKS[int(ye)]
            xs.append(x); ys.append(int(ye))
            for _ in range(exp_per_fw.get(fw, 20)):
                xs.append(aug_exp_fn(x, fw)); ys.append(int(ye))

    log.info(f"Training set: {len(xs)} samples, label dist: {Counter(ys)}")
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.int32)


def evaluate_full(y_true, y_pred, probs=None, label="Model", verbose=False):
    """Return a result dict with aggregate + per-class metrics."""
    n_cls = len(TARGET_FRAMEWORKS)
    acc   = accuracy_score(y_true, y_pred)
    f1    = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec  = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec   = recall_score(y_true, y_pred, average="macro", zero_division=0)
    mcc   = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_pred)) > 1 else float("nan")
    kappa = cohen_kappa_score(y_true, y_pred) if len(np.unique(y_pred)) > 1 else float("nan")
    f1_per  = f1_score(y_true, y_pred, average=None, labels=range(n_cls), zero_division=0)
    rec_per = recall_score(y_true, y_pred, average=None, labels=range(n_cls), zero_division=0)
    prec_per= precision_score(y_true, y_pred, average=None, labels=range(n_cls), zero_division=0)

    if verbose:
        print(f"\n{'='*56}")
        print(f"  {label}")
        print(f"{'='*56}")
        print(f"  Acc={acc:.4f}  F1={f1:.4f}  MCC={mcc:.4f}  \u03ba={kappa:.4f}")
        print(classification_report(y_true, y_pred, labels=range(n_cls),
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


def evaluate_model(model, X, y, labels, paths, tag, out_dir=None):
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
    print(f"  Accuracy={acc:.4f}  Macro-F1={f1:.4f}  MCC={mcc:.4f}  \u03ba={kappa:.4f}")
    cm = confusion_matrix(y, y_pred, labels=range(len(labels)))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=labels, yticklabels=labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {tag}")
    plt.tight_layout()
    save_dir = out_dir or os.getcwd()
    plt.savefig(os.path.join(save_dir, f"cm_{tag.replace(' ','_')}.png"), dpi=150)
    plt.close()
    print(f"\n  {'File':35s}  {'True':4s}  {'Pred':4s}  {'Conf':5s}  {'OK':3s}")
    print("  " + "-" * 60)
    for pth, ti, pi, pb in zip(paths, y, y_pred, probs):
        ok = "\u2713" if ti == pi else "\u2717"
        print(f"  {os.path.basename(pth):35s}  {labels[ti]:4s}  "
              f"{labels[pi]:4s}  {pb[pi]:.3f}  {ok}")
    return probs, y_pred


def evaluate_model_full(y_true, y_pred, probs, label, verbose=True):
    n_cls = len(TARGET_FRAMEWORKS)
    acc   = accuracy_score(y_true, y_pred)
    f1    = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec  = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec   = recall_score(y_true, y_pred, average="macro", zero_division=0)
    mcc   = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_pred))>1 else float("nan")
    kappa = cohen_kappa_score(y_true, y_pred) if len(np.unique(y_pred))>1 else float("nan")
    f1_per = f1_score(y_true, y_pred, average=None,
                       labels=range(n_cls), zero_division=0)
    if verbose:
        print(f"\n{'='*58}\n  {label}\n{'='*58}")
        print(f"  Acc={acc:.4f}  F1={f1:.4f}  MCC={mcc:.4f}  \u03ba={kappa:.4f}")
        print(classification_report(y_true, y_pred, labels=range(n_cls),
                                     target_names=TARGET_FRAMEWORKS, zero_division=0))
    result = dict(pipeline=label, accuracy=acc, precision=prec, recall=rec,
                  f1=f1, mcc=mcc, kappa=kappa)
    for i, fw in enumerate(TARGET_FRAMEWORKS):
        result[f"f1_{fw}"] = float(f1_per[i])
    top_k = np.argsort(probs, axis=1)[:, -2:]
    result["top2"] = float(np.mean([y_true[i] in top_k[i] for i in range(len(y_true))]))
    return result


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


def run_cnn_model(variant, X_tr, y_tr, X_test, y_test, target_frameworks,
                  epochs=EPOCHS, patience=PATIENCE, batch_size=BATCH,
                  class_weight=CLASS_WEIGHT, condition_name=None, validation_data=None):
    tf.keras.backend.clear_session(); gc.collect()
    build_fn = build_multiscale_cnn if variant == "multiscale" else build_resolution_cnn
    model    = build_fn(len(target_frameworks), N_GRID)
    tag      = f"CNN-{variant}"

    cb = [
        callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                 restore_best_weights=True, min_delta=1e-4),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                     patience=max(5, patience//3), min_lr=1e-5),
    ]
    if validation_data is not None:
        X_vl, y_vl = validation_data
        hist = model.fit(
            X_tr[..., np.newaxis], y_tr,
            validation_data=(X_vl[..., np.newaxis], y_vl),
            epochs=epochs, batch_size=batch_size, class_weight=class_weight,
            callbacks=cb, verbose=1,
        )
    else:
        X_aug = X_tr[..., np.newaxis]
        hist = model.fit(
            X_aug, y_tr,
            epochs=epochs, batch_size=batch_size, class_weight=class_weight,
            callbacks=cb, verbose=1,
        )

    best_ep = int(np.argmin(hist.history.get("val_loss", hist.history["loss"]))) + 1
    log.info(f"[{tag}] best_ep={best_ep}")

    probs  = model.predict(X_test[..., np.newaxis], verbose=0)
    y_pred = np.argmax(probs, axis=1)
    rec    = evaluate_full(y_test, y_pred, probs, tag, verbose=True)
    rec["condition"]  = condition_name or tag
    rec["model_type"] = f"CNN_{variant}"
    rec["best_epoch"] = best_ep

    del model; gc.collect(); tf.keras.backend.clear_session()
    return rec


def run_experimental_kfold(X_sim, y_sim, X_exp_all, y_exp_all, exp_paths, fold=5, model_dir=None, out_dir=None):
    encoder = LabelEncoder().fit(TARGET_FRAMEWORKS)
    kf      = KFold(n_splits=min(fold, len(X_exp_all)), shuffle=True, random_state=3)
    rows    = []
    save_dir = out_dir or os.getcwd()
    md_dir   = model_dir or os.getcwd()
    for k, (tr_idx, te_idx) in enumerate(kf.split(X_exp_all, y_exp_all)):
        log.info(f"Fold {k}")
        X_sim_aug, y_sim_aug = augment_simulated_set(X_sim, y_sim, encoder)
        X_exp_aug, y_exp_aug = augment_experimental_set(X_exp_all[tr_idx],
                                                         y_exp_all[tr_idx], encoder)
        X_tr = np.concatenate([X_sim_aug, X_exp_aug], axis=0)
        y_tr = np.concatenate([y_sim_aug, y_exp_aug], axis=0)
        X_vl = X_exp_all[te_idx]; y_vl = y_exp_all[te_idx]
        mp   = os.path.join(md_dir, f"fold{k}.keras")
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
    df.to_csv(os.path.join(save_dir, "kfold_metrics.csv"), index=False)
    print(df)
    print(f"Mean CV accuracy: {df['accuracy'].mean():.4f}  \u00b1{df['accuracy'].std():.4f}")
    return rows


def run_traditional_models(X_tr, y_tr, X_test, y_test, target_frameworks,
                           condition_name=None, verbose=False):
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

    results = []
    for name, model in model_configs:
        if name == "GBC":
            sw = compute_sample_weight("balanced", y=y_tr)
            model.fit(X_tr_sc, y_tr, sample_weight=sw)
        else:
            model.fit(X_tr_sc, y_tr)

        y_pred  = model.predict(X_te_sc)
        y_probs = model.predict_proba(X_te_sc)
        label   = f"{name} | {condition_name}" if condition_name else name
        rec     = evaluate_full(y_test, y_pred, y_probs, label, verbose=verbose)
        rec["condition"]  = condition_name or ""
        rec["model_type"] = name
        results.append(rec)
        print(f"  [{name:6s}] acc={rec['accuracy']:.3f}  F1={rec['f1']:.3f}  MCC={rec['mcc']:.3f}")

    return results


def top_k_acc(y_true, probs, k):
    top_k = np.argsort(probs, axis=1)[:, -k:]
    return float(np.mean([y_true[i] in top_k[i] for i in range(len(y_true))]))


def train_cnn(model, X_tr, y_tr, tag, validation_data=None, epochs=EPOCHS,
              patience=PATIENCE, batch_size=BATCH, class_weight=CLASS_WEIGHT):
    cb = [
        callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                 restore_best_weights=True, min_delta=1e-4),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                     patience=max(5, patience//3), min_lr=1e-5),
    ]
    val_kw = {}
    if validation_data is not None:
        X_vl, y_vl = validation_data
        val_kw["validation_data"] = (X_vl[..., np.newaxis], y_vl)

    hist = model.fit(
        X_tr[..., np.newaxis], y_tr,
        epochs=epochs, batch_size=batch_size, class_weight=class_weight,
        callbacks=cb, verbose=1, **val_kw,
    )
    best_ep = int(np.argmin(hist.history["val_loss"] if validation_data is not None else hist.history["loss"])) + 1
    log.info(f"[{tag}] best_ep={best_ep}")
    return model, hist, best_ep


def train_final_and_cam(X_sim, y_sim, X_anchor, y_anchor, X_test, y_test,
                        test_paths, model_dir=None, out_dir=None):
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
    md_dir = model_dir or os.getcwd()
    save_dir = out_dir or os.getcwd()
    mp    = os.path.join(md_dir, "multiscale_final.keras")
    model, hist = train_one_model(X_tr, y_tr, X_vl, y_vl, mp, "final")
    if FINE_TUNE_ON_EXPERIMENTAL_ANCHORS and len(X_anchor) > 0:
        evaluate_model(model, X_test, y_test, TARGET_FRAMEWORKS, test_paths,
                       "holdout_pre_finetune", out_dir=save_dir)
    model, _ = fine_tune_on_experimental_anchors(model, X_sim_aug, y_sim_aug,
                                                  X_anchor, y_anchor, mp)
    probs, pred = evaluate_model(model, X_test, y_test, TARGET_FRAMEWORKS,
                                  test_paths, "final_holdout", out_dir=save_dir)
    plot_average_cams(model, X_sim, y_sim)
    plot_test_cams(model, X_test, y_test, pred, probs, test_paths)
    plot_class_cam_gallery(model, X_test, y_test, pred, probs, test_paths)
    return model, hist, probs, pred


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
    log.info(f"{tag} \u2014 best_epoch={best_ep}  val_loss={min(hist.history['val_loss']):.4f}")
    return model, hist
