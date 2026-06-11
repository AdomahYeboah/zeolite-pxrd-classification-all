"""visualization module for zeolite PXRD classification."""

import gc, logging, os
from glob import glob
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers
from ._config import TTH_GRID, TTH_MIN, TTH_MAX, STEP, N_GRID, TARGET_FRAMEWORKS, OUT_DIR, CAM_DIR
from .preprocessing import preprocess_exp, smooth_sim

log = logging.getLogger(__name__)

def compute_cam(model, x_1d, class_idx=None):
    inp = x_1d[np.newaxis, :, np.newaxis].astype(np.float32)
    conv_layer = (model.get_layer("cam_conv")
                  if any(l.name == "cam_conv" for l in model.layers)
                  else next(l for l in reversed(model.layers)
                            if isinstance(l, layers.Conv1D)))
    cam_model = tf.keras.Model(inputs=model.inputs,
                                outputs=[conv_layer.output, model.output])
    with tf.GradientTape() as tape:
        features, results = cam_model(inp, training=False)
        pred_cls = (int(tf.argmax(results[0]).numpy())
                    if class_idx is None else int(class_idx))
        score = results[:, pred_cls]
    grads   = tape.gradient(score, features)
    weights = tf.reduce_mean(grads, axis=1)[0]
    cam_raw = tf.reduce_sum(features[0] * weights, axis=-1).numpy()
    cam_raw = np.maximum(cam_raw, 0)
    if cam_raw.max() > 0:
        cam_raw = cam_raw / cam_raw.max()
    x_old = np.linspace(TTH_MIN, TTH_MAX, len(cam_raw))
    cam   = np.interp(TTH_GRID, x_old, cam_raw).astype(np.float32)
    return cam, pred_cls, results.numpy()[0]


def diagnose_exp_resolution(folders, label="EXP"):
    """
    Print a per-file resolution summary for all .xy files in folders.
    Call before training to confirm anti-alias filter is active where needed.
    """
    print(f"\n{'='*80}")
    print(f"[FIX-3] Resolution diagnosis — {label}  (model grid STEP={STEP}°)")
    print(f"{'='*80}")
    hdr = f"{'file':40s}  {'n_pts':>6}  {'step':>7}  {'decim':>6}  {'aa_active':>9}"
    print(hdr); print("-" * len(hdr))
    warned = []
    for folder in ([folders] if isinstance(folders, str) else folders):
        for p in sorted(glob(f"{folder}/*.xy")):
            try:
                d = np.loadtxt(p)
            except Exception:
                continue
            if d.ndim < 2 or d.shape[1] < 2:
                continue
            tth  = d[:, 0]
            diffs = np.diff(tth)
            med   = float(np.median(diffs))
            decim = STEP / med if med > 0 else float("nan")
            aa    = "YES" if med < STEP * 0.75 else "no"
            if aa == "YES":
                warned.append(os.path.basename(p))
            print(f"{os.path.basename(p):40s}  {len(tth):>6}  {med:>7.4f}  {decim:>6.2f}  {aa:>9}")
    if warned:
        print(f"\n  ⚠  {len(warned)} file(s) will be anti-alias resampled.")
    else:
        print("\n  ✓  All files match or are coarser than the model grid.")
    print("=" * 80 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════


def plot_average_cams(model, X_sim, y_sim):
    avg_cams = []
    for cls, fw in enumerate(TARGET_FRAMEWORKS):
        cams = [compute_cam(model, smooth_sim(x), cls)[0]
                for x in X_sim[y_sim == cls]]
        avg_cams.append(np.mean(cams, axis=0) if cams else np.zeros(N_GRID))
    mat = np.array(avg_cams)
    fig, ax = plt.subplots(figsize=(13, 3.5))
    im = ax.imshow(mat, aspect="auto", cmap="hot",
                   extent=[TTH_MIN, TTH_MAX, len(TARGET_FRAMEWORKS), 0])
    ax.set_yticks(np.arange(len(TARGET_FRAMEWORKS)) + 0.5)
    ax.set_yticklabels(TARGET_FRAMEWORKS, fontsize=10)
    ax.set_xlabel("2θ (°)", fontsize=10)
    ax.set_title("Average Grad-CAM — Multiscale Metric CNN", fontsize=11)
    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cbar.set_label("CAM activation", fontsize=9)
    plt.tight_layout()
    out_path = f"{OUT_DIR}/avg_cams.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    log.info(f"Saved average CAMs → {out_path}")


def plot_avg_cams(model, X_sim_proc, y_sim_enc_arr, tag):
    avg_cams = []
    for cls, fw in enumerate(TARGET_FRAMEWORKS):
        subset = X_sim_proc[y_sim_enc_arr==cls]
        cams   = [compute_cam(model, x, cls)[0] for x in subset[:30]]
        avg_cams.append(np.mean(cams, axis=0) if cams else np.zeros(N_GRID))
    mat = np.array(avg_cams)
    fig, ax = plt.subplots(figsize=(13, 3.5))
    im = ax.imshow(mat, aspect="auto", cmap="hot",
                   extent=[TTH_MIN,TTH_MAX,len(TARGET_FRAMEWORKS),0])
    ax.set_yticks(np.arange(len(TARGET_FRAMEWORKS))+0.5)
    ax.set_yticklabels(TARGET_FRAMEWORKS, fontsize=10)
    ax.set_xlabel("2\u03b8 (\u00b0)"); ax.set_title(f"Avg Grad-CAM \u2014 {tag}", fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label="CAM activation")
    plt.tight_layout()
    out = f"{OUT_DIR}/avg_cam_{tag}.png"
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    log.info(f"Saved avg CAM \u2192 {out}")

def plot_class_cam_gallery(model, X_test, y_test, pred, probs, test_paths, max_per_class=3):
    from_each = {fw: [] for fw in TARGET_FRAMEWORKS}
    for x, true_i, pred_i, p, path in zip(X_test, y_test, pred, probs, test_paths):
        fw = TARGET_FRAMEWORKS[int(true_i)]
        if len(from_each[fw]) < max_per_class:
            cam, _, _ = compute_cam(model, x, int(pred_i))
            from_each[fw].append((x, cam, true_i, pred_i, float(p[pred_i]),
                                   os.path.basename(path)))
    n_col = max_per_class
    n_row = len(TARGET_FRAMEWORKS)
    fig, axes = plt.subplots(n_row, n_col, figsize=(4.5 * n_col, 3.5 * n_row))
    if n_row == 1: axes = axes[np.newaxis, :]
    if n_col == 1: axes = axes[:, np.newaxis]
    for r, fw in enumerate(TARGET_FRAMEWORKS):
        for c, item in enumerate(from_each[fw]):
            x_pat, cam, ti, pi, conf, fname = item
            ax = axes[r, c]
            ax2 = ax.twinx()
            ax.fill_between(TTH_GRID, 0, cam, color="orange", alpha=0.4)
            ax2.plot(TTH_GRID, x_pat, color="steelblue", lw=0.9)
            ax2.set_ylim(0, None)
            ax.set_ylim(0, 1.1)
            ax.set_yticks([])
            ax2.set_yticks([])
            correct = "✓" if ti == pi else "✗"
            ax.set_title(f"{fw} → pred={TARGET_FRAMEWORKS[int(pi)]} {correct}\n"
                         f"conf={conf:.2f}  {fname}", fontsize=7)
            ax.set_xlabel("2θ (°)", fontsize=7)
        for c in range(len(from_each[fw]), n_col):
            axes[r, c].axis("off")
    plt.suptitle("Grad-CAM gallery — Multiscale Metric CNN", fontsize=12, y=1.01)
    plt.tight_layout()
    out = f"{OUT_DIR}/cam_gallery.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved CAM gallery → {out}")


# ═════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════════════════════


def plot_pattern_cam(path, x_pat, cam, title):
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True,
                              gridspec_kw={"height_ratios": [0.18, 1]})
    axes[0].imshow(cam[np.newaxis, :], cmap="plasma", aspect="auto",
                   extent=[TTH_MIN, TTH_MAX, 0, 1], vmin=0, vmax=1)
    axes[0].set_yticks([])
    axes[0].set_title(title, fontsize=9, pad=3)
    axes[1].plot(TTH_GRID, x_pat, color="steelblue", lw=1.0, label="Pattern")
    axes[1].fill_between(TTH_GRID, 0, cam * x_pat.max(),
                          color="orange", alpha=0.35, label="CAM weight")
    axes[1].set_xlabel("2θ (°)")
    axes[1].set_ylabel("Normalised intensity")
    axes[1].legend(fontsize=8, loc="upper right")
    plt.tight_layout(h_pad=0.2)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_test_cams(model, X_test, y_test, pred, probs, test_paths):
    os.makedirs(CAM_DIR, exist_ok=True)
    for i, (x, true_i, pred_i, p, path) in enumerate(
            zip(X_test, y_test, pred, probs, test_paths)):
        cam, _, _ = compute_cam(model, x, int(pred_i))
        correct   = "✓" if int(true_i) == int(pred_i) else "✗"
        title = (f"{os.path.basename(path)}  "
                 f"true={TARGET_FRAMEWORKS[int(true_i)]}  "
                 f"pred={TARGET_FRAMEWORKS[int(pred_i)]}  "
                 f"conf={float(p[pred_i]):.3f}  {correct}")
        out = f"{CAM_DIR}/{os.path.splitext(os.path.basename(path))[0]}_cam.png"
        plot_pattern_cam(out, x, cam, title)
        if (i + 1) % 5 == 0:
            gc.collect()
    log.info(f"Saved {len(X_test)} CAM plots → {CAM_DIR}/")


