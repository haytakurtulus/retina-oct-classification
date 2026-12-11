"""
Stage 3: Classical Baseline — HOG + Linear SVM
Dataset: VS02 Kermany Retina OCT (Frozen Leak-Free Splits)

Protocol:
- Extracts 1,764-dim HOG descriptors on 128x128 direct-resized grayscale OCT images
  using OpenCV's C++ HOGDescriptor (multiprocessing across CPU cores).
- Fits StandardScaler strictly on `train` (43,010 images).
- Compares Unbalanced (`class_weight=None`) vs Balanced (`class_weight='balanced'`)
  and tunes regularization C in {0.001, 0.01, 0.1, 1.0} strictly on `val_non512` Macro-F1.
- Evaluates the single finalized classical baseline ONCE on official `test` (n=1,000)
  plus sensitivity analysis excluding the 6 MD5-conflicting test images (n=994).
- Measures batch_size=1 CPU latency on 100 images (after 10 warmups).
- Saves JSON summary, 300 dpi figures, and appends a standardized row to `results.csv`.
"""

from __future__ import annotations

import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve, auc
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import LinearSVC

from metrics_utils import (
    CLASS_ORDER,
    CLASS_TO_IDX,
    append_result_row,
    bootstrap_macro_f1_ci,
    compute_classification_metrics,
    softmax_np,
)

WIN_SIZE = (128, 128)
CELL_PIXELS = 16
BLOCK_CELLS = 2
NBINS = 9


def compute_hog_dalal_triggs(gray_128: np.ndarray) -> np.ndarray:
    """Exact Dalal & Triggs (2005) HOG descriptor (128x128 -> 1,764-dim).

    - 16x16 pixel cells (8x8 cell grid), 9 unsigned orientation bins [0, 180 deg)
      with linear soft voting between adjacent bins.
    - 2x2 overlapping cell blocks (7x7 blocks) with L2-Hys normalization (clip=0.2).
    """
    img = gray_128.astype(np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)  # [0, 180)

    bin_w = 180.0 / NBINS
    bin_f = ang / bin_w
    bin0 = np.floor(bin_f).astype(np.int32) % NBINS
    bin1 = (bin0 + 1) % NBINS
    w1 = bin_f - np.floor(bin_f)
    w0 = 1.0 - w1

    # Reshape into (8, 16, 8, 16) -> (8, 8, 256)
    n_cells_y = WIN_SIZE[1] // CELL_PIXELS
    n_cells_x = WIN_SIZE[0] // CELL_PIXELS
    b0_c = bin0.reshape(n_cells_y, CELL_PIXELS, n_cells_x, CELL_PIXELS).transpose(0, 2, 1, 3).reshape(n_cells_y, n_cells_x, -1)
    b1_c = bin1.reshape(n_cells_y, CELL_PIXELS, n_cells_x, CELL_PIXELS).transpose(0, 2, 1, 3).reshape(n_cells_y, n_cells_x, -1)
    m0_c = (mag * w0).reshape(n_cells_y, CELL_PIXELS, n_cells_x, CELL_PIXELS).transpose(0, 2, 1, 3).reshape(n_cells_y, n_cells_x, -1)
    m1_c = (mag * w1).reshape(n_cells_y, CELL_PIXELS, n_cells_x, CELL_PIXELS).transpose(0, 2, 1, 3).reshape(n_cells_y, n_cells_x, -1)

    cell_hist = np.zeros((n_cells_y, n_cells_x, NBINS), dtype=np.float32)
    for b in range(NBINS):
        cell_hist[:, :, b] = (m0_c * (b0_c == b)).sum(axis=2) + (m1_c * (b1_c == b)).sum(axis=2)

    # 2x2 overlapping blocks (7x7 blocks x 36 dims = 1,764) with L2-Hys normalization
    blocks = []
    eps = 1e-5
    for y in range(n_cells_y - BLOCK_CELLS + 1):
        for x in range(n_cells_x - BLOCK_CELLS + 1):
            blk = cell_hist[y : y + BLOCK_CELLS, x : x + BLOCK_CELLS, :].reshape(-1)
            norm = np.sqrt(np.dot(blk, blk) + eps * eps)
            blk = np.minimum(blk / norm, 0.2)
            norm2 = np.sqrt(np.dot(blk, blk) + eps * eps)
            blocks.append(blk / norm2)
    return np.concatenate(blocks, axis=0)


def _extract_hog_one(path_str: str) -> np.ndarray:
    img = cv2.imread(path_str, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path_str}")
    resized = cv2.resize(img, WIN_SIZE, interpolation=cv2.INTER_AREA)
    return compute_hog_dalal_triggs(resized)


def extract_hog_batch(paths: List[str], workers: int) -> np.ndarray:
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        feats = list(ex.map(_extract_hog_one, paths, chunksize=256))
    arr = np.vstack(feats)
    print(f"  Extracted HOG {arr.shape} in {time.time() - t0:.1f}s")
    return arr


def plot_hog_svm_summary(
    val_non512_metrics: dict,
    test_metrics: dict,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    out_path: Path,
) -> None:
    """Plot 300 dpi normalized confusion matrix (test) + OvR ROC and PR curves."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300)

    # 1. Normalized confusion matrix (Test)
    ax = axes[0]
    cm = np.array(test_metrics["confusion_matrix"], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(len(CLASS_ORDER)):
        for j in range(len(CLASS_ORDER)):
            val_pct = 100.0 * cm_norm[i, j]
            cnt = int(cm[i, j])
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{val_pct:.1f}%\n({cnt})", ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(CLASS_ORDER)))
    ax.set_yticks(range(len(CLASS_ORDER)))
    ax.set_xticklabels(CLASS_ORDER, fontsize=9)
    ax.set_yticklabels(CLASS_ORDER, fontsize=9)
    ax.set_xlabel("Tahmin Edilen Sınıf", fontsize=9.5)
    ax.set_ylabel("Gerçek Sınıf", fontsize=9.5)
    ax.set_title(f"Normalize Hata Matrisi (Test, n={len(y_test)})\nMacro-F1 = {test_metrics['macro_f1']:.4f}", fontsize=10, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 2. OvR ROC curves (Test)
    y_bin = label_binarize(y_test, classes=list(range(len(CLASS_ORDER))))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    linestyles = ["-", "--", "-.", ":"]
    ax_roc = axes[1]
    for i, (cls, col, ls) in enumerate(zip(CLASS_ORDER, colors, linestyles)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], test_scores[:, i])
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, color=col, linestyle=ls, linewidth=1.8, label=f"{cls} (AUC={roc_auc:.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6)
    ax_roc.set_xlabel("Yanlış Pozitif Oranı (FPR)")
    ax_roc.set_ylabel("Doğru Pozitif Oranı (TPR)")
    ax_roc.set_title(f"OvR ROC Eğrileri (Test)\nMacro AUC = {test_metrics['macro_roc_auc']:.4f}", fontsize=10, fontweight="bold")
    ax_roc.legend(loc="lower right", fontsize=8.5)
    ax_roc.grid(True, linestyle="--", alpha=0.4)

    # 3. OvR PR curves (Test)
    ax_pr = axes[2]
    for i, (cls, col, ls) in enumerate(zip(CLASS_ORDER, colors, linestyles)):
        prec, rec, _ = precision_recall_curve(y_bin[:, i], test_scores[:, i])
        ap = average_precision_score(y_bin[:, i], test_scores[:, i])
        ax_pr.plot(rec, prec, color=col, linestyle=ls, linewidth=1.8, label=f"{cls} (AP={ap:.3f})")
    ax_pr.set_xlabel("Duyarlılık (Recall)")
    ax_pr.set_ylabel("Kesinlik (Precision)")
    ax_pr.set_title(f"OvR Precision-Recall Eğrileri (Test)\nMacro PR AUC = {test_metrics['macro_pr_auc']:.4f}", fontsize=10, fontweight="bold")
    ax_pr.legend(loc="lower left", fontsize=8.5)
    ax_pr.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_total = time.time()
    workers = max(1, (os.cpu_count() or 4) - 2)
    out_metrics_dir = Path("outputs/metrics")
    out_ckpt_dir = Path("outputs/checkpoints")
    out_fig_dir = Path("outputs/figures")
    out_metrics_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_fig_dir.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv("splits/train.csv", dtype={"patient_id": str})
    va_df = pd.read_csv("splits/val.csv", dtype={"patient_id": str})
    te_df = pd.read_csv("splits/test.csv", dtype={"patient_id": str})
    noise_df = pd.read_csv("outputs/audit/official_test_md5_label_conflicts.csv")
    noise_paths = set(noise_df["test_rel_path"])

    y_tr = tr_df["class"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_va = va_df["class"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    y_te = te_df["class"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    va_is_512 = ((va_df["width"] == 512) & (va_df["height"] == 512)).to_numpy()
    va_non512_mask = ~va_is_512

    print(f"[Stage 3: HOG + Linear SVM] Extracting HOG features ({WIN_SIZE}) using {workers} workers...")
    X_tr = extract_hog_batch(tr_df["path"].tolist(), workers)
    X_va = extract_hog_batch(va_df["path"].tolist(), workers)
    X_te = extract_hog_batch(te_df["path"].tolist(), workers)

    print("[Stage 3] Fitting StandardScaler strictly on train split...")
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    # Sweep class_weight (unbalanced vs balanced) and C strictly on val_non512 class-balanced Macro-F1
    # Extended lower C grid(5e-5, 1e-4, 5e-4, 2e-3, 1e-2)
    configs = [
        (cw, c_val)
        for cw in [None, "balanced"]
        for c_val in [5e-5, 1e-4, 5e-4, 2e-3, 1e-2]
    ]

    sweep_records = []
    best_score = -1.0
    best_cfg = None
    best_model = None
    best_train_sec = 0.0

    print("[Stage 3] Sweeping LinearSVC (unbalanced vs balanced, extended C grid) on val_non512 Balanced Macro-F1...", flush=True)
    import warnings
    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
    for cw, c_val in configs:
        t0 = time.time()
        clf = LinearSVC(
            C=c_val,
            class_weight=cw,
            dual=False,
            tol=1e-3,
            max_iter=2000,
            random_state=42,
        )
        clf.fit(X_tr_s, y_tr)
        fit_sec = time.time() - t0

        va_scores = clf.decision_function(X_va_s)
        va_preds = va_scores.argmax(axis=1)

        m_all = compute_classification_metrics(y_va, va_preds, softmax_np(va_scores))
        m_non512 = compute_classification_metrics(
            y_va[va_non512_mask], va_preds[va_non512_mask], softmax_np(va_scores[va_non512_mask])
        )
        m_512 = compute_classification_metrics(y_va[va_is_512], va_preds[va_is_512])

        rec = {
            "class_weight": "none" if cw is None else cw,
            "C": c_val,
            "fit_sec": round(fit_sec, 2),
            "val_all_macro_f1": m_all["macro_f1"],
            "val_all_bal_acc": m_all["balanced_accuracy"],
            "val_all_dme_f1": m_all["per_class"]["DME"]["f1"],
            "val_non512_bal_macro_f1": m_non512["balanced_macro_f1"],
            "val_non512_macro_f1": m_non512["macro_f1"],
            "val_non512_bal_acc": m_non512["balanced_accuracy"],
            "val_non512_dme_f1": m_non512["per_class"]["DME"]["f1"],
            "val_512_macro_f1": m_512["macro_f1"],
        }
        sweep_records.append(rec)
        print(
            f"  cw={rec['class_weight']:8s} C={c_val:<7g} ({fit_sec:4.1f}s) | "
            f"val_non512 BalMacroF1={rec['val_non512_bal_macro_f1']:.4f} BalAcc={rec['val_non512_bal_acc']:.4f} "
            f"(rawF1={rec['val_non512_macro_f1']:.4f}) | val_all F1={rec['val_all_macro_f1']:.4f}",
            flush=True,
        )

        if rec["val_non512_bal_macro_f1"] > best_score:
            best_score = rec["val_non512_bal_macro_f1"]
            best_cfg = rec
            best_model = clf
            best_train_sec = fit_sec

    assert best_model is not None and best_cfg is not None
    print(f"\n[Stage 3] Selected best HOG+SVM strictly by val_non512 Balanced Macro-F1: cw={best_cfg['class_weight']}, C={best_cfg['C']} -> {best_score:.4f} (BalAcc={best_cfg['val_non512_bal_acc']:.4f})", flush=True)

    # Recompute detailed validation metrics & bootstrap 95% CI for best model
    va_scores_best = best_model.decision_function(X_va_s)
    va_preds_best = va_scores_best.argmax(axis=1)
    va_probs_best = softmax_np(va_scores_best)
    val_all_full = compute_classification_metrics(y_va, va_preds_best, va_probs_best)
    val_non512_full = compute_classification_metrics(
        y_va[va_non512_mask], va_preds_best[va_non512_mask], va_probs_best[va_non512_mask]
    )
    val_512_full = compute_classification_metrics(y_va[va_is_512], va_preds_best[va_is_512])
    val_non512_ci = bootstrap_macro_f1_ci(y_va[va_non512_mask], va_preds_best[va_non512_mask], n_bootstrap=1000, seed=42)

    # Single final evaluation on official test set (n=1000) + sensitivity (n=994)
    te_scores = best_model.decision_function(X_te_s)
    te_preds = te_scores.argmax(axis=1)
    te_probs = softmax_np(te_scores)
    test_full = compute_classification_metrics(y_te, te_preds, te_probs)
    test_ci = bootstrap_macro_f1_ci(y_te, te_preds, n_bootstrap=1000, seed=42)

    clean994_mask = (~te_df["rel_path"].isin(noise_paths)).to_numpy()
    test_clean994 = compute_classification_metrics(
        y_te[clean994_mask], te_preds[clean994_mask], te_probs[clean994_mask]
    )

    # Save classical model artifact
    ckpt_path = out_ckpt_dir / "baseline_hog_svm.joblib"
    joblib.dump({"scaler": scaler, "model": best_model, "class_order": CLASS_ORDER, "win_size": WIN_SIZE}, ckpt_path)
    model_size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 4)
    n_params = int(best_model.coef_.size + best_model.intercept_.size)

    # Latency measurement: batch_size=1, 110 images (skip first 10 warmups -> 100 timed) on CPU
    sample_paths = te_df["path"].iloc[:110].tolist()
    times_ms = []
    for idx, p in enumerate(sample_paths):
        t_start = time.perf_counter()
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        im_r = cv2.resize(im, WIN_SIZE, interpolation=cv2.INTER_AREA)
        f = compute_hog_dalal_triggs(im_r).reshape(1, -1)
        f_s = scaler.transform(f)
        _ = best_model.decision_function(f_s)
        dt_ms = (time.perf_counter() - t_start) * 1000.0
        if idx >= 10:
            times_ms.append(dt_ms)
    lat_med = round(float(np.median(times_ms)), 3)
    lat_p95 = round(float(np.percentile(times_ms, 95)), 3)

    # Plot publication-ready figure
    plot_hog_svm_summary(
        val_non512_full, test_full, y_te, te_probs, out_fig_dir / "fig07_hog_svm_baseline.png"
    )

    summary = {
        "model_name": "HOG_LinearSVM",
        "model_family": "Classical",
        "hog_config": {
            "implementation": "Dalal-Triggs (2005) L2-Hys",
            "win_size": list(WIN_SIZE),
            "cell_pixels": CELL_PIXELS,
            "block_cells": BLOCK_CELLS,
            "nbins": NBINS,
            "feature_dim": int(X_tr.shape[1]),
        },
        "sweep_results": sweep_records,
        "selected_config": best_cfg,
        "params_total": n_params,
        "model_size_mb": model_size_mb,
        "latency_cpu_ms": {"median": lat_med, "p95": lat_p95, "n_samples": 100, "warmup": 10, "cpu": platform.processor()},
        "val_all": val_all_full,
        "val_non512": val_non512_full,
        "val_non512_bootstrap_95ci": val_non512_ci,
        "val_512": val_512_full,
        "test_all_1000": test_full,
        "test_all_1000_bootstrap_95ci": test_ci,
        "test_clean_994": test_clean994,
        "total_elapsed_sec": round(time.time() - t_total, 2),
    }

    with open(out_metrics_dir / "hog_svm_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Log standardized row to project-wide results.csv
    append_result_row(
        {
            "run_id": "classical_hog_svm_seed42",
            "model_name": "HOG + LinearSVM",
            "model_family": "Classical",
            "protocol": "clean_option_A",
            "seed": 42,
            "input_size": "128x128",
            "params_total": n_params,
            "params_trainable": n_params,
            "epochs_trained": 1,
            "best_epoch": 1,
            "batch_size": "full",
            "optimizer": "LIBLINEAR (L2)",
            "lr": f"C={best_cfg['C']}",
            "loss_fn": f"squared_hinge (cw={best_cfg['class_weight']})",
            "train_time_sec": round(best_train_sec, 2),
            "model_size_mb": model_size_mb,
            "val_all_macro_f1": val_all_full["macro_f1"],
            "val_all_bal_acc": val_all_full["balanced_accuracy"],
            "val_non512_bal_macro_f1": val_non512_full["balanced_macro_f1"],
            "val_non512_macro_f1": val_non512_full["macro_f1"],
            "val_non512_bal_acc": val_non512_full["balanced_accuracy"],
            "val_non512_dme_f1": val_non512_full["per_class"]["DME"]["f1"],
            "val_512_macro_f1": val_512_full["macro_f1"],
            "test_acc": test_full["accuracy"],
            "test_bal_acc": test_full["balanced_accuracy"],
            "test_macro_prec": test_full["macro_precision"],
            "test_macro_rec": test_full["macro_recall"],
            "test_macro_f1": test_full["macro_f1"],
            "test_weighted_f1": test_full["weighted_f1"],
            "test_kappa": test_full["kappa"],
            "test_mcc": test_full["mcc"],
            "test_macro_roc_auc": test_full["macro_roc_auc"],
            "test_micro_roc_auc": test_full["micro_roc_auc"],
            "test_macro_pr_auc": test_full["macro_pr_auc"],
            "test_clean994_macro_f1": test_clean994["macro_f1"],
            "latency_median_ms": lat_med,
            "latency_p95_ms": lat_p95,
            "latency_device": "CPU",
            "notes": f"Selected by val_non512 Balanced Macro-F1; val_non512 BalMacroF1 95% CI [{val_non512_ci['bal_macro_f1_ci_low']}, {val_non512_ci['bal_macro_f1_ci_high']}]",
        }
    )

    print("\n=== FINAL HOG + LINEAR SVM RESULTS ===")
    print(f"  val_all     Macro-F1 = {val_all_full['macro_f1']:.4f} | BalAcc = {val_all_full['balanced_accuracy']:.4f} | DME F1 = {val_all_full['per_class']['DME']['f1']:.4f}")
    print(f"  val_non512  Macro-F1 = {val_non512_full['macro_f1']:.4f} (95% CI [{val_non512_ci['macro_f1_ci_low']:.4f}, {val_non512_ci['macro_f1_ci_high']:.4f}]) | BalAcc = {val_non512_full['balanced_accuracy']:.4f} | DME F1 = {val_non512_full['per_class']['DME']['f1']:.4f}")
    print(f"  val_512     Macro-F1 = {val_512_full['macro_f1']:.4f}")
    print(f"  test (1000) Macro-F1 = {test_full['macro_f1']:.4f} (95% CI [{test_ci['macro_f1_ci_low']:.4f}, {test_ci['macro_f1_ci_high']:.4f}]) | Acc = {test_full['accuracy']:.4f} | BalAcc = {test_full['balanced_accuracy']:.4f} | ROC AUC = {test_full['macro_roc_auc']:.4f} | PR AUC = {test_full['macro_pr_auc']:.4f}")
    print(f"  test (994)  Macro-F1 = {test_clean994['macro_f1']:.4f}")
    print(f"  Per-class test F1: { {c: test_full['per_class'][c]['f1'] for c in CLASS_ORDER} }")
    print(f"  CPU Latency (batch=1): median={lat_med:.2f} ms, p95={lat_p95:.2f} ms")


if __name__ == "__main__":
    main()
