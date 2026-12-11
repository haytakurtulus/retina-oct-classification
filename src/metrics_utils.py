"""
Shared Evaluation Metrics, Bootstrap CI, Calibration & Standardized results.csv Logger
Project: Kermany Retina OCT Classification

All models (classical baseline + 12+ neural networks + ablations + multi-seed runs)
use this module to guarantee identical, leak-free metric computation.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

CLASS_ORDER = ["CNV", "DME", "DRUSEN", "NORMAL"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASS_ORDER)}

RESULTS_CSV_COLUMNS = [
    "run_id",
    "model_name",
    "model_family",
    "protocol",
    "tuned",
    "seed",
    "input_size",
    "params_total",
    "params_trainable",
    "epochs_budget",
    "epochs_trained",
    "best_epoch",
    "batch_size",
    "optimizer",
    "lr",
    "loss_fn",
    "train_time_sec",
    "model_size_mb",
    "val_all_macro_f1",
    "val_all_bal_acc",
    "val_non512_bal_macro_f1",
    "val_non512_macro_f1",
    "val_non512_bal_acc",
    "val_non512_dme_f1",
    "val_512_macro_f1",
    "delta_dme_recall_512_vs_non512",
    "delta_normal_recall_512_vs_non512",
    "val_non512_dme_normal_2cls_f1",
    "test_acc",
    "test_bal_acc",
    "test_macro_prec",
    "test_macro_rec",
    "test_macro_f1",
    "test_weighted_f1",
    "test_kappa",
    "test_mcc",
    "test_macro_roc_auc",
    "test_micro_roc_auc",
    "test_macro_pr_auc",
    "test_clean994_macro_f1",
    "latency_median_ms",
    "latency_p95_ms",
    "latency_device",
    "notes",
]


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def compute_ece_and_brier(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15
) -> Tuple[float, float, List[Dict[str, float]]]:
    """Compute 15-bin Expected Calibration Error (ECE) and multiclass Brier score."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: List[Dict[str, float]] = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc_bin = float(accuracies[mask].mean())
            conf_bin = float(confidences[mask].mean())
            ece += (cnt / n) * abs(acc_bin - conf_bin)
            bins_info.append({"lo": float(lo), "hi": float(hi), "count": cnt, "acc": acc_bin, "conf": conf_bin})
        else:
            bins_info.append({"lo": float(lo), "hi": float(hi), "count": 0, "acc": 0.0, "conf": 0.0})

    y_onehot = np.eye(probs.shape[1], dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))
    return float(ece), brier, bins_info


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: Optional[np.ndarray] = None,
    class_names: Sequence[str] = CLASS_ORDER,
) -> Dict[str, Any]:
    """Compute full suite of mandatory classification metrics for multi-class OCT."""
    n_classes = len(class_names)
    labels = list(range(n_classes))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = int(cm.sum())

    per_class: Dict[str, Dict[str, float]] = {}
    prec_arr = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    rec_arr = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1_arr = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    for idx, cname in enumerate(class_names):
        tp = int(cm[idx, idx])
        fn = int(cm[idx, :].sum() - tp)
        fp = int(cm[:, idx].sum() - tp)
        tn = int(total - tp - fn - fp)
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        per_class[cname] = {
            "support": int(tp + fn),
            "precision": round(float(prec_arr[idx]), 4),
            "recall": round(float(rec_arr[idx]), 4),
            "sensitivity": round(float(sens), 4),
            "specificity": round(float(spec), 4),
            "f1": round(float(f1_arr[idx]), 4),
        }

    # Handle subsets where not all classes are present (e.g., val_512 has only DME & NORMAL)
    present_labels = sorted(set(y_true.tolist()))
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    # Inverse-prevalence (class-balanced) sample-weighted Macro-F1: matches balanced test prior
    counts_present = {lbl: int((y_true == lbl).sum()) for lbl in present_labels}
    sample_weights = np.array([1.0 / counts_present[int(y)] for y in y_true], dtype=np.float64)
    bal_macro_f1 = float(
        f1_score(y_true, y_pred, labels=present_labels, average="macro", sample_weight=sample_weights, zero_division=0)
    )
    macro_prec = float(precision_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="weighted", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    mcc = float(matthews_corrcoef(y_true, y_pred))

    out: Dict[str, Any] = {
        "n": int(len(y_true)),
        "present_classes": [class_names[i] for i in present_labels],
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "balanced_macro_f1": round(bal_macro_f1, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "kappa": round(kappa, 4),
        "mcc": round(mcc, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }

    if y_scores is not None and len(present_labels) == n_classes:
        y_bin = label_binarize(y_true, classes=labels)
        roc_per_cls = {}
        pr_per_cls = {}
        for idx, cname in enumerate(class_names):
            roc_per_cls[cname] = round(float(roc_auc_score(y_bin[:, idx], y_scores[:, idx])), 4)
            pr_per_cls[cname] = round(float(average_precision_score(y_bin[:, idx], y_scores[:, idx])), 4)
        out["macro_roc_auc"] = round(float(roc_auc_score(y_bin, y_scores, average="macro", multi_class="ovr")), 4)
        out["micro_roc_auc"] = round(float(roc_auc_score(y_bin, y_scores, average="micro", multi_class="ovr")), 4)
        out["macro_pr_auc"] = round(float(np.mean(list(pr_per_cls.values()))), 4)
        out["per_class_roc_auc"] = roc_per_cls
        out["per_class_pr_auc"] = pr_per_cls
    else:
        out["macro_roc_auc"] = None
        out["micro_roc_auc"] = None
        out["macro_pr_auc"] = None

    return out


def bootstrap_macro_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Percentile bootstrap 95% CI for Macro-F1 (and Balanced Accuracy)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    present_labels = sorted(set(y_true.tolist()))
    f1s = np.empty(n_bootstrap, dtype=np.float64)
    bf1s = np.empty(n_bootstrap, dtype=np.float64)
    bals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        f1s[b] = f1_score(yt, yp, labels=present_labels, average="macro", zero_division=0)
        cnts = {lbl: max(1, int((yt == lbl).sum())) for lbl in present_labels}
        sw = np.array([1.0 / cnts[int(y)] for y in yt], dtype=np.float64)
        bf1s[b] = f1_score(yt, yp, labels=present_labels, average="macro", sample_weight=sw, zero_division=0)
        bals[b] = balanced_accuracy_score(yt, yp)
    lo_q, hi_q = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)
    return {
        "n_bootstrap": int(n_bootstrap),
        "macro_f1_mean": round(float(f1s.mean()), 4),
        "macro_f1_ci_low": round(float(np.percentile(f1s, lo_q)), 4),
        "macro_f1_ci_high": round(float(np.percentile(f1s, hi_q)), 4),
        "bal_macro_f1_mean": round(float(bf1s.mean()), 4),
        "bal_macro_f1_ci_low": round(float(np.percentile(bf1s, lo_q)), 4),
        "bal_macro_f1_ci_high": round(float(np.percentile(bf1s, hi_q)), 4),
        "bal_acc_mean": round(float(bals.mean()), 4),
        "bal_acc_ci_low": round(float(np.percentile(bals, lo_q)), 4),
        "bal_acc_ci_high": round(float(np.percentile(bals, hi_q)), 4),
    }


def compute_shortcut_gap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    is_512x512: np.ndarray,
) -> Dict[str, float]:
    """Apples-to-apples format shortcut metrics.

    Compares DME & NORMAL recall on 512x512 vs non-512x512, AND compares 2-class
    (DME vs NORMAL only) Macro-F1 on val_512 vs val_non512_dme_normal.
    """
    dme_idx = CLASS_TO_IDX["DME"]
    norm_idx = CLASS_TO_IDX["NORMAL"]

    def _recall(mask: np.ndarray, cls_idx: int) -> float:
        sub = mask & (y_true == cls_idx)
        if not np.any(sub):
            return 0.0
        return float((y_pred[sub] == cls_idx).mean())

    m512 = is_512x512.astype(bool)
    mnon = ~m512
    rec_dme_512 = _recall(m512, dme_idx)
    rec_dme_non = _recall(mnon, dme_idx)
    rec_norm_512 = _recall(m512, norm_idx)
    rec_norm_non = _recall(mnon, norm_idx)

    # Same-task 2-class (DME & NORMAL) F1 on non-512 vs 512
    dn_non_mask = mnon & ((y_true == dme_idx) | (y_true == norm_idx))
    dn_512_mask = m512 & ((y_true == dme_idx) | (y_true == norm_idx))
    f1_dn_non = (
        float(f1_score(y_true[dn_non_mask], y_pred[dn_non_mask], labels=[dme_idx, norm_idx], average="macro", zero_division=0))
        if np.any(dn_non_mask)
        else 0.0
    )
    f1_dn_512 = (
        float(f1_score(y_true[dn_512_mask], y_pred[dn_512_mask], labels=[dme_idx, norm_idx], average="macro", zero_division=0))
        if np.any(dn_512_mask)
        else 0.0
    )

    return {
        "recall_dme_512": round(rec_dme_512, 4),
        "recall_dme_non512": round(rec_dme_non, 4),
        "delta_dme_recall": round(rec_dme_512 - rec_dme_non, 4),
        "recall_normal_512": round(rec_norm_512, 4),
        "recall_normal_non512": round(rec_norm_non, 4),
        "delta_normal_recall": round(rec_norm_512 - rec_norm_non, 4),
        "val_512_2cls_f1": round(f1_dn_512, 4),
        "val_non512_dme_normal_2cls_f1": round(f1_dn_non, 4),
        "delta_2cls_f1": round(f1_dn_512 - f1_dn_non, 4),
    }


def append_result_row(row: Dict[str, Any], csv_path: str | Path = "results.csv") -> None:
    """Append or update a single experiment row by run_id in project-wide results.csv."""
    path = Path(csv_path)
    clean_row = {col: row.get(col, "") for col in RESULTS_CSV_COLUMNS}

    if path.exists():
        df = pd.read_csv(path, dtype=str)
        # Ensure all columns exist
        for col in RESULTS_CSV_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        df = df[RESULTS_CSV_COLUMNS]
        # Replace existing row with same run_id if re-run
        if str(clean_row["run_id"]) in set(df["run_id"].astype(str)):
            df = df[df["run_id"].astype(str) != str(clean_row["run_id"])]
        df = pd.concat([df, pd.DataFrame([clean_row])], ignore_index=True)
    else:
        df = pd.DataFrame([clean_row], columns=RESULTS_CSV_COLUMNS)

    df.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
