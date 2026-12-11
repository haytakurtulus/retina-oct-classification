"""
Stage 7: Single-Shot Final Test Evaluation, Statistical Comparisons, Calibration,
CDANN Frozen-Embedding Format Probe, and Unified-Hardware Latency Benchmark.

STRICT SCIENTIFIC DISCIPLINE:
- Run ONLY ONCE after ALL model, epoch, hyperparameter, ablation, and ensemble
  selections are 100% finalized on validation (`val_non512_bal_macro_f1`).
- Evaluates every finalized checkpoint on official `test.csv` (n=1,000) + sensitivity
  subset excluding the 6 MD5-conflicting official test images (n=994).
- Benchmarks batch_size=1 latency on the EXACT SAME local hardware (110 test images,
  dropping first 10 warmups -> median & p95 ms on 100 timed samples) for every model.
- Computes:
  1. 1,000-bootstrap 95% CIs on top models.
  2. 15-bin Reliability Diagram + ECE + Brier BEFORE & AFTER val-learned Temperature Scaling.
  3. Exact McNemar's test (best 2 overall models; AND Full Original v3 vs val-selected
     most impactful ablation per matched seed pair 42/123/2026 + 3-seed avg).
  4. CDANN Frozen-Embedding Linear Format Probe (512x512 vs non-512x512 within DME & NORMAL)
     comparing v2 (-CDANN) vs v3 (+CDANN).
  5. 300 dpi publication figures: normalized confusion matrices, OvR ROC & PR curves,
     15-bin calibration diagrams, and 3-seed ablation performance-efficiency plot.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, average_precision_score, balanced_accuracy_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from challenging_tasks import fit_temperature, load_checkpoint_model, predict_logits
from dataset import OCTDataset, build_transforms
from metrics_utils import (
    CLASS_ORDER,
    CLASS_TO_IDX,
    RESULTS_CSV_COLUMNS,
    append_result_row,
    bootstrap_macro_f1_ci,
    compute_classification_metrics,
    compute_ece_and_brier,
    softmax_np,
)


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    """Exact binomial + continuity-corrected chi2 McNemar's test on paired predictions."""
    cor_a = pred_a == y_true
    cor_b = pred_b == y_true
    b = int(np.sum(cor_a & (~cor_b)))  # A right, B wrong
    c = int(np.sum((~cor_a) & cor_b))  # A wrong, B right
    n_disc = b + c
    p_exact = float(binomtest(min(b, c), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0
    stat_cc = ((abs(b - c) - 1.0) ** 2 / n_disc) if n_disc > 0 else 0.0
    p_cc = float(chi2.sf(stat_cc, df=1)) if n_disc > 0 else 1.0
    return {
        "a_right_b_wrong": b,
        "a_wrong_b_right": c,
        "discordant_pairs": n_disc,
        "p_value_exact": round(p_exact, 6),
        "chi2_cc": round(stat_cc, 4),
        "p_value_cc": round(p_cc, 6),
    }


@torch.no_grad()
def benchmark_latency_bs1(
    model: torch.nn.Module,
    test_df: pd.DataFrame,
    transform,
    device: torch.device,
    n_warmup: int = 10,
    n_timed: int = 100,
) -> Tuple[float, float]:
    """Measure batch_size=1 inference latency (ms) on 100 images after 10 warmups."""
    model.eval()
    paths = test_df["path"].iloc[: n_warmup + n_timed].tolist()
    # Preload tensors so latency measures pure model forward pass (fair across models)
    tensors = []
    for p in paths:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
        t = transform(image=rgb)["image"].unsqueeze(0)
        tensors.append(t)

    use_amp = device.type == "cuda"
    times_ms: List[float] = []
    for idx, t in enumerate(tensors):
        x = t.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if idx >= n_warmup:
            times_ms.append(dt_ms)

    return round(float(np.median(times_ms)), 3), round(float(np.percentile(times_ms, 95)), 3)


@torch.no_grad()
def run_cdann_format_probe(
    ckpt_path: Path,
    train_csv: str,
    val_csv: str,
    cache_dir: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Frozen-embedding linear format probe (512x512 vs non-512x512 within DME & NORMAL).

    Mechanistic metric pre-registered:
    Tests whether CDANN reduces recoverable format information inside frozen 256-dim embeddings.
    """
    model, mean, std, input_size, label = load_checkpoint_model(ckpt_path, device)
    assert hasattr(model, "extract_embedding"), f"{label} does not expose extract_embedding()"
    tf = build_transforms(input_size, mean, std, is_train=False)

    def _extract(csv_p: str, cache_name: str):
        c_p = Path(cache_dir) / cache_name if cache_dir else None
        ds = OCTDataset(csv_p, transform=tf, cache_npy_path=c_p if (c_p and c_p.exists()) else None, return_domain=True)
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0)
        embs, ys, doms = [], [], []
        use_amp = device.type == "cuda"
        for imgs, y, d in loader:
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                e = model.extract_embedding(imgs)
            embs.append(e.float().cpu().numpy())
            ys.append(y.numpy())
            doms.append(d.numpy())
        return np.concatenate(embs, 0), np.concatenate(ys, 0), np.concatenate(doms, 0)

    X_tr, y_tr, d_tr = _extract(train_csv, "train_256.npy")
    X_va, y_va, d_va = _extract(val_csv, "val_224.npy")

    probe_out: Dict[str, Any] = {"model": label}
    for cls_name in ["DME", "NORMAL"]:
        cid = CLASS_TO_IDX[cls_name]
        mtr = y_tr == cid
        mva = y_va == cid
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=42)),
            ]
        )
        clf.fit(X_tr[mtr], d_tr[mtr])
        p_va = clf.predict_proba(X_va[mva])[:, 1]
        pred_va = (p_va >= 0.5).astype(int)
        probe_out[cls_name] = {
            "val_probe_bal_acc": round(float(balanced_accuracy_score(d_va[mva], pred_va)), 4),
            "val_probe_roc_auc": round(float(roc_auc_score(d_va[mva], p_va)), 4),
        }
    return probe_out


def plot_confusion_matrices(
    m_transfer: Dict[str, Any],
    name_transfer: str,
    m_orig: Dict[str, Any],
    name_orig: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    for ax, m, title in [(axes[0], m_transfer, name_transfer), (axes[1], m_orig, name_orig)]:
        cm = np.array(m["confusion_matrix"], dtype=np.float64)
        cm_n = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        im = ax.imshow(cm_n, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(4):
            for j in range(4):
                col = "white" if cm_n[i, j] > 0.5 else "black"
                ax.text(j, i, f"{cm_n[i,j]*100:.1f}%\n({int(cm[i,j])})", ha="center", va="center", color=col, fontsize=8.5, fontweight="bold")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(CLASS_ORDER)
        ax.set_yticklabels(CLASS_ORDER)
        ax.set_xlabel("Tahmin Edilen Sınıf")
        ax.set_ylabel("Gerçek Sınıf")
        ax.set_title(f"{title}\nTest (n=1.000) | Macro-F1 = {m['macro_f1']:.4f}", fontsize=10, fontweight="bold")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(
    y_test: np.ndarray,
    probs_orig: np.ndarray,
    name_orig: str,
    out_path: Path,
) -> None:
    y_bin = label_binarize(y_test, classes=[0, 1, 2, 3])
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    lstyles = ["-", "--", "-.", ":"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)

    # ROC
    aucs = []
    for i, (cls, col, ls) in enumerate(zip(CLASS_ORDER, colors, lstyles)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs_orig[:, i])
        a = auc(fpr, tpr)
        aucs.append(a)
        axes[0].plot(fpr, tpr, color=col, linestyle=ls, linewidth=2.0, label=f"{cls} (AUC={a:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.5)
    axes[0].set_title(f"{name_orig} — OvR ROC Eğrileri (Test)\nMacro AUC = {np.mean(aucs):.4f}", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Yanlış Pozitif Oranı (FPR)")
    axes[0].set_ylabel("Doğru Pozitif Oranı (TPR)")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # PR
    aps = []
    for i, (cls, col, ls) in enumerate(zip(CLASS_ORDER, colors, lstyles)):
        prec, rec, _ = precision_recall_curve(y_bin[:, i], probs_orig[:, i])
        ap = average_precision_score(y_bin[:, i], probs_orig[:, i])
        aps.append(ap)
        axes[1].plot(rec, prec, color=col, linestyle=ls, linewidth=2.0, label=f"{cls} (AP={ap:.4f})")
    axes[1].set_title(f"{name_orig} — OvR PR Eğrileri (Test)\nMacro PR AUC = {np.mean(aps):.4f}", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Duyarlılık (Recall)")
    axes[1].set_ylabel("Kesinlik (Precision)")
    axes[1].legend(loc="lower left", fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_reliability_diagram(
    bins_before: List[Dict[str, float]],
    ece_before: float,
    brier_before: float,
    bins_after: List[Dict[str, float]],
    ece_after: float,
    brier_after: float,
    temp: float,
    model_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=300, sharey=True)
    for ax, bins, ece, brier, title in [
        (axes[0], bins_before, ece_before, brier_before, f"Kalibrasyon Öncesi (T=1.00)\nECE={ece_before:.4f}, Brier={brier_before:.4f}"),
        (axes[1], bins_after, ece_after, brier_after, f"Temperature Scaling Sonrası (T={temp:.2f})\nECE={ece_after:.4f}, Brier={brier_after:.4f}"),
    ]:
        centers = [0.5 * (b["lo"] + b["hi"]) for b in bins]
        accs = [b["acc"] for b in bins]
        width = 1.0 / len(bins)
        ax.bar(centers, accs, width=width * 0.9, color="#2b5c8f", edgecolor="black", alpha=0.85, label="Gerçekleşen Doğruluk")
        ax.plot([0, 1], [0, 1], "r--", linewidth=1.6, label="Mükemmel Kalibrasyon")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Tahmin Güven Skoru (15 Eşit Bölme)")
        ax.set_title(f"{model_name}\n{title}", fontsize=9.8, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Doğruluk (Accuracy)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 7: Single-Shot Final Test Evaluation across all finalized checkpoints.")
    parser.add_argument("--test-csv", type=str, default="splits/test.csv")
    parser.add_argument("--train-csv", type=str, default="splits/train.csv")
    parser.add_argument("--val-csv", type=str, default="splits/val.csv")
    parser.add_argument("--cache-dir", type=str, default="Dataset/cache")
    parser.add_argument("--results-csv", type=str, default="results.csv")
    parser.add_argument("--hybrid-meta", type=str, default="outputs/checkpoints/hybrid_ensemble_meta.joblib")
    parser.add_argument("--best-transfer-run", type=str, default="tuned_convnext_tiny_seed42")
    parser.add_argument("--best-original-run", type=str, default="orig_convnext_tiny_v2_msfpf_rlsa_seed42")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_label = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== [Stage 7 Single-Shot Test Evaluation] Hardware={dev_label} ===", flush=True)

    test_df = pd.read_csv(args.test_csv, dtype={"patient_id": str})
    noise_df = pd.read_csv("outputs/audit/official_test_md5_label_conflicts.csv")
    clean994_mask = (~test_df["rel_path"].isin(set(noise_df["test_rel_path"]))).to_numpy()

    ckpt_root = Path("outputs/checkpoints")
    metrics_root = Path("outputs/metrics")
    fig_root = Path("outputs/figures")
    fig_root.mkdir(parents=True, exist_ok=True)

    res_df = pd.read_csv(args.results_csv, dtype=str).fillna("")
    for col in RESULTS_CSV_COLUMNS:
        if col not in res_df.columns:
            res_df[col] = ""

    test_outputs_cache: Dict[str, Dict[str, Any]] = {}

    # 1. Evaluate every finalized checkpoint ONCE on test + measure same-hardware latency
    for ckpt_file in sorted(ckpt_root.glob("*/best_model.pt")):
        run_id = ckpt_file.parent.name
        if run_id.startswith("smoke_"):
            continue
        print(f"  Evaluating {run_id}...", flush=True)
        model, mean, std, input_size, label = load_checkpoint_model(ckpt_file, device)
        tf = build_transforms(input_size, mean, std, is_train=False)
        test_ds = OCTDataset(args.test_csv, transform=tf)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

        logits, y_test = predict_logits(model, test_loader, device)
        probs = softmax_np(logits)
        preds = probs.argmax(axis=1)

        m_full = compute_classification_metrics(y_test, preds, probs)
        m_994 = compute_classification_metrics(y_test[clean994_mask], preds[clean994_mask], probs[clean994_mask])
        lat_med, lat_p95 = benchmark_latency_bs1(model, test_df, tf, device)

        # Save per-run test outputs
        run_m_dir = metrics_root / run_id
        run_m_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(run_m_dir / "test_outputs.npz", y_true=y_test, logits=logits, probs=probs)
        with open(run_m_dir / "test_summary.json", "w", encoding="utf-8") as f:
            json.dump({"run_id": run_id, "test_1000": m_full, "test_994": m_994, "latency_ms": {"median": lat_med, "p95": lat_p95, "device": dev_label}}, f, indent=2)

        test_outputs_cache[run_id] = {
            "y_true": y_test,
            "logits": logits,
            "probs": probs,
            "preds": preds,
            "m_full": m_full,
            "m_994": m_994,
            "lat_med": lat_med,
            "lat_p95": lat_p95,
        }

        # Update matching row in results.csv
        mask_row = res_df["run_id"] == run_id
        if mask_row.any():
            idx = res_df.index[mask_row][0]
            res_df.at[idx, "test_acc"] = str(m_full["accuracy"])
            res_df.at[idx, "test_bal_acc"] = str(m_full["balanced_accuracy"])
            res_df.at[idx, "test_macro_prec"] = str(m_full["macro_precision"])
            res_df.at[idx, "test_macro_rec"] = str(m_full["macro_recall"])
            res_df.at[idx, "test_macro_f1"] = str(m_full["macro_f1"])
            res_df.at[idx, "test_weighted_f1"] = str(m_full["weighted_f1"])
            res_df.at[idx, "test_kappa"] = str(m_full["kappa"])
            res_df.at[idx, "test_mcc"] = str(m_full["mcc"])
            res_df.at[idx, "test_macro_roc_auc"] = str(m_full["macro_roc_auc"])
            res_df.at[idx, "test_micro_roc_auc"] = str(m_full["micro_roc_auc"])
            res_df.at[idx, "test_macro_pr_auc"] = str(m_full["macro_pr_auc"])
            res_df.at[idx, "test_clean994_macro_f1"] = str(m_994["macro_f1"])
            res_df.at[idx, "latency_median_ms"] = str(lat_med)
            res_df.at[idx, "latency_p95_ms"] = str(lat_p95)
            res_df.at[idx, "latency_device"] = dev_label

        print(
            f"    test Macro-F1={m_full['macro_f1']:.4f} (n994={m_994['macro_f1']:.4f}) | "
            f"Acc={m_full['accuracy']:.4f} | DRUSEN={m_full['per_class']['DRUSEN']['f1']:.4f} | "
            f"Lat={lat_med:.2f}/{lat_p95:.2f} ms",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2. Evaluate Hybrid Ensemble ONCE on test
    hybrid_summary = None
    hybrid_path = Path(args.hybrid_meta)
    if hybrid_path.exists():
        hmeta = joblib.load(hybrid_path)
        members = hmeta["members"]
        if all(m in test_outputs_cache for m in members):
            y_test = test_outputs_cache[members[0]]["y_true"]
            p_list = [test_outputs_cache[m]["probs"] for m in members]
            l_cat = np.concatenate([test_outputs_cache[m]["logits"] for m in members], axis=1)
            w = hmeta["weighted_avg_weights"]

            fusion_probs = {
                "fusion1_simple_avg": np.mean(p_list, axis=0),
                "fusion2_weighted_avg": w[0] * p_list[0] + w[1] * p_list[1] + w[2] * p_list[2],
                "fusion3a_stacking_logreg_5fold": hmeta["stacking_logreg"].predict_proba(l_cat),
                "fusion3b_stacking_mlp_5fold": hmeta["stacking_mlp"].predict_proba(l_cat),
            }
            sel_name = hmeta["selected_fusion"]
            sel_probs = fusion_probs[sel_name]
            sel_preds = sel_probs.argmax(axis=1)
            hm_full = compute_classification_metrics(y_test, sel_preds, sel_probs)
            hm_994 = compute_classification_metrics(y_test[clean994_mask], sel_preds[clean994_mask], sel_probs[clean994_mask])
            sum_lat_med = round(sum(test_outputs_cache[m]["lat_med"] for m in members), 3)
            sum_lat_p95 = round(sum(test_outputs_cache[m]["lat_p95"] for m in members), 3)

            hybrid_summary = {
                "members": members,
                "selected_fusion": sel_name,
                "all_fusion_test_macro_f1": {
                    k: compute_classification_metrics(y_test, v.argmax(1), v)["macro_f1"] for k, v in fusion_probs.items()
                },
                "selected_test_1000": hm_full,
                "selected_test_994": hm_994,
                "sum_latency_ms": {"median": sum_lat_med, "p95": sum_lat_p95},
            }
            test_outputs_cache["hybrid_ensemble_3family"] = {
                "y_true": y_test,
                "probs": sel_probs,
                "preds": sel_preds,
                "m_full": hm_full,
                "m_994": hm_994,
            }
            print(f"\n  [Hybrid Ensemble ({sel_name})] test Macro-F1={hm_full['macro_f1']:.4f} (n994={hm_994['macro_f1']:.4f})", flush=True)

            # Append/update hybrid row in results.csv
            hval = json.load(open("outputs/metrics/hybrid_ensemble/hybrid_val_summary.json"))
            sel_val_row = [r for r in hval["ablation_table"] if r["name"] == sel_name][0]
            h_row = {
                "run_id": "hybrid_ensemble_3family",
                "model_name": f"Hybrid 3-Family ({sel_name})",
                "model_family": "Hybrid_Ensemble",
                "protocol": "clean_option_A",
                "tuned": "yes",
                "seed": 42,
                "input_size": "224x224",
                "params_total": sum(int(float(res_df.loc[res_df["run_id"] == m, "params_total"].iloc[0])) for m in members if (res_df["run_id"] == m).any()),
                "params_trainable": 0,
                "epochs_budget": "ensemble",
                "epochs_trained": "ensemble",
                "best_epoch": "ensemble",
                "batch_size": 64,
                "optimizer": sel_name,
                "lr": str(w),
                "loss_fn": "ensemble",
                "train_time_sec": 0,
                "model_size_mb": 0,
                "val_all_macro_f1": sel_val_row["val_all_macro_f1"],
                "val_non512_bal_macro_f1": sel_val_row["val_non512_bal_macro_f1"],
                "val_non512_bal_acc": sel_val_row["val_non512_bal_acc"],
                "val_non512_dme_f1": sel_val_row["val_non512_dme_f1"],
                "test_acc": hm_full["accuracy"],
                "test_bal_acc": hm_full["balanced_accuracy"],
                "test_macro_prec": hm_full["macro_precision"],
                "test_macro_rec": hm_full["macro_recall"],
                "test_macro_f1": hm_full["macro_f1"],
                "test_weighted_f1": hm_full["weighted_f1"],
                "test_kappa": hm_full["kappa"],
                "test_mcc": hm_full["mcc"],
                "test_macro_roc_auc": hm_full["macro_roc_auc"],
                "test_micro_roc_auc": hm_full["micro_roc_auc"],
                "test_macro_pr_auc": hm_full["macro_pr_auc"],
                "test_clean994_macro_f1": hm_994["macro_f1"],
                "latency_median_ms": sum_lat_med,
                "latency_p95_ms": sum_lat_p95,
                "latency_device": dev_label,
                "notes": f"Members={members}",
            }
            res_df = res_df[RESULTS_CSV_COLUMNS]
            res_df.to_csv(args.results_csv, index=False)
            append_result_row(h_row, csv_path=args.results_csv)
            res_df = pd.read_csv(args.results_csv, dtype=str).fillna("")

    res_df = res_df[RESULTS_CSV_COLUMNS]
    res_df.to_csv(args.results_csv, index=False)

    # 3. Statistical Tests, Calibration (15-bin Reliability), CDANN Probe, and 300 dpi Figures
    analysis: Dict[str, Any] = {"hardware": dev_label, "hybrid": hybrid_summary}

    # Bootstrap 95% CIs + Calibration on best transfer & original
    for tag, rid in [("best_transfer", args.best_transfer_run), ("best_original", args.best_original_run)]:
        if rid not in test_outputs_cache:
            continue
        to = test_outputs_cache[rid]
        ci = bootstrap_macro_f1_ci(to["y_true"], to["preds"], n_bootstrap=1000, seed=42)
        val_z = np.load(metrics_root / rid / "val_outputs.npz")
        temp = fit_temperature(val_z["logits"], val_z["y_true"])
        cal_probs = softmax_np(to["logits"] / temp)
        ece_b, br_b, bins_b = compute_ece_and_brier(to["y_true"], to["probs"], n_bins=15)
        ece_a, br_a, bins_a = compute_ece_and_brier(to["y_true"], cal_probs, n_bins=15)
        analysis[tag] = {
            "run_id": rid,
            "test_1000_bootstrap_95ci": ci,
            "temperature_val": round(temp, 4),
            "ece_before": round(ece_b, 4),
            "brier_before": round(br_b, 4),
            "ece_after": round(ece_a, 4),
            "brier_after": round(br_a, 4),
        }
        if tag == "best_original":
            plot_reliability_diagram(
                bins_b, ece_b, br_b, bins_a, ece_a, br_a, temp,
                f"RetinaLayer-Net ({rid})", fig_root / "fig10_calibration_reliability.png",
            )
            plot_roc_pr_curves(to["y_true"], to["probs"], "RetinaLayer-Net (v2)", fig_root / "fig09_roc_pr_curves_final.png")

    if args.best_transfer_run in test_outputs_cache and args.best_original_run in test_outputs_cache:
        t_o = test_outputs_cache[args.best_transfer_run]
        o_o = test_outputs_cache[args.best_original_run]
        plot_confusion_matrices(
            t_o["m_full"], f"En İyi Transfer ({args.best_transfer_run})",
            o_o["m_full"], "Özgün Model (RetinaLayer-Net v2)",
            fig_root / "fig08_confusion_matrices_final.png",
        )
        analysis["mcnemar_original_vs_best_transfer_seed42"] = mcnemar_test(t_o["y_true"], o_o["preds"], t_o["preds"])

    def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
        """Holm-Bonferroni step-down adjusted p-values."""
        items = sorted(pvals.items(), key=lambda kv: kv[1])
        m = len(items)
        adj: Dict[str, float] = {}
        running_max = 0.0
        for rank, (k, p) in enumerate(items):
            val = min(1.0, (m - rank) * float(p))
            running_max = max(running_max, val)
            adj[k] = round(running_max, 6)
        return adj

    # 3-Seed Ablation Summary: Unconfounded RetinaLayer-Net (v2) + Separate CDANN Variants
    seeds = [42, 123, 2026]
    ablation_groups = {
        # Unconfounded RetinaLayer-Net (v2) ablation family (no CDANN)
        "v2_retinalayer_net": [f"orig_convnext_tiny_v2_msfpf_rlsa_seed{s}" for s in seeds],
        "v1_msfpf_no_rlsa": [f"orig_convnext_tiny_v1_msfpf_seed{s}" for s in seeds],
        "v2_rlsa_only_no_msfpf": [f"orig_convnext_tiny_v2_rlsa_only_seed{s}" for s in seeds],
        "v0_baseline": [f"orig_convnext_tiny_v0_baseline_seed{s}" for s in seeds],
        # Separate CDANN-augmented ablation variants
        "v3_full_cdann": [f"orig_convnext_tiny_v3_full_cdann_seed{s}" for s in seeds],
        "abl2_no_rlsa_with_cdann": [f"orig_convnext_tiny_abl2_no_rlsa_seed{s}" for s in seeds],
        "abl3_no_msfpf_with_cdann": [f"orig_convnext_tiny_abl3_no_msfpf_seed{s}" for s in seeds],
        # Tuned reference multi-seed baselines
        "tuned_convnext_tiny": [f"tuned_convnext_tiny_seed{s}" for s in seeds],
        "tuned_scratch_dwcnn": [f"tuned_scratch_dwcnn_seed{s}" for s in seeds],
    }
    abl_stats: Dict[str, Any] = {}
    for gname, rids in ablation_groups.items():
        if all((metrics_root / r / "val_summary.json").exists() and r in test_outputs_cache for r in rids):
            val_jsons = [json.load(open(metrics_root / r / "val_summary.json", encoding="utf-8")) for r in rids]
            val_f1s = [vj["val_non512"]["balanced_macro_f1"] for vj in val_jsons]
            val_drusen = [vj["val_non512"]["per_class"]["DRUSEN"]["f1"] for vj in val_jsons]
            val_d2c = []
            budget_hits = []
            for vj in val_jsons:
                vcm = np.array(vj["val_non512"]["confusion_matrix"])
                val_d2c.append(float(vcm[2, 0] / max(1, vcm[2, :].sum())))
                budget_hits.append(int(vj.get("best_epoch", 0)) >= int(vj.get("epochs_budget", 15)) - 1)
            te_f1s = [test_outputs_cache[r]["m_full"]["macro_f1"] for r in rids]
            te_bal = [test_outputs_cache[r]["m_full"]["balanced_accuracy"] for r in rids]
            te_drusen = [test_outputs_cache[r]["m_full"]["per_class"]["DRUSEN"]["f1"] for r in rids]
            d2c = []
            for r in rids:
                cm = np.array(test_outputs_cache[r]["m_full"]["confusion_matrix"])
                d2c.append(float(cm[2, 0] / max(1, cm[2, :].sum())))
            abl_stats[gname] = {
                "rids": rids,
                "best_epochs": [int(vj.get("best_epoch", 0)) for vj in val_jsons],
                "epoch_budget_hits": budget_hits,
                "val_non512_bal_macro_f1_mean": round(float(np.mean(val_f1s)), 4),
                "val_non512_bal_macro_f1_std": round(float(np.std(val_f1s, ddof=1)), 4),
                "val_drusen_f1_mean": round(float(np.mean(val_drusen)), 4),
                "val_drusen_to_cnv_rate_mean": round(float(np.mean(val_d2c)), 4),
                "test_macro_f1_mean": round(float(np.mean(te_f1s)), 4),
                "test_macro_f1_std": round(float(np.std(te_f1s, ddof=1)), 4),
                "test_bal_acc_mean": round(float(np.mean(te_bal)), 4),
                "test_drusen_f1_mean": round(float(np.mean(te_drusen)), 4),
                "test_drusen_to_cnv_rate_mean": round(float(np.mean(d2c)), 4),
                "latency_med_ms": test_outputs_cache[rids[0]]["lat_med"],
                "latency_p95_ms": test_outputs_cache[rids[0]]["lat_p95"],
            }
    analysis["ablation_3seed_summary"] = abl_stats

    def run_matched_mcnemar(group_a: str, group_b: str) -> Dict[str, Any]:
        per_seed = {}
        raw_p = {}
        pa_all, pb_all = [], []
        for s, ra, rb in zip(seeds, ablation_groups[group_a], ablation_groups[group_b]):
            res = mcnemar_test(
                test_outputs_cache[ra]["y_true"],
                test_outputs_cache[ra]["preds"],
                test_outputs_cache[rb]["preds"],
            )
            per_seed[f"seed_{s}"] = res
            raw_p[f"seed_{s}"] = res["p_value_exact"]
            pa_all.append(test_outputs_cache[ra]["probs"])
            pb_all.append(test_outputs_cache[rb]["probs"])
        y_ref = test_outputs_cache[ablation_groups[group_a][0]]["y_true"]
        avg_res = mcnemar_test(y_ref, np.mean(pa_all, axis=0).argmax(1), np.mean(pb_all, axis=0).argmax(1))
        return {
            "group_a": group_a,
            "group_b": group_b,
            "per_matched_seed": per_seed,
            "holm_adjusted_p_seeds": holm_bonferroni(raw_p),
            "three_seed_prob_avg": avg_res,
        }

    # Pre-registered McNemar tests with Holm correction
    mcn_suite: Dict[str, Any] = {}
    if "v2_retinalayer_net" in abl_stats and "v0_baseline" in abl_stats:
        mcn_suite["primary_v2_vs_v0_baseline"] = run_matched_mcnemar("v2_retinalayer_net", "v0_baseline")
    if "v2_retinalayer_net" in abl_stats and "tuned_convnext_tiny" in abl_stats:
        mcn_suite["secondary_v2_vs_tuned_convnext"] = run_matched_mcnemar("v2_retinalayer_net", "tuned_convnext_tiny")
    if "v2_retinalayer_net" in abl_stats and "v2_rlsa_only_no_msfpf" in abl_stats and "v1_msfpf_no_rlsa" in abl_stats:
        unconf_abls = ["v1_msfpf_no_rlsa", "v2_rlsa_only_no_msfpf", "v0_baseline"]
        worst_unconf = min(unconf_abls, key=lambda k: abl_stats[k]["val_non512_bal_macro_f1_mean"])
        mcn_suite["val_selected_most_impactful_unconfounded"] = {
            "selected_by_val_non512": worst_unconf,
            **run_matched_mcnemar("v2_retinalayer_net", worst_unconf),
        }
    # Combined Holm across the 6 primary+secondary matched seed p-values
    all_six_p = {}
    for key in ("primary_v2_vs_v0_baseline", "secondary_v2_vs_tuned_convnext"):
        if key in mcn_suite:
            for sk, sv in mcn_suite[key]["per_matched_seed"].items():
                all_six_p[f"{key}_{sk}"] = sv["p_value_exact"]
    if all_six_p:
        mcn_suite["holm_adjusted_all_6_primary_secondary"] = holm_bonferroni(all_six_p)
    analysis["mcnemar_protocol_suite"] = mcn_suite

    # Leakage Memorization Proof on Test: Exact-MD5 Duplicate vs Non-Duplicate Subsets
    if "ref_leaky_resnet50_seed42" in test_outputs_cache and "resnet50_weighted_ce_seed42" in test_outputs_cache:
        manifest_all = pd.read_csv("outputs/audit/image_manifest.csv", dtype={"patient_id": str})
        off_tr_md5 = set(manifest_all[manifest_all["split"] == "train"]["md5"].astype(str))
        is_off_dup = test_df["md5"].astype(str).isin(off_tr_md5).to_numpy()
        leaky_split_p = Path("splits/leaky_official_train.csv")
        is_ltr_dup = None
        if leaky_split_p.exists():
            ltr_md5 = set(pd.read_csv(leaky_split_p, usecols=["md5"])["md5"].astype(str))
            is_ltr_dup = test_df["md5"].astype(str).isin(ltr_md5).to_numpy()

        def _subset_scores(rid: str, mask: np.ndarray) -> Dict[str, Any]:
            to = test_outputs_cache[rid]
            m = compute_classification_metrics(to["y_true"][mask], to["preds"][mask], to["probs"][mask])
            return {"n": int(mask.sum()), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "bal_acc": m["balanced_accuracy"]}

        leak_proof: Dict[str, Any] = {}
        for tag_name, rid in [("leaky_option_B_resnet50", "ref_leaky_resnet50_seed42"), ("clean_option_A_resnet50", "resnet50_weighted_ce_seed42")]:
            entry = {
                "run_id": rid,
                "full_test_1000": _subset_scores(rid, np.ones(len(test_df), dtype=bool)),
                "official_train_md5_dup": _subset_scores(rid, is_off_dup),
                "official_train_non_dup": _subset_scores(rid, ~is_off_dup),
            }
            if is_ltr_dup is not None:
                entry["leaky_train_md5_dup"] = _subset_scores(rid, is_ltr_dup)
                entry["leaky_train_non_dup"] = _subset_scores(rid, ~is_ltr_dup)
            leak_proof[tag_name] = entry
        analysis["leakage_memorization_proof"] = leak_proof
        print("\n=== Leakage Memorization Proof (Official Test Dup vs Non-Dup) ===", flush=True)
        for k, v in leak_proof.items():
            print(f"  {k}: full={v['full_test_1000']['macro_f1']:.4f} | dup595={v['official_train_md5_dup']['macro_f1']:.4f} | nondup405={v['official_train_non_dup']['macro_f1']:.4f}", flush=True)

    # Reuse already-computed 3-seed CDANN Frozen-Embedding Format Probe if present
    probe_json_path = metrics_root / "cdann_format_probe_val.json"
    if probe_json_path.exists():
        analysis["cdann_linear_format_probe"] = json.load(open(probe_json_path, encoding="utf-8"))
        print("\n[Stage 7] Loaded 3-seed CDANN Format Probe from outputs/metrics/cdann_format_probe_val.json", flush=True)

    # Figure 11 (300 dpi): 3-Seed Ablation Summary + Efficiency Pareto (Params & Latency vs Test Macro-F1)
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
        # Panel A: Unconfounded + CDANN 3-seed ablation bars on Test
        bar_order = [
            ("v0_baseline", "v0: Yalın\nOmurga"),
            ("v1_msfpf_no_rlsa", "v1: +MS-FPF\n(−RLSA)"),
            ("v2_rlsa_only_no_msfpf", "v2-RLSA\n(−MS-FPF)"),
            ("v2_retinalayer_net", "v2: RetinaLayer\n(MS-FPF+RLSA)"),
            ("v3_full_cdann", "v3: +CDANN\n(Negatif Bulgu)"),
        ]
        labels_a, means_a, stds_a, drus_a = [], [], [], []
        for k, lbl in bar_order:
            if k in abl_stats:
                labels_a.append(lbl)
                means_a.append(abl_stats[k]["test_macro_f1_mean"])
                stds_a.append(abl_stats[k]["test_macro_f1_std"])
                drus_a.append(abl_stats[k]["test_drusen_f1_mean"])
        if labels_a:
            x = np.arange(len(labels_a))
            colors = ["#7f8c8d", "#3498db", "#5dade2", "#1e8449", "#e67e22"][:len(labels_a)]
            bars = ax1.bar(x, means_a, yerr=stds_a, capsize=4, color=colors, edgecolor="black", linewidth=0.7, alpha=0.9)
            for xi, m_val, s_val, dr_val in zip(x, means_a, stds_a, drus_a):
                ax1.text(xi, m_val + s_val + 0.004, f"{m_val:.4f}\n(DR:{dr_val:.3f})", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
            ax1.set_xticks(x)
            ax1.set_xticklabels(labels_a, fontsize=8.5)
            ax1.set_ylim(max(0.75, min(means_a) - 0.05), min(1.0, max(means_a) + 0.045))
            ax1.set_ylabel("Test Macro-F1 (3 Tohum Ort. ± SS)", fontsize=9.5)
            ax1.set_title("(a) RetinaLayer-Net 3-Tohumlu Ablasyon (Test, n=1000)", fontsize=10, fontweight="bold")
            ax1.grid(axis="y", linestyle="--", alpha=0.35)

        # Panel B: Efficiency Scatter (Params vs Test Macro-F1, bubble size ~ latency)
        fam_colors = {
            "Scratch_CNN": "#2980b9",
            "Transfer_CNN": "#7f8c8d",
            "Vision_Transformer": "#8e44ad",
            "Original_Model": "#1e8449",
            "Hybrid_Ensemble": "#c0392b",
        }
        plotted_rids = [
            ("scratch_dwcnn_weighted_ce_seed42", "Scratch-DWCNN"),
            ("scratch_rescnn_weighted_ce_seed42", "Scratch-ResCNN"),
            ("mobilenetv3_large_100_weighted_ce_seed42", "MobileNetV3-L"),
            ("efficientnet_b0_weighted_ce_seed42", "EfficientNet-B0"),
            ("densenet121_weighted_ce_seed42", "DenseNet-121"),
            ("inception_v3_weighted_ce_seed42", "Inception-v3"),
            ("resnet50_weighted_ce_seed42", "ResNet-50"),
            ("tuned_swin_tiny_seed42", "Swin-Tiny (Tuned)"),
            ("tuned_convnext_tiny_seed42", "ConvNeXt-Tiny (Tuned)"),
            ("orig_convnext_tiny_v2_msfpf_rlsa_seed42", "RetinaLayer-Net (v2)"),
            ("hybrid_ensemble_3family", "Hibrit Topluluk"),
        ]
        seen_fams = set()
        for rid, short_lbl in plotted_rids:
            sub = res_df[res_df["run_id"] == rid]
            if sub.empty or not str(sub["test_macro_f1"].iloc[0]):
                continue
            pm = float(sub["params_total"].iloc[0]) / 1e6
            tf1 = float(sub["test_macro_f1"].iloc[0])
            lat = float(sub["latency_median_ms"].iloc[0]) if str(sub["latency_median_ms"].iloc[0]) else 10.0
            fam = str(sub["model_family"].iloc[0])
            c = fam_colors.get(fam, "#34495e")
            lbl_leg = fam if fam not in seen_fams else None
            seen_fams.add(fam)
            ax2.scatter(pm, tf1, s=max(45, lat * 12), color=c, edgecolors="black", linewidth=0.7, alpha=0.88, label=lbl_leg)
            ax2.annotate(f"{short_lbl}\n({lat:.1f}ms)", (pm, tf1), textcoords="offset points", xytext=(5, 4), fontsize=7.0)
        ax2.set_xlabel("Parametre Sayısı (Milyon) — Daire Boyutu: Medyan Gecikme (ms)", fontsize=9.0)
        ax2.set_ylabel("Test Macro-F1 (n=1000)", fontsize=9.5)
        ax2.set_title("(b) Doğruluk – Parametre – Gecikme Verimlilik Analizi", fontsize=10, fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(fontsize=7.5, loc="lower right", framealpha=0.9)
        plt.tight_layout()
        fig.savefig(fig_root / "fig11_ablation_efficiency.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("[Stage 7] Saved fig11_ablation_efficiency.png (300 dpi)", flush=True)
    except Exception as exc:
        print(f"[WARN] Could not generate fig11_ablation_efficiency.png: {exc}", flush=True)

    with open(metrics_root / "final_test_analysis.json", "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    print(f"\n[Stage 7] COMPLETE! Updated {args.results_csv} and saved outputs/metrics/final_test_analysis.json")


if __name__ == "__main__":
    main()
