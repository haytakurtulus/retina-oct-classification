"""Pre-Writing Final Statistical Checks:

1. Val-Test Gap Analysis:
   - (a) Format-matched validation score: restrict val_non512 to ONLY resolutions present in official test.csv.
   - (b) Patient-level error concentration on val (Gini / top-k patients share of all val errors).
2. 3-Seed Unseen OCT Corruption Robustness (Delta = clean - corrupted, mean +/- std) for
   RetinaLayer-Net (v2) vs tuned_convnext_tiny across seeds {42, 123, 2026}.
   Also updates fig13_corruption_robustness.png with 3-seed mean +/- std curves!
3. Matched Leakage Decomposition Table (clean vs leaky ResNet-50 on IDENTICAL subsets):
   - Full test (n=1000)
   - leaky_train exact MD5 duplicates (n=512) vs non-duplicates (n=488)
   - leaky_train patient-leaked (n=766) vs patient-unseen (n=234)
   - Pure patient-leaked WITHOUT MD5 copy (n=254)
   - Official archive MD5 duplicates (n=595) vs non-duplicates (n=405)
4. Unified 3-Family Holm-Bonferroni McNemar Correction (all 9 matched-seed tests + 3 prob-avg tests)
   & 1000-bootstrap 95% CI for Hybrid Ensemble (998/1000).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from challenging_tasks import CORRUPTION_SPECS, CorruptedOCTDataset, load_checkpoint_model, predict_logits
from dataset import build_transforms
from metrics_utils import bootstrap_macro_f1_ci, compute_classification_metrics, softmax_np


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def analyze_val_test_gap() -> Dict[str, Any]:
    val_df = pd.read_csv("splits/val.csv", dtype={"patient_id": str})
    test_df = pd.read_csv("splits/test.csv", dtype={"patient_id": str})
    val_res = (val_df["width"].astype(str) + "x" + val_df["height"].astype(str)).to_numpy()
    test_res_set = set((test_df["width"].astype(str) + "x" + test_df["height"].astype(str)).unique())
    non512_mask = ~((val_df["width"] == 512) & (val_df["height"] == 512)).to_numpy()
    test_fmt_mask = np.isin(val_res, list(test_res_set))
    wide_fmt_mask = non512_mask & (~test_fmt_mask)

    res_counts_val = pd.Series(val_res).value_counts().to_dict()
    res_counts_test = pd.Series(test_df["width"].astype(str) + "x" + test_df["height"].astype(str)).value_counts().to_dict()

    models_to_check = [
        "orig_convnext_tiny_v2_msfpf_rlsa_seed42",
        "tuned_convnext_tiny_seed42",
        "tuned_scratch_dwcnn_seed42",
        "resnet50_weighted_ce_seed42",
        "tuned_swin_tiny_seed42",
    ]
    per_model = {}
    for rid in models_to_check:
        z = np.load(f"outputs/metrics/{rid}/val_outputs.npz")
        y = z["y_true"]
        p = z["probs"]
        preds = p.argmax(1)
        m_non512 = compute_classification_metrics(y[non512_mask], preds[non512_mask], p[non512_mask])
        m_tfmt = compute_classification_metrics(y[test_fmt_mask], preds[test_fmt_mask], p[test_fmt_mask])
        m_wide = compute_classification_metrics(y[wide_fmt_mask], preds[wide_fmt_mask], p[wide_fmt_mask])

        # Patient-level error concentration on val_non512
        sub_df = val_df.loc[non512_mask, ["patient_id", "class"]].copy()
        sub_df["err"] = (preds[non512_mask] != y[non512_mask]).astype(int)
        pat_stats = sub_df.groupby("patient_id").agg(n_imgs=("err", "size"), n_err=("err", "sum")).reset_index()
        pat_stats["err_rate"] = pat_stats["n_err"] / pat_stats["n_imgs"]
        pat_stats = pat_stats.sort_values("n_err", ascending=False)
        total_err = int(pat_stats["n_err"].sum())
        n_pat = len(pat_stats)
        pat_with_err = int((pat_stats["n_err"] > 0).sum())
        top10_share = float(pat_stats.head(10)["n_err"].sum() / max(1, total_err))
        top20_share = float(pat_stats.head(20)["n_err"].sum() / max(1, total_err))
        pat_all_wrong = int(((pat_stats["n_imgs"] >= 3) & (pat_stats["err_rate"] >= 0.8)).sum())

        per_model[rid] = {
            "val_non512_n": int(non512_mask.sum()),
            "val_non512_bal_macro_f1": m_non512["balanced_macro_f1"],
            "val_test_matched_fmt_n": int(test_fmt_mask.sum()),
            "val_test_matched_fmt_bal_macro_f1": m_tfmt["balanced_macro_f1"],
            "val_test_matched_fmt_acc": m_tfmt["accuracy"],
            "val_wide_only_fmt_n": int(wide_fmt_mask.sum()),
            "val_wide_only_fmt_bal_macro_f1": m_wide["balanced_macro_f1"],
            "val_wide_only_fmt_acc": m_wide["accuracy"],
            "patient_error_concentration": {
                "total_val_non512_errors": total_err,
                "total_val_non512_patients": n_pat,
                "patients_with_ge1_error": pat_with_err,
                "pct_patients_with_error": round(100.0 * pat_with_err / max(1, n_pat), 1),
                "top10_patients_error_share_pct": round(100.0 * top10_share, 1),
                "top20_patients_error_share_pct": round(100.0 * top20_share, 1),
                "patients_ge3_imgs_with_ge80pct_error": pat_all_wrong,
            },
        }
    return {
        "test_resolutions": res_counts_test,
        "val_resolutions": res_counts_val,
        "per_model": per_model,
    }


def analyze_matched_leakage_table() -> Dict[str, Any]:
    test_df = pd.read_csv("splits/test.csv", dtype={"patient_id": str})
    manifest = pd.read_csv("outputs/audit/image_manifest.csv", dtype={"patient_id": str})
    leaky_tr = pd.read_csv("splits/leaky_official_train.csv", dtype={"patient_id": str})

    off_tr_md5 = set(manifest[manifest["split"] == "train"]["md5"].astype(str))
    ltr_md5 = set(leaky_tr["md5"].astype(str))
    ltr_pid = set(leaky_tr["patient_id"].astype(str))

    masks = {
        "full_test_1000": np.ones(len(test_df), dtype=bool),
        "leaky_train_md5_dup": test_df["md5"].astype(str).isin(ltr_md5).to_numpy(),
        "leaky_train_non_dup": (~test_df["md5"].astype(str).isin(ltr_md5)).to_numpy(),
        "leaky_train_patient_leaked": test_df["patient_id"].astype(str).isin(ltr_pid).to_numpy(),
        "leaky_train_patient_unseen": (~test_df["patient_id"].astype(str).isin(ltr_pid)).to_numpy(),
        "leaky_train_patient_only_no_md5": (
            test_df["patient_id"].astype(str).isin(ltr_pid) & (~test_df["md5"].astype(str).isin(ltr_md5))
        ).to_numpy(),
        "official_archive_md5_dup": test_df["md5"].astype(str).isin(off_tr_md5).to_numpy(),
        "official_archive_non_dup": (~test_df["md5"].astype(str).isin(off_tr_md5)).to_numpy(),
    }

    out = {}
    for label, rid in [
        ("leaky_option_B_resnet50", "ref_leaky_resnet50_seed42"),
        ("clean_option_A_resnet50", "resnet50_weighted_ce_seed42"),
    ]:
        z = np.load(f"outputs/metrics/{rid}/test_outputs.npz")
        y, probs = z["y_true"], z["probs"]
        preds = probs.argmax(1)
        out[label] = {}
        for mname, m in masks.items():
            cm = compute_classification_metrics(y[m], preds[m], probs[m])
            n_cor = int((preds[m] == y[m]).sum())
            out[label][mname] = {
                "n": int(m.sum()),
                "n_correct": n_cor,
                "accuracy": cm["accuracy"],
                "macro_f1": cm["macro_f1"],
                "bal_acc": cm["balanced_accuracy"],
            }
    return out


def analyze_3seed_corruptions(device: torch.device) -> Dict[str, Any]:
    test_df = pd.read_csv("splits/test.csv", dtype={"patient_id": str})
    seeds = [42, 123, 2026]
    families = {
        "RetinaLayer-Net (v2)": [f"orig_convnext_tiny_v2_msfpf_rlsa_seed{s}" for s in seeds],
        "ConvNeXt-Tiny (Tuned)": [f"tuned_convnext_tiny_seed{s}" for s in seeds],
    }

    raw_results: Dict[str, Dict[str, Any]] = {}
    summary: Dict[str, Dict[str, Any]] = {}

    for fam_name, rids in families.items():
        raw_results[fam_name] = {}
        for rid in rids:
            ckpt = Path("outputs/checkpoints") / rid / "best_model.pt"
            model, mean, std, input_size, _ = load_checkpoint_model(ckpt, device)
            tf = build_transforms(input_size, mean, std, is_train=False)

            clean_ds = CorruptedOCTDataset(test_df, transform=tf, corruption_name=None)
            clean_loader = DataLoader(clean_ds, batch_size=64, shuffle=False, num_workers=0)
            cl_logits, y_test = predict_logits(model, clean_loader, device)
            cl_probs = softmax_np(cl_logits)
            clean_f1 = compute_classification_metrics(y_test, cl_probs.argmax(1), cl_probs)["macro_f1"]

            cor_res: Dict[str, Dict[str, float]] = {}
            for cname, specs in CORRUPTION_SPECS.items():
                cor_res[cname] = {}
                for sp in specs:
                    ds = CorruptedOCTDataset(test_df, transform=tf, corruption_name=cname, params=sp)
                    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
                    lg, yt = predict_logits(model, loader, device)
                    pr = softmax_np(lg)
                    f1 = compute_classification_metrics(yt, pr.argmax(1), pr)["macro_f1"]
                    cor_res[cname][f"S{sp['level']}"] = round(float(f1), 4)
            raw_results[fam_name][rid] = {"clean_macro_f1": round(float(clean_f1), 4), "corruptions": cor_res}
            print(f"[3-Seed Corruptions] Done {rid} (clean={clean_f1:.4f}, speckleS3={cor_res['speckle_noise']['S3']:.4f})", flush=True)

        # Aggregate mean +/- std of absolute Macro-F1 AND Delta (clean - corrupted)
        cl_vals = [raw_results[fam_name][r]["clean_macro_f1"] for r in rids]
        fam_sum: Dict[str, Any] = {
            "clean_mean": round(float(np.mean(cl_vals)), 4),
            "clean_std": round(float(np.std(cl_vals, ddof=1)), 4),
            "corruptions": {},
        }
        for cname in CORRUPTION_SPECS:
            fam_sum["corruptions"][cname] = {}
            for lvl in ("S1", "S2", "S3"):
                vals = [raw_results[fam_name][r]["corruptions"][cname][lvl] for r in rids]
                deltas = [raw_results[fam_name][r]["clean_macro_f1"] - raw_results[fam_name][r]["corruptions"][cname][lvl] for r in rids]
                fam_sum["corruptions"][cname][lvl] = {
                    "macro_f1_mean": round(float(np.mean(vals)), 4),
                    "macro_f1_std": round(float(np.std(vals, ddof=1)), 4),
                    "delta_drop_mean": round(float(np.mean(deltas)), 4),
                    "delta_drop_std": round(float(np.std(deltas, ddof=1)), 4),
                }
        summary[fam_name] = fam_sum

    # Re-plot fig13_corruption_robustness.png showing 3-seed mean +/- std Delta Drop (clean - corrupted)!
    cor_names = ["speckle_noise", "gaussian_blur", "jpeg_compression", "oct_vitreous_shadow"]
    titles = {
        "speckle_noise": "Çarpımsal Benek (Speckle)",
        "gaussian_blur": "Gaussian Bulanıklık",
        "jpeg_compression": "JPEG Sıkıştırma",
        "oct_vitreous_shadow": "OCT Vitreus Gölgelenme",
    }
    styles = {
        "RetinaLayer-Net (v2)": {"color": "#1f77b4", "marker": "o", "ls": "-", "lw": 2.1},
        "ConvNeXt-Tiny (Tuned)": {"color": "#d62728", "marker": "s", "ls": "--", "lw": 2.1},
    }
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.3), dpi=300, sharey=True)
    x_pos = np.arange(4)
    x_lbls = ["Temiz", "S1", "S2", "S3"]
    for idx, cname in enumerate(cor_names):
        ax = axes[idx]
        for fam_name, st in styles.items():
            fsum = summary[fam_name]
            means = [0.0] + [fsum["corruptions"][cname][s]["delta_drop_mean"] * 100.0 for s in ("S1", "S2", "S3")]
            stds = [0.0] + [fsum["corruptions"][cname][s]["delta_drop_std"] * 100.0 for s in ("S1", "S2", "S3")]
            ax.errorbar(x_pos, means, yerr=stds, capsize=3.5, label=f"{fam_name} (3 tohum)", markersize=6.0, **st)
            ax.text(
                3.0,
                means[3] + (0.45 if fam_name.startswith("Conv") else -0.85),
                f"−{means[3]:.2f}±{stds[3]:.2f}",
                ha="center",
                fontsize=7.3,
                color=st["color"],
                fontweight="bold",
            )
        ax.axhline(0.0, color="gray", lw=0.8, alpha=0.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_lbls, fontsize=8.5)
        ax.set_title(titles[cname], fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Bozulma Şiddeti", fontsize=8.8)
        ax.grid(True, linestyle="--", alpha=0.35)
        if idx == 0:
            ax.set_ylabel("Temize Göre F1 Düşüşü Δ (Yüzde Puan, ↓ daha iyi)", fontsize=9.0)
            ax.legend(loc="upper left", fontsize=7.8, framealpha=0.94)
    plt.tight_layout()
    fig.savefig("outputs/figures/fig13_corruption_robustness.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[3-Seed Corruptions] Updated fig13_corruption_robustness.png (3-seed Delta Drop, 300 dpi)", flush=True)

    return {"per_run": raw_results, "summary_3seed": summary}


def analyze_unified_holm_and_hybrid_ci() -> Dict[str, Any]:
    fa = json.load(open("outputs/metrics/final_test_analysis.json", encoding="utf-8"))
    suite = fa["mcnemar_protocol_suite"]
    all_9_seeds = {}
    all_3_avgs = {}
    for key in (
        "primary_v2_vs_v0_baseline",
        "secondary_v2_vs_tuned_convnext",
        "val_selected_most_impactful_unconfounded",
    ):
        for sk, sv in suite[key]["per_matched_seed"].items():
            all_9_seeds[f"{key}__{sk}"] = sv["p_value_exact"]
        all_3_avgs[key] = suite[key]["three_seed_prob_avg"]["p_value_exact"]

    # Hybrid Ensemble 1000-bootstrap 95% CI on test (998/1000)
    hmeta = json.load(open("outputs/metrics/hybrid_ensemble/hybrid_val_summary.json", encoding="utf-8"))
    members = hmeta["members"]
    weights = hmeta["weighted_avg_weights"]
    probs_list = []
    y_test = None
    for m in members:
        z = np.load(f"outputs/metrics/{m}/test_outputs.npz")
        probs_list.append(z["probs"])
        y_test = z["y_true"]
    comb = sum(w * p for w, p in zip(weights, probs_list))
    h_ci = bootstrap_macro_f1_ci(y_test, comb.argmax(1), n_bootstrap=1000, seed=42)

    return {
        "holm_adjusted_all_9_matched_seeds": holm_bonferroni(all_9_seeds),
        "holm_adjusted_all_3_prob_avgs": holm_bonferroni(all_3_avgs),
        "hybrid_ensemble_test_1000_bootstrap_95ci": h_ci,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[FinalReportAnalyses] Device: {device}", flush=True)

    out = {
        "val_test_gap": analyze_val_test_gap(),
        "matched_leakage_table": analyze_matched_leakage_table(),
        "unified_holm_and_hybrid_ci": analyze_unified_holm_and_hybrid_ci(),
        "corruptions_3seed": analyze_3seed_corruptions(device),
    }
    out_path = Path("outputs/metrics/final_report_checks.json")
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[FinalReportAnalyses] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
