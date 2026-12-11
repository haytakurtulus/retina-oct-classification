"""Polish fig11 (ablation + efficiency) and fig13 (corruption robustness) from saved JSON/CSV results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def polish_fig11() -> None:
    analysis = json.load(open("outputs/metrics/final_test_analysis.json", encoding="utf-8"))
    res_df = pd.read_csv("results.csv", dtype=str).fillna("")
    abl_stats = analysis["ablation_3seed_summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=300)

    # Panel A: 3-Seed Ablation Summary on Test
    bar_order = [
        ("v0_baseline", "v0: Yalın\nOmurga"),
        ("v1_msfpf_no_rlsa", "v1: +MS-FPF\n(−RLSA)"),
        ("v2_rlsa_only_no_msfpf", "v2-RLSA\n(−MS-FPF)"),
        ("v2_retinalayer_net", "v2: RetinaLayer\n(MS-FPF+RLSA)"),
        ("v3_full_cdann", "v3: +CDANN\n(Ek Varyant)"),
    ]
    labels_a, means_a, stds_a, drus_a = [], [], [], []
    for k, lbl in bar_order:
        if k in abl_stats:
            labels_a.append(lbl)
            means_a.append(abl_stats[k]["test_macro_f1_mean"])
            stds_a.append(abl_stats[k]["test_macro_f1_std"])
            drus_a.append(abl_stats[k]["test_drusen_f1_mean"])

    x = np.arange(len(labels_a))
    colors = ["#7f8c8d", "#3498db", "#5dade2", "#1e8449", "#e67e22"]
    ax1.bar(x, means_a, yerr=stds_a, capsize=4, color=colors, edgecolor="black", linewidth=0.75, alpha=0.92)
    for xi, m_val, s_val, dr_val in zip(x, means_a, stds_a, drus_a):
        ax1.text(
            xi,
            m_val + s_val + 0.0022,
            f"{m_val:.4f}\n(DR:{dr_val:.3f})",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=8.4)
    ax1.set_ylim(0.940, 1.012)
    ax1.set_ylabel("Test Macro-F1 (3 Tohum Ort. ± SS)", fontsize=9.5)
    ax1.set_title("(a) RetinaLayer-Net 3-Tohumlu Ablasyon (Test, n=1.000)", fontsize=10, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Efficiency Pareto Scatter (Params vs Test Macro-F1, non-overlapping annotations)
    fam_colors = {
        "Scratch_CNN": "#2980b9",
        "Transfer_CNN": "#7f8c8d",
        "Vision_Transformer": "#8e44ad",
        "Original_Model": "#1e8449",
        "Hybrid_Ensemble": "#c0392b",
    }
    fam_labels = {
        "Scratch_CNN": "Sıfırdan CNN",
        "Transfer_CNN": "Transfer CNN",
        "Vision_Transformer": "Vision Transformer",
        "Original_Model": "Özgün Model (RetinaLayer-Net)",
        "Hybrid_Ensemble": "Hibrit Topluluk (3 Aile)",
    }
    plotted_rids = [
        ("tuned_scratch_dwcnn_seed42", "Tuned Scratch-DWCNN", (6, 4)),
        ("scratch_rescnn_weighted_ce_seed42", "Scratch-ResCNN", (6, 8)),
        ("mobilenetv3_large_100_weighted_ce_seed42", "MobileNetV3-L", (-4, -22)),
        ("efficientnet_b0_weighted_ce_seed42", "EfficientNet-B0", (7, -2)),
        ("densenet121_weighted_ce_seed42", "DenseNet-121", (10, -4)),
        ("inception_v3_weighted_ce_seed42", "Inception-v3", (7, -2)),
        ("resnet50_weighted_ce_seed42", "ResNet-50", (7, -4)),
        ("tuned_swin_tiny_seed42", "Swin-Tiny (Tuned)", (7, -4)),
        ("tuned_convnext_tiny_seed42", "ConvNeXt-Tiny (Tuned)", (7, -4)),
        ("orig_convnext_tiny_v2_msfpf_rlsa_seed42", "RetinaLayer-Net (v2)", (7, 3)),
        ("hybrid_ensemble_3family", "Hibrit Topluluk", (-78, -22)),
    ]
    seen_fams = set()
    for rid, short_lbl, offset in plotted_rids:
        sub = res_df[res_df["run_id"] == rid]
        if sub.empty or not str(sub["test_macro_f1"].iloc[0]):
            continue
        pm = float(sub["params_total"].iloc[0]) / 1e6
        tf1 = float(sub["test_macro_f1"].iloc[0])
        lat = float(sub["latency_median_ms"].iloc[0]) if str(sub["latency_median_ms"].iloc[0]) else 10.0
        fam = str(sub["model_family"].iloc[0])
        c = fam_colors.get(fam, "#34495e")
        lbl_leg = fam_labels.get(fam, fam) if fam not in seen_fams else None
        seen_fams.add(fam)
        ax2.scatter(pm, tf1, s=max(48, lat * 11), color=c, edgecolors="black", linewidth=0.75, alpha=0.90, label=lbl_leg)
        ax2.annotate(
            f"{short_lbl}\n({lat:.1f} ms)",
            (pm, tf1),
            textcoords="offset points",
            xytext=offset,
            fontsize=7.1,
            fontweight="bold" if fam in ("Original_Model", "Hybrid_Ensemble") else "normal",
        )
    ax2.set_xlim(-2, 64)
    ax2.set_ylim(0.970, 1.001)
    ax2.set_xlabel("Parametre Sayısı (Milyon) — Daire Boyutu: Medyan Gecikme (ms)", fontsize=9.0)
    ax2.set_ylabel("Test Macro-F1 (n=1.000)", fontsize=9.5)
    ax2.set_title("(b) Doğruluk – Parametre – Gecikme Verimlilik Analizi", fontsize=10, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.6, loc="lower right", framealpha=0.94, markerscale=0.7)

    plt.tight_layout()
    out = Path("outputs/figures/fig11_ablation_efficiency.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Polished {out}")


def polish_fig13() -> None:
    ct = json.load(open("outputs/challenging_tasks/challenging_tasks_summary.json", encoding="utf-8"))
    t1 = ct["task1_corruption_robustness"]
    cor_names = ["speckle_noise", "gaussian_blur", "jpeg_compression", "oct_vitreous_shadow"]
    titles = {
        "speckle_noise": "Çarpımsal Benek (Speckle)",
        "gaussian_blur": "Gaussian Bulanıklık",
        "jpeg_compression": "JPEG Sıkıştırma",
        "oct_vitreous_shadow": "OCT Vitreus Gölgelenme",
    }
    short_names = {
        "Özgün (RetinaLayer-Net v2) [RetinaLayer-Net (v2_msfpf_rlsa)]": "Özgün: RetinaLayer-Net (v2)",
        "En İyi Transfer [convnext_tiny]": "En İyi Transfer: ConvNeXt-Tiny (Tuned)",
    }
    styles = [
        {"color": "#1f77b4", "marker": "o", "ls": "-", "lw": 2.2},
        {"color": "#d62728", "marker": "s", "ls": "--", "lw": 2.2},
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.1), dpi=300, sharey=True)
    x_lbls = ["Temiz", "S1", "S2", "S3"]
    for idx, cname in enumerate(cor_names):
        ax = axes[idx]
        for (mname, mdata), st in zip(t1.items(), styles):
            ys = [mdata["clean_macro_f1"]] + [mdata["corruptions"][cname][s]["macro_f1"] for s in ("S1", "S2", "S3")]
            ax.plot(x_lbls, ys, label=short_names.get(mname, mname), markersize=6.5, **st)
            for xi, yv in enumerate(ys):
                dy = 0.0038 if st["color"] == "#1f77b4" else -0.0085
                ax.text(xi, yv + dy, f"{yv:.3f}", ha="center", fontsize=7.0, color=st["color"], fontweight="bold")
        ax.set_title(titles[cname], fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Bozulma Şiddeti", fontsize=8.8)
        ax.set_ylim(0.895, 1.008)
        ax.grid(True, linestyle="--", alpha=0.35)
        if idx == 0:
            ax.set_ylabel("Test Macro-F1 (n=1.000)", fontsize=9.5)
            ax.legend(loc="lower left", fontsize=7.6, framealpha=0.94)

    plt.tight_layout()
    out = Path("outputs/figures/fig13_corruption_robustness.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Polished {out}")


if __name__ == "__main__":
    polish_fig11()
    polish_fig13()
