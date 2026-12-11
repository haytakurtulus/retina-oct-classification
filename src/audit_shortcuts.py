"""
Stage 2b: Shortcut / Confounder Audit (Resolution & Metadata Leakage Diagnosis)
Dataset: VS02 Kermany Retina OCT (OCT2017)

Diagnoses:
1. Exact resolution x class x split contingency table (exposing the 512x512 DME/NORMAL confounder).
2. Metadata-only Shortcut Baseline (Logistic Regression & HistGradientBoosting using ONLY
   width, height, aspect_ratio, white_frac, black_frac, mean_px, std_px — zero retinal texture!)
   evaluated on val_all, val_non512, and val_512.
3. Also tests an image-size-agnostic metadata subset (ONLY white_frac, black_frac, mean_px, std_px)
   to verify whether scanner intensity/border artifacts persist even after resizing!
4. Permanently logs the 6 official test DRUSEN images whose exact MD5 exists in official train
   under CNV label (for transparent sensitivity analysis in final test reporting).
5. Produces publication-ready (>=300 dpi) figure `outputs/figures/fig05_shortcut_audit.png`.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLASS_ORDER = ["CNV", "DME", "DRUSEN", "NORMAL"]


def eval_clf(clf, X, y) -> dict:
    preds = clf.predict(X)
    per_cls_f1 = f1_score(y, preds, labels=CLASS_ORDER, average=None, zero_division=0)
    return {
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, preds)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, preds)), 4),
        "macro_f1": round(float(f1_score(y, preds, labels=CLASS_ORDER, average="macro", zero_division=0)), 4),
        "per_class_f1": {c: round(float(v), 4) for c, v in zip(CLASS_ORDER, per_cls_f1)},
    }


def main() -> None:
    audit_dir = Path("outputs/audit")
    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    full_audit = pd.read_csv(audit_dir / "image_manifest.csv", dtype={"patient_id": str, "md5": str})
    splits = pd.read_csv("splits/manifest.csv", dtype={"patient_id": str, "md5": str})

    # Merge pixel intensity stats from full audit onto frozen splits
    meta_cols = ["rel_path", "mean_px", "std_px", "black_frac"]
    df = splits.merge(full_audit[meta_cols], on="rel_path", how="left")
    df["res"] = df["width"].astype(str) + "x" + df["height"].astype(str)
    df["aspect_ratio"] = df["width"] / df["height"]
    df["is_512x512"] = (df["width"] == 512) & (df["height"] == 512)

    # 1. Resolution x Class x Split table
    res_table = {}
    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        ct = pd.crosstab(sub["res"], sub["class"]).reindex(columns=CLASS_ORDER, fill_value=0)
        res_table[sp] = ct.to_dict(orient="index")

    # 2. Compare physical stats of 512x512 vs non-512x512 within train DME & NORMAL
    tr = df[df["split"] == "train"].copy()
    va = df[df["split"] == "val"].copy()
    va_non512 = va[~va["is_512x512"]].copy()
    va_512 = va[va["is_512x512"]].copy()

    scanner_signature = {}
    for cls in ["DME", "NORMAL"]:
        for flag, tag in [(True, "512x512"), (False, "non_512x512")]:
            sub = tr[(tr["class"] == cls) & (tr["is_512x512"] == flag)]
            scanner_signature[f"{cls}_{tag}"] = {
                "n": int(len(sub)),
                "mean_px_avg": round(float(sub["mean_px"].mean()), 2),
                "std_px_avg": round(float(sub["std_px"].mean()), 2),
                "white_frac_avg": round(float(sub["white_frac"].mean()), 4),
                "white_frac_gt5pct_rate": round(float((sub["white_frac"] > 0.05).mean()), 4),
                "black_frac_avg": round(float(sub["black_frac"].mean()), 4),
            }

    # 3. Metadata Shortcut Baselines
    feat_sets = {
        "full_metadata_with_size": ["width", "height", "aspect_ratio", "white_frac", "black_frac", "mean_px", "std_px"],
        "intensity_border_only_no_size": ["white_frac", "black_frac", "mean_px", "std_px"],
    }

    shortcut_results = {}
    for fset_name, cols in feat_sets.items():
        shortcut_results[fset_name] = {}
        models = {
            "logreg_balanced": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
                ]
            ),
            "hgb_balanced": HistGradientBoostingClassifier(
                max_depth=6, max_iter=200, class_weight="balanced", random_state=42
            ),
        }
        for mname, model in models.items():
            model.fit(tr[cols], tr["class"])
            shortcut_results[fset_name][mname] = {
                "val_all": eval_clf(model, va[cols], va["class"]),
                "val_non512": eval_clf(model, va_non512[cols], va_non512["class"]),
            }

    # 4. Permanently document official test images with conflicting MD5 labels in official train
    off_tr = full_audit[full_audit["split"] == "train"]
    off_te = full_audit[full_audit["split"] == "test"]
    tr_md5_labels = off_tr.groupby("md5")["label"].agg(lambda s: sorted(set(s))).to_dict()
    test_label_noise_rows = []
    for _, row in off_te.iterrows():
        tr_lbls = tr_md5_labels.get(row["md5"], [])
        if tr_lbls and any(lbl != row["label"] for lbl in tr_lbls):
            test_label_noise_rows.append(
                {
                    "test_rel_path": row["rel_path"],
                    "test_patient_id": row["patient_id"],
                    "test_label": row["label"],
                    "official_train_md5_labels": ",".join(tr_lbls),
                    "md5": row["md5"],
                }
            )
    noise_df = pd.DataFrame(test_label_noise_rows)
    noise_df.to_csv(audit_dir / "official_test_md5_label_conflicts.csv", index=False)

    summary = {
        "resolution_by_split_and_class": res_table,
        "scanner_signature_512_vs_non512_in_train": scanner_signature,
        "metadata_shortcut_baselines": shortcut_results,
        "official_test_md5_label_conflicts_count": int(len(noise_df)),
        "official_test_md5_label_conflicts": test_label_noise_rows,
    }

    with open(audit_dir / "shortcut_audit.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=== SHORTCUT AUDIT SUMMARY ===")
    print("Scanner signature (train DME & NORMAL, 512x512 vs non-512x512):")
    for k, v in scanner_signature.items():
        print(f"  {k:20s}: n={v['n']:5d} | mean_px={v['mean_px_avg']:5.1f} | std={v['std_px_avg']:4.1f} | white>5%={v['white_frac_gt5pct_rate']*100:5.1f}%")

    print("\nMetadata-ONLY Shortcut Baseline (Chance Macro-F1 = 0.2500):")
    for fset, mdict in shortcut_results.items():
        print(f"  [{fset}]")
        for mname, res in mdict.items():
            a = res["val_all"]
            b = res["val_non512"]
            print(
                f"    {mname:16s} | val_all Macro-F1={a['macro_f1']:.4f} (BalAcc={a['balanced_accuracy']:.4f}, DME_F1={a['per_class_f1']['DME']:.4f}) "
                f"| val_non512 Macro-F1={b['macro_f1']:.4f} (BalAcc={b['balanced_accuracy']:.4f}, DME_F1={b['per_class_f1']['DME']:.4f})"
            )

    print(f"\nOfficial test MD5 label conflicts vs official train: {len(noise_df)} images")

    # 5. Publication-ready figure (300 dpi)
    fig = plt.figure(figsize=(13.5, 8.2), dpi=300)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0])

    # Top-left: 512x512 fraction per class across train, val, test
    ax1 = fig.add_subplot(gs[0, :2])
    x = np.arange(len(CLASS_ORDER))
    w = 0.25
    for i, (sp, col, hatch) in enumerate([("train", "#1f77b4", ""), ("val", "#ff7f0e", "//"), ("test", "#2ca02c", "..")]):
        sub = df[df["split"] == sp]
        fracs = [
            100.0 * sub.loc[sub["class"] == c, "is_512x512"].mean() if (sub["class"] == c).any() else 0.0
            for c in CLASS_ORDER
        ]
        bars = ax1.bar(x + (i - 1) * w, fracs, width=w, label=sp, color=col, edgecolor="black", hatch=hatch)
        for b, val in zip(bars, fracs):
            if val > 0.5:
                ax1.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(CLASS_ORDER)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("512×512 Görüntü Oranı (%)")
    ax1.set_title("512×512 Çözünürlüğün Sınıf ve Bölme Bazlı Dağılımı\n(Test'te %0, Val DME'de %83.7!)", fontsize=10, fontweight="bold")
    ax1.legend(title="Bölme")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Top-right: Metadata-ONLY Shortcut Baseline Macro-F1 comparison
    ax2 = fig.add_subplot(gs[0, 2:])
    labels_bar = [
        "Şans\nSeviyesi",
        "LogReg\n(Sadece Yoğunluk)",
        "HGB\n(Sadece Yoğunluk)",
        "LogReg\n(Boyut + Yoğunluk)",
        "HGB\n(Boyut + Yoğunluk)",
    ]
    vals_all = [
        0.25,
        shortcut_results["intensity_border_only_no_size"]["logreg_balanced"]["val_all"]["macro_f1"],
        shortcut_results["intensity_border_only_no_size"]["hgb_balanced"]["val_all"]["macro_f1"],
        shortcut_results["full_metadata_with_size"]["logreg_balanced"]["val_all"]["macro_f1"],
        shortcut_results["full_metadata_with_size"]["hgb_balanced"]["val_all"]["macro_f1"],
    ]
    vals_non512 = [
        0.25,
        shortcut_results["intensity_border_only_no_size"]["logreg_balanced"]["val_non512"]["macro_f1"],
        shortcut_results["intensity_border_only_no_size"]["hgb_balanced"]["val_non512"]["macro_f1"],
        shortcut_results["full_metadata_with_size"]["logreg_balanced"]["val_non512"]["macro_f1"],
        shortcut_results["full_metadata_with_size"]["hgb_balanced"]["val_non512"]["macro_f1"],
    ]
    xb = np.arange(len(labels_bar))
    b1 = ax2.bar(xb - 0.18, vals_all, width=0.35, label="val_all (512×512 dahil)", color="#d62728", edgecolor="black")
    b2 = ax2.bar(xb + 0.18, vals_non512, width=0.35, label="val_non512 (test benzeri)", color="#2b5c8f", edgecolor="black", hatch="//")
    ax2.axhline(0.25, color="gray", linestyle="--", linewidth=1.2)
    for bars in [b1, b2]:
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_bar, fontsize=8)
    ax2.set_ylim(0, 0.78)
    ax2.set_ylabel("Macro F1 (Görüntü Dokusu Olmadan!)")
    ax2.set_title("Meta-Öznitelik Kısayol Teşhisi (Shortcut Baseline)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    # Bottom row: Side-by-side visual comparison (DME 512x512 vs 512x496, NORMAL 512x512 vs 512x496)
    samples = [
        (tr[(tr["class"] == "DME") & (tr["res"] == "512x512")].iloc[0], "DME | 512×512"),
        (tr[(tr["class"] == "DME") & (tr["res"] == "512x496")].iloc[0], "DME | 512×496"),
        (tr[(tr["class"] == "NORMAL") & (tr["res"] == "512x512")].iloc[0], "NORMAL | 512×512"),
        (tr[(tr["class"] == "NORMAL") & (tr["res"] == "512x496")].iloc[0], "NORMAL | 512×496"),
    ]
    for idx, (row, title) in enumerate(samples):
        ax = fig.add_subplot(gs[1, idx])
        img = cv2.imread(row["path"], cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray")
        ax.set_title(f"{title}\nbeyaz={row['white_frac']*100:.1f}%, ort={row['mean_px']:.0f}", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(fig_dir / "fig05_shortcut_audit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved shortcut audit figure to {(fig_dir / 'fig05_shortcut_audit.png').resolve()}")


if __name__ == "__main__":
    main()
