"""
Stage 8: Two Pre-Registered Challenging Tasks (Original Model vs Best Pretrained Model)
Dataset: VS02 Kermany Retina OCT (Official Test Split — Final Evaluation Only)

Follows the pre-registered experimental protocol:
Task 1 — Unseen OCT Corruption Robustness (4 genuinely unseen corruptions x 3 severities):
  1. Multiplicative Speckle Noise:  x * (1 + sigma * n), sigma in {0.10, 0.25, 0.45}
  2. Gaussian Defocus Blur:         (kernel, sigma) in {(3, 0.8), (5, 1.6), (9, 3.0)}
  3. JPEG Compression:              quality in {60, 30, 12}
  4. OCT Vitreous Shadowing Band:   vertical dark attenuation strip across retina,
                                    (width_frac, alpha_dark) in {(0.06, 0.55), (0.12, 0.72), (0.20, 0.88)}
  (Note: Brightness/Contrast is NOT included as an "unseen" corruption because it was used
   during training augmentation —!)

Task 2 — Calibrated Selective Prediction (Risk–Coverage Analysis):
  - Calibrates logits via Temperature Scaling learned STRICTLY on `val`.
  - Reports 15-bin ECE & Brier score BEFORE and AFTER calibration.
  - Sweeps confidence thresholds on `test` to plot Risk–Coverage curves, compute AURC
    (Area Under Risk–Coverage Curve), and report exact error rates at 90% and 80% coverage
    (plus validation-chosen target-risk operating threshold).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader, Dataset

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import build_transforms
from metrics_utils import (
    CLASS_ORDER,
    CLASS_TO_IDX,
    compute_classification_metrics,
    compute_ece_and_brier,
    softmax_np,
)
from models.factory import build_model
from models.retinalayer_cdann import RetinaLayerCDANN

# PRE-REGISTERED CORRUPTION SEVERITY PARAMETERS
CORRUPTION_SPECS: Dict[str, List[Dict[str, Any]]] = {
    "speckle_noise": [
        {"level": 1, "label": "S1 (σ=0.10)", "sigma": 0.10},
        {"level": 2, "label": "S2 (σ=0.25)", "sigma": 0.25},
        {"level": 3, "label": "S3 (σ=0.45)", "sigma": 0.45},
    ],
    "gaussian_blur": [
        {"level": 1, "label": "S1 (k=3, σ=0.8)", "ksize": 3, "sigma": 0.8},
        {"level": 2, "label": "S2 (k=5, σ=1.6)", "ksize": 5, "sigma": 1.6},
        {"level": 3, "label": "S3 (k=9, σ=3.0)", "ksize": 9, "sigma": 3.0},
    ],
    "jpeg_compression": [
        {"level": 1, "label": "S1 (Q=60)", "quality": 60},
        {"level": 2, "label": "S2 (Q=30)", "quality": 30},
        {"level": 3, "label": "S3 (Q=12)", "quality": 12},
    ],
    "oct_vitreous_shadow": [
        {"level": 1, "label": "S1 (w=6%, α=0.55)", "width_frac": 0.06, "alpha": 0.55},
        {"level": 2, "label": "S2 (w=12%, α=0.72)", "width_frac": 0.12, "alpha": 0.72},
        {"level": 3, "label": "S3 (w=20%, α=0.88)", "width_frac": 0.20, "alpha": 0.88},
    ],
}


def apply_corruption(gray_u8: np.ndarray, name: str, params: Dict[str, Any], seed: int) -> np.ndarray:
    """Apply deterministic unseen OCT corruption to a uint8 grayscale image."""
    rng = np.random.default_rng(seed)
    if name == "speckle_noise":
        sigma = float(params["sigma"])
        x = gray_u8.astype(np.float32) / 255.0
        n = rng.normal(0.0, 1.0, size=x.shape).astype(np.float32)
        out = np.clip(x * (1.0 + sigma * n), 0.0, 1.0)
        return (out * 255.0).round().astype(np.uint8)

    if name == "gaussian_blur":
        k = int(params["ksize"])
        s = float(params["sigma"])
        return cv2.GaussianBlur(gray_u8, (k, k), sigmaX=s, sigmaY=s)

    if name == "jpeg_compression":
        q = int(params["quality"])
        ok, enc = cv2.imencode(".jpg", gray_u8, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            raise RuntimeError("JPEG encode failed.")
        return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)

    if name == "oct_vitreous_shadow":
        # Vertical dark attenuation band simulating vitreous opacity / vessel shadowing in OCT
        h, w = gray_u8.shape
        band_w = max(4, int(round(w * float(params["width_frac"]))))
        alpha = float(params["alpha"])
        center = int(rng.integers(int(w * 0.25), max(int(w * 0.25) + 1, int(w * 0.75))))
        x0 = max(0, center - band_w // 2)
        x1 = min(w, x0 + band_w)
        # Smooth Gaussian-edge vertical shadow profile
        xs = np.arange(w, dtype=np.float32)
        c = 0.5 * (x0 + x1)
        half = max(1.0, 0.5 * (x1 - x0))
        profile = np.exp(-0.5 * ((xs - c) / (half * 0.6)) ** 2)
        atten = 1.0 - alpha * profile  # (W,)
        out = gray_u8.astype(np.float32) * atten[None, :]
        return np.clip(out, 0, 255).round().astype(np.uint8)

    raise ValueError(f"Unknown corruption: {name}")


class CorruptedOCTDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform, corruption_name: str | None = None, params: Dict[str, Any] | None = None, seed: int = 42):
        self.paths = df["path"].tolist()
        self.labels = df["class"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
        self.transform = transform
        self.corruption_name = corruption_name
        self.params = params or {}
        self.seed = seed

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        gray = cv2.imread(self.paths[idx], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(f"Cannot read {self.paths[idx]}")
        if self.corruption_name is not None:
            gray = apply_corruption(gray, self.corruption_name, self.params, seed=self.seed + idx)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        tensor = self.transform(image=rgb)["image"]
        return tensor, int(self.labels[idx])


def load_checkpoint_model(ckpt_path: Path, device: torch.device) -> Tuple[nn.Module, List[float], List[float], int, str]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    input_size = int(ckpt.get("input_size", 224))
    if ckpt.get("model_type") == "RetinaLayerCDANN":
        flags = dict(ckpt["flags"])
        flags["use_cdann"] = False  # Discarded at inference -> 0 overhead!
        model = RetinaLayerCDANN(
            backbone_key=ckpt["backbone"],
            num_classes=4,
            embed_dim=int(ckpt.get("embed_dim", 256)),
            dropout=float(ckpt.get("dropout", 0.2)),
            pretrained=False,
            **flags,
        )
        model.load_state_dict(ckpt["model_state"], strict=True)
        mean, std = list(ckpt["mean"]), list(ckpt["std"])
        label = f"RetinaLayer-Net ({ckpt['version']})" if ckpt["version"] == "v2_msfpf_rlsa" else f"RetinaLayer ({ckpt['version']})"
    else:
        mkey = ckpt["model_key"]
        model, meta = build_model(mkey, num_classes=4, pretrained=False)
        model.load_state_dict(ckpt["model_state"], strict=True)
        mean, std = list(ckpt["model_meta"]["mean"]), list(ckpt["model_meta"]["std"])
        label = mkey
    model = model.to(device).eval()
    return model, mean, std, input_size, label


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    logits_all, y_all = [], []
    use_amp = device.type == "cuda"
    for imgs, ys in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(imgs)
        if not torch.isfinite(out).all():
            with torch.amp.autocast(device_type=device.type, enabled=False):
                out = model(imgs.float())
        logits_all.append(out.float().cpu().numpy())
        y_all.append(ys.numpy())
    return np.concatenate(logits_all, axis=0), np.concatenate(y_all, axis=0)


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """Learn scalar temperature T > 0 minimizing NLL strictly on validation set."""
    def nll(t: float) -> float:
        probs = softmax_np(val_logits / t)
        p_true = np.clip(probs[np.arange(len(val_y)), val_y], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    return float(res.x)


def compute_risk_coverage(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    """Compute Risk–Coverage curve, AURC, and error rate at 90% and 80% coverage."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    errors = (preds != y_true).astype(np.float64)

    order = np.argsort(-conf)  # highest confidence first
    sorted_err = errors[order]
    n = len(y_true)
    coverages = np.arange(1, n + 1) / float(n)
    risks = np.cumsum(sorted_err) / np.arange(1, n + 1)
    aurc = float(np.trapezoid(risks, coverages))

    def err_at_cov(target_cov: float) -> float:
        k = max(1, int(round(target_cov * n)))
        return float(risks[k - 1])

    return {
        "aurc": round(aurc, 5),
        "error_at_100pct": round(float(risks[-1]), 4),
        "error_at_90pct": round(err_at_cov(0.90), 4),
        "error_at_80pct": round(err_at_cov(0.80), 4),
        "error_at_70pct": round(err_at_cov(0.70), 4),
        "coverages": coverages[::5].tolist() + [1.0],
        "risks": risks[::5].tolist() + [float(risks[-1])],
    }


def plot_corruption_examples(test_df: pd.DataFrame, out_path: Path) -> None:
    """300 dpi visual grid showing all 4 unseen OCT corruptions x 3 severities on 1 test image."""
    sample_row = test_df[test_df["class"] == "DRUSEN"].iloc[0]
    orig = cv2.imread(sample_row["path"], cv2.IMREAD_GRAYSCALE)
    fig, axes = plt.subplots(4, 4, figsize=(13, 11), dpi=300)
    names_tr = {
        "speckle_noise": "Çarpımsal Benek\n(Speckle)",
        "gaussian_blur": "Gaussian\nBulanıklık",
        "jpeg_compression": "JPEG\nSıkıştırma",
        "oct_vitreous_shadow": "OCT Vitreus\nGölgelenme",
    }
    for r, (cname, specs) in enumerate(CORRUPTION_SPECS.items()):
        axes[r, 0].imshow(orig, cmap="gray")
        axes[r, 0].set_ylabel(names_tr[cname], fontsize=9.5, fontweight="bold")
        if r == 0:
            axes[r, 0].set_title("Temiz (S0)", fontsize=9.5, fontweight="bold")
        axes[r, 0].set_xticks([])
        axes[r, 0].set_yticks([])
        for c, sp in enumerate(specs, 1):
            cor = apply_corruption(orig, cname, sp, seed=42)
            axes[r, c].imshow(cor, cmap="gray")
            axes[r, c].set_title(sp["label"], fontsize=8.5)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    fig.suptitle(
        f"Zorlayıcı Görev 1 — Eğitimde Görülmemiş 4 OCT Bozulması × 3 Şiddet Örneği ({sample_row['class']})",
        fontsize=11.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_corruption_curves(results: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=300, sharey=True)
    titles = {
        "speckle_noise": "Çarpımsal Benek (Speckle)",
        "gaussian_blur": "Gaussian Bulanıklık",
        "jpeg_compression": "JPEG Sıkıştırma",
        "oct_vitreous_shadow": "OCT Vitreus Gölgelenme",
    }
    styles = [("#1f77b4", "-o"), ("#d62728", "--s"), ("#2ca02c", "-.^")]
    for ax, (cname, title) in zip(axes, titles.items()):
        for (mlabel, mdata), (col, st) in zip(results.items(), styles):
            xs = [0, 1, 2, 3]
            ys = [mdata["clean_macro_f1"]] + [mdata["corruptions"][cname][f"S{i}"]["macro_f1"] for i in [1, 2, 3]]
            ax.plot(xs, ys, st, color=col, linewidth=2.0, markersize=6, label=mlabel)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["Temiz", "S1", "S2", "S3"])
        ax.set_ylim(0.2, 1.02)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Bozulma Şiddeti")
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Test Macro-F1")
    axes[0].legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_selective_prediction(sel_results: Dict[str, Any], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=300)
    styles = [("#1f77b4", "-"), ("#d62728", "--"), ("#2ca02c", "-.")]
    for (mlabel, sdata), (col, ls) in zip(sel_results.items(), styles):
        rc = sdata["risk_coverage_calibrated"]
        ax.plot(
            np.array(rc["coverages"]) * 100.0,
            np.array(rc["risks"]) * 100.0,
            linestyle=ls,
            color=col,
            linewidth=2.2,
            label=f"{mlabel} (AURC={rc['aurc']:.4f}, %80 Err={rc['error_at_80pct']*100:.2f}%)",
        )
    ax.axvline(80, color="gray", linestyle=":", linewidth=1.2)
    ax.axvline(90, color="gray", linestyle=":", linewidth=1.2)
    ax.set_xlim(20, 100)
    ax.set_xlabel("Kapsama Oranı (Coverage, %)", fontsize=10)
    ax.set_ylabel("Seçici Hata Oranı (Selective Risk, %)", fontsize=10)
    ax.set_title("Zorlayıcı Görev 2 — Kalibre Edilmiş Seçici Tahmin (Risk–Coverage Eğrisi, Test)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 8: Two Pre-Registered Challenging Tasks on Test Set.")
    parser.add_argument("--original-ckpt", type=str, required=True)
    parser.add_argument("--best-transfer-ckpt", type=str, required=True)
    parser.add_argument("--original-val-npz", type=str, required=True)
    parser.add_argument("--best-transfer-val-npz", type=str, required=True)
    parser.add_argument("--test-csv", type=str, default="splits/test.csv")
    parser.add_argument("--out-dir", type=str, default="outputs/challenging_tasks")
    parser.add_argument("--fig-dir", type=str, default="outputs/figures")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_df = pd.read_csv(args.test_csv, dtype={"patient_id": str})

    # Visual severity grid figure
    plot_corruption_examples(test_df, fig_dir / "fig12_oct_corruption_examples.png")

    models_spec = [
        ("Özgün (RetinaLayer-Net v2)", Path(args.original_ckpt), Path(args.original_val_npz)),
        ("En İyi Transfer", Path(args.best_transfer_ckpt), Path(args.best_transfer_val_npz)),
    ]

    corruption_summary: Dict[str, Any] = {}
    selective_summary: Dict[str, Any] = {}

    for display_name, ckpt_path, val_npz_path in models_spec:
        model, mean, std, input_size, raw_label = load_checkpoint_model(ckpt_path, device)
        tf = build_transforms(input_size, mean, std, is_train=False)
        full_name = f"{display_name} [{raw_label}]"
        print(f"\n=== [Stage 8] Evaluating {full_name} ===", flush=True)

        # Clean test inference
        clean_ds = CorruptedOCTDataset(test_df, transform=tf, corruption_name=None)
        clean_loader = DataLoader(clean_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        clean_logits, y_test = predict_logits(model, clean_loader, device)
        clean_probs = softmax_np(clean_logits)
        clean_m = compute_classification_metrics(y_test, clean_probs.argmax(axis=1), clean_probs)

        # Task 1: 4 unseen corruptions x 3 severities
        cor_dict: Dict[str, Any] = {}
        for cname, specs in CORRUPTION_SPECS.items():
            cor_dict[cname] = {}
            for sp in specs:
                cds = CorruptedOCTDataset(test_df, transform=tf, corruption_name=cname, params=sp, seed=42)
                cloader = DataLoader(cds, batch_size=args.batch_size, shuffle=False, num_workers=0)
                logits_c, _ = predict_logits(model, cloader, device)
                probs_c = softmax_np(logits_c)
                cm = compute_classification_metrics(y_test, probs_c.argmax(axis=1), probs_c)
                cor_dict[cname][f"S{sp['level']}"] = {
                    "params": sp,
                    "macro_f1": cm["macro_f1"],
                    "accuracy": cm["accuracy"],
                    "drusen_f1": cm["per_class"]["DRUSEN"]["f1"],
                }
                print(f"  {cname:20s} S{sp['level']} -> Macro-F1={cm['macro_f1']:.4f} (clean={clean_m['macro_f1']:.4f})", flush=True)

        corruption_summary[full_name] = {
            "clean_macro_f1": clean_m["macro_f1"],
            "clean_accuracy": clean_m["accuracy"],
            "corruptions": cor_dict,
        }

        # Task 2: Temperature Scaling (strictly on val!) + Selective Prediction on test
        val_z = np.load(val_npz_path)
        val_logits, val_y = val_z["logits"], val_z["y_true"]
        temp = fit_temperature(val_logits, val_y)
        cal_probs = softmax_np(clean_logits / temp)

        ece_before, brier_before, _ = compute_ece_and_brier(y_test, clean_probs, n_bins=15)
        ece_after, brier_after, _ = compute_ece_and_brier(y_test, cal_probs, n_bins=15)
        rc_before = compute_risk_coverage(y_test, clean_probs)
        rc_after = compute_risk_coverage(y_test, cal_probs)

        # Validation-chosen threshold targeting <= 2% selective error on val_non512
        val_non = ~val_z["is_512x512"].astype(bool)
        val_cal_probs = softmax_np(val_logits[val_non] / temp)
        val_conf = val_cal_probs.max(axis=1)
        val_err = (val_cal_probs.argmax(axis=1) != val_y[val_non]).astype(float)
        chosen_thr = 0.5
        for thr in np.linspace(0.50, 0.99, 50):
            keep = val_conf >= thr
            if keep.sum() >= 50 and val_err[keep].mean() <= 0.02:
                chosen_thr = float(thr)
                break
        te_keep = cal_probs.max(axis=1) >= chosen_thr
        te_cov_at_thr = float(te_keep.mean())
        te_err_at_thr = float((cal_probs.argmax(axis=1)[te_keep] != y_test[te_keep]).mean()) if te_keep.any() else 0.0

        selective_summary[full_name] = {
            "temperature_val": round(temp, 4),
            "ece_before": round(ece_before, 4),
            "ece_after": round(ece_after, 4),
            "brier_before": round(brier_before, 4),
            "brier_after": round(brier_after, 4),
            "risk_coverage_uncalibrated": rc_before,
            "risk_coverage_calibrated": rc_after,
            "val_selected_threshold_2pct_risk": round(chosen_thr, 3),
            "test_coverage_at_val_thr": round(te_cov_at_thr, 4),
            "test_error_at_val_thr": round(te_err_at_thr, 4),
        }
        print(
            f"  [Selective] T={temp:.3f} | ECE {ece_before:.4f}->{ece_after:.4f} | "
            f"AURC={rc_after['aurc']:.5f} | Err@90%={rc_after['error_at_90pct']*100:.2f}% | "
            f"Err@80%={rc_after['error_at_80pct']*100:.2f}% | ValThr={chosen_thr:.2f} -> Cov={te_cov_at_thr*100:.1f}%, Err={te_err_at_thr*100:.2f}%",
            flush=True,
        )

    plot_corruption_curves(corruption_summary, fig_dir / "fig13_corruption_robustness.png")
    plot_selective_prediction(selective_summary, fig_dir / "fig14_selective_prediction.png")

    with open(out_dir / "challenging_tasks_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "corruption_specs": CORRUPTION_SPECS,
                "task1_corruption_robustness": corruption_summary,
                "task2_selective_prediction": selective_summary,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\n[Stage 8] Complete! Saved figures and JSON to {out_dir}")


if __name__ == "__main__":
    main()
