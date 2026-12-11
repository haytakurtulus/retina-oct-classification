"""Generate 2x2 Learning Curves figure comparing best transfer model and original model.

Shows Train/Val Loss and Train/Val Accuracy on a shared epoch x-axis (1..15) for BOTH:
- Best Pretrained Transfer Model: tuned_convnext_tiny_seed42
- Finalized Original Model:       RetinaLayer-Net v2 (orig_convnext_tiny_v2_msfpf_rlsa_seed42)

Explicitly annotates Phase 1->2 transition (epoch 3->4), Best Epoch (by smoothed val_non512),
and Early Stopping point on every panel.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    specs = [
        ("En İyi Hazır Model: ConvNeXt-Tiny (Tuned, seed 42)", "tuned_convnext_tiny_seed42"),
        ("Özgün Model: RetinaLayer-Net v2 (seed 42)", "orig_convnext_tiny_v2_msfpf_rlsa_seed42"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), dpi=300, sharex=True)

    for row_i, (title, rid) in enumerate(specs):
        hist = pd.read_csv(ROOT / "outputs/metrics" / rid / "history.csv")
        summ = json.loads((ROOT / "outputs/metrics" / rid / "val_summary.json").read_text(encoding="utf-8"))
        best_ep = int(summ["best_epoch"])
        last_ep = int(hist["epoch"].max())
        eps = hist["epoch"].to_numpy()

        # Left column: Loss
        ax_l = axes[row_i, 0]
        ax_l.plot(eps, hist["train_loss"], "-o", color="#1f77b4", lw=2.0, ms=4.5, label="Eğitim Kaybı (Train Loss)")
        ax_l.plot(eps, hist["val_loss"], "-s", color="#d62728", lw=2.0, ms=4.5, label="Doğrulama Kaybı (Val Loss)")
        ax_l.axvline(3.5, color="#7f8c8d", ls=":", lw=1.2, label="Faz 1→2 (Üst Blok Açma)")
        ax_l.axvline(best_ep, color="#1e8449", ls="--", lw=1.6, label=f"En İyi Epoch ({best_ep})")
        if last_ep < 15:
            ax_l.axvline(last_ep, color="#8e44ad", ls="-.", lw=1.5, label=f"Erken Durdurma (Ep {last_ep})")
        ax_l.set_title(f"{title} — Kayıp (Loss)", fontsize=9.8, fontweight="bold")
        ax_l.set_ylabel("Kayıp (Weighted CE)", fontsize=9.0)
        ax_l.set_xlim(0.6, 15.4)
        ax_l.set_xticks(range(1, 16))
        ax_l.grid(True, ls="--", alpha=0.35)
        ax_l.legend(fontsize=7.6, loc="upper right", framealpha=0.92)

        # Right column: Accuracy + val_non512 BalMacroF1
        ax_a = axes[row_i, 1]
        ax_a.plot(eps, hist["train_acc"], "-o", color="#1f77b4", lw=2.0, ms=4.5, label="Eğitim Doğruluğu (Train Acc)")
        ax_a.plot(eps, hist["val_all_acc"], "-s", color="#d62728", lw=2.0, ms=4.5, label="Doğrulama Doğruluğu (Val Acc)")
        ax_a.plot(eps, hist["val_non512_bal_macro_f1"], "--^", color="#2e7d32", lw=1.7, ms=4.2, label="val_non512 Bal. Macro-F1")
        ax_a.axvline(3.5, color="#7f8c8d", ls=":", lw=1.2)
        ax_a.axvline(best_ep, color="#1e8449", ls="--", lw=1.6, label=f"En İyi Epoch ({best_ep})")
        if last_ep < 15:
            ax_a.axvline(last_ep, color="#8e44ad", ls="-.", lw=1.5, label=f"Erken Durdurma (Ep {last_ep})")
        ax_a.set_title(f"{title} — Doğruluk ve val_non512 F1", fontsize=9.8, fontweight="bold")
        ax_a.set_ylabel("Skor (0–1)", fontsize=9.0)
        ax_a.set_ylim(0.55, 1.01)
        ax_a.set_xlim(0.6, 15.4)
        ax_a.set_xticks(range(1, 16))
        ax_a.grid(True, ls="--", alpha=0.35)
        ax_a.legend(fontsize=7.6, loc="lower right", framealpha=0.92)

    axes[1, 0].set_xlabel("Epoch (Ortak 15-Epoch Bütçe Ekseni)", fontsize=9.2)
    axes[1, 1].set_xlabel("Epoch (Ortak 15-Epoch Bütçe Ekseni)", fontsize=9.2)
    plt.tight_layout()
    out = ROOT / "outputs/figures/fig07b_learning_curves_final.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
