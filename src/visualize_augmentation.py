"""
Stage 2: Visualize OCT-Specific Preprocessing & Clinically Valid Data Augmentation
Generates publication-ready (>=300 dpi) before/after figure required by project spec (p.13).

Clinically justified augmentations for Retina OCT:
- ALLOWED: Horizontal flip (left/right eye symmetry), mild rotation (+-10 deg with black border
  fill), mild scale/translation (+-5%), mild brightness/contrast jitter (+-15%), mild Gaussian
  speckle-like noise (scanner SNR variation).
- FORBIDDEN: Vertical flip (destroys strict anatomical top-to-bottom retinal layer order:
  Vitreous -> RNFL -> ... -> RPE -> Choroid), hue/color jitter (grayscale OCT modality).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASS_ORDER = ["CNV", "DME", "DRUSEN", "NORMAL"]


def apply_oct_aug(img: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Apply deterministic clinically valid OCT augmentations (224x224 preview)."""
    img_r = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
    h, w = img_r.shape

    if mode == "hflip":
        return cv2.flip(img_r, 1)

    if mode == "rotate_scale":
        angle = float(rng.uniform(-10.0, 10.0))
        scale = float(rng.uniform(0.94, 1.06))
        tx = float(rng.uniform(-0.04 * w, 0.04 * w))
        ty = float(rng.uniform(-0.04 * h, 0.04 * h))
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        return cv2.warpAffine(img_r, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    if mode == "contrast_noise":
        alpha = float(rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-12.0, 12.0))
        out = img_r.astype(np.float32) * alpha + beta
        noise = rng.normal(0.0, 7.0, size=out.shape).astype(np.float32)
        return np.clip(out + noise, 0, 255).astype(np.uint8)

    if mode == "combined":
        out = cv2.flip(img_r, 1) if rng.random() < 0.5 else img_r.copy()
        out = apply_oct_aug(out, "rotate_scale", rng)
        out = apply_oct_aug(out, "contrast_noise", rng)
        return out

    return img_r


def main() -> None:
    train_df = pd.read_csv("splits/train.csv", dtype={"patient_id": str})
    out_path = Path("outputs/figures/fig04_preprocessing_and_augmentation.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    cols = [
        ("original", "Ham Görüntü\n(Orijinal Boyut)"),
        ("hflip", "Yatay Çevirme\n(Sol/Sağ Göz Simetrisi)"),
        ("rotate_scale", "Hafif Döndürme/Ölçek\n(±10°, Siyah Dolgu)"),
        ("contrast_noise", "Kontrast + Benek Gürültüsü\n(Cihaz SNR Değişimi)"),
        ("combined", "Birleşik Eğitim Artırması\n(224×224 Giriş)"),
    ]

    fig, axes = plt.subplots(4, len(cols), figsize=(14, 10.5), dpi=300)

    for row_idx, cls in enumerate(CLASS_ORDER):
        # Choose a clean representative sample (low white border) from train split
        sub = train_df[(train_df["class"] == cls) & (train_df["white_frac"] < 0.05)]
        sample = sub.iloc[10] if len(sub) > 10 else sub.iloc[0]
        img = cv2.imread(sample["path"], cv2.IMREAD_GRAYSCALE)

        for col_idx, (mode, col_title) in enumerate(cols):
            ax = axes[row_idx, col_idx]
            shown = img if mode == "original" else apply_oct_aug(img, mode, rng)
            ax.imshow(shown, cmap="gray", vmin=0, vmax=255)
            if row_idx == 0:
                ax.set_title(col_title, fontsize=9.5, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(f"{cls}\n({sample['width']}×{sample['height']})", fontsize=9.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Aşama 2 — Retina OCT İçin Tıbben Geçerli Veri Artırma Öncesi ve Sonrası Örnekler (Yalnızca Eğitim Kümesi)",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved augmentation figure to {out_path.resolve()}")


if __name__ == "__main__":
    main()
