"""
Quick Visual Check for Wide-Format OCT Images (768x496, 1024x496, 1536x496)
Verifies whether any wide-format Heidelberg Spectralis scans contain a side-by-side
IR/fundus panel next to the OCT B-scan.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

CLASS_ORDER = ["CNV", "DME", "DRUSEN", "NORMAL"]


def main() -> None:
    df = pd.read_csv("splits/train.csv", dtype={"patient_id": str})
    df["res"] = df["width"].astype(str) + "x" + df["height"].astype(str)
    out_path = Path("outputs/figures/fig06_wide_format_check.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 4 rows (classes) x 4 cols: 2 samples of 768x496, 2 samples of 1536x496
    fig, axes = plt.subplots(4, 4, figsize=(15, 9.5), dpi=300)
    col_specs = [("768x496", 0), ("768x496", 5), ("1536x496", 0), ("1536x496", 5)]

    for r, cls in enumerate(CLASS_ORDER):
        for c, (res_str, pick_idx) in enumerate(col_specs):
            sub = df[(df["class"] == cls) & (df["res"] == res_str)]
            ax = axes[r, c]
            if len(sub) > pick_idx:
                row = sub.iloc[pick_idx]
                img = cv2.imread(row["path"], cv2.IMREAD_GRAYSCALE)
                ax.imshow(img, cmap="gray")
                ax.set_title(f"{cls} | {res_str} (p={row['patient_id']})", fontsize=8.5)
            else:
                ax.text(0.5, 0.5, "Yok", ha="center", va="center")
            ax.axis("off")

    fig.suptitle(
        "Geniş Formatlı OCT Görüntüleri Görsel Kontrolü (768×496 ve 1536×496 — IR/Fundus Paneli Kontrolü)",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved wide-format check figure to {out_path.resolve()}")


if __name__ == "__main__":
    main()
