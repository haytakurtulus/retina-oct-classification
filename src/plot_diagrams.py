"""
Generate Mandatory 300 dpi Scientific Diagrams:
1. `outputs/figures/fig00_project_workflow.png` — End-to-End Project Pipeline Flowchart.
2. `outputs/figures/fig00b_retinalayer_cdann_arch.png` — RetinaLayer-CDANN Architecture Block Diagram
   showing exact layer types, tensor shapes, connections, and verified parameter counts.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def draw_box(ax, x, y, w, h, text, fc="#e8f1fa", ec="#1f4e79", lw=1.6, fontsize=8.5, bold_first=True, ls="-"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
    )
    ax.add_patch(box)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(x + w / 2, y + h * 0.72, lines[0], ha="center", va="center", fontsize=fontsize + 0.5, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h * 0.32, "\n".join(lines[1:]), ha="center", va="center", fontsize=fontsize - 0.5, color="#222222")
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight="bold" if bold_first else "normal", color="#111111")


def draw_arrow(ax, x0, y0, x1, y1, color="#333333", ls="-", lw=1.5, label=None, lx=None, ly=None):
    ax.annotate(
        "",
        xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color=color, lw=lw, linestyle=ls),
    )
    if label:
        mx = lx if lx is not None else (x0 + x1) / 2
        my = ly if ly is not None else (y0 + y1) / 2
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.5, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))


def make_workflow_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.5, 6.2), dpi=300)
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(7.25, 5.88, "VS02 Kermany Retina OCT — Uçtan Uca Deneysel Çalışma Akışı", ha="center", va="center", fontsize=13, fontweight="bold", color="#111111")

    # Row 1 (Stages 1 -> 4)
    y1 = 3.7
    h = 1.65
    w = 2.45
    draw_box(ax, 0.3, y1, w, h, "1. Veri Denetimi\n84.484 OCT | 0 bozuk\n566 ortak hasta & %59.5 MD5\n118 çelişkili etiket, 512×512 kısayol", fc="#e3f2fd", ec="#1565c0")
    draw_box(ax, 3.15, y1, w, h, "2. Sızıntısız Bölme & Artırma\nTemiz havuz: 50.620 (4.021 hasta)\nUnion-Find (hasta + pHash≤2)\nTrain 43.010 | Val 7.610 | Test 1.000", fc="#e8f5e9", ec="#2e7d32")
    draw_box(ax, 6.0, y1, w, h, "3. Başlangıç & Kısayol\nMeta-öznitelik kısayol testi\nHOG + Linear SVM (43k tam)\nDengeli vs Dengesiz (+12.1p)", fc="#fff8e1", ec="#ef6c00")
    draw_box(ax, 8.85, y1, w, h, "4. 10 Temel Sinir Ağı\n2 Sıfırdan + 7 Transfer + 1 Swin\nAMP fp16 | 2 aşamalı FT\nSeçim: val_non512 BalMacroF1", fc="#f3e5f5", ec="#6a1b9a")
    draw_box(ax, 11.7, y1, w, h, "5. Optuna Optimizasyon\nEn iyi 3 + Özgün (4 × 20 deneme)\n%25 hasta-gruplu alt küme\nMedianPruner | Tam train eğitimi", fc="#fce4ec", ec="#ad1457")

    for x0 in [2.75, 5.6, 8.45, 11.3]:
        draw_arrow(ax, x0, y1 + h / 2, x0 + 0.4, y1 + h / 2)

    # Connector from Stage 5 down to Stage 6
    draw_arrow(ax, 12.92, y1, 12.92, 2.75)

    # Row 2 (Stages 6 -> 9 right-to-left or left-to-right cleanly)
    y2 = 0.85
    draw_box(ax, 11.0, y2, 3.15, 1.85, "6. Özgün & Hibrit Model\nRetinaLayer-Net (v0→v3)\nMS-FPF + RLSA (Final v2)\n3-Tohum Ablasyon + 3-Aile Hibrit", fc="#fff3e0", ec="#d84315", lw=2.0)
    draw_box(ax, 7.35, y2, 3.15, 1.85, "7. Tek Seferlik Test & İstatistik\nResmî Test (n=1.000 & n=994)\n1000 Bootstrap %95 GA, McNemar\nTemp. Scaling (ECE/Brier), Gecikme", fc="#e0f2f1", ec="#00695c", lw=2.0)
    draw_box(ax, 3.7, y2, 3.15, 1.85, "8. XAI & 2 Zorlayıcı Görev\nGrad-CAM + Integrated Gradients\nRastgeleleştirme + Silme Eğrisi\n4 OCT Bozulma × 3 + Seçici Tahmin", fc="#ede7f6", ec="#4527a0")
    draw_box(ax, 0.3, y2, 2.9, 1.85, "9. Teslim & Raporlama\nCPU predict.py (tek görüntü)\nresults.csv + 300 dpi şekiller\n15–25s Bilimsel .docx Makale", fc="#eceff1", ec="#37474f")

    draw_arrow(ax, 11.0, y2 + 0.92, 10.5, y2 + 0.92)
    draw_arrow(ax, 7.35, y2 + 0.92, 6.85, y2 + 0.92)
    draw_arrow(ax, 3.7, y2 + 0.92, 3.2, y2 + 0.92)

    # Strict Test Isolation Banner
    ax.text(
        7.25, 0.28,
        "SIZINTI YASAĞI: Aşama 1–6 boyunca resmî Test kümesine (n=1.000) HİÇ dokunulmaz; tüm seçimler yalnızca val_non512 ile yapılır.",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.35", fc="#ffebee", ec="#c62828", lw=1.2),
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_architecture_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(15.0, 7.6), dpi=300)
    ax.set_xlim(0, 15.0)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    ax.text(
        7.5, 7.25,
        "Özgün Mimari Blok Şeması: RetinaLayer-Net (v2 Final | ConvNeXt-Tiny Omurga | Çıkarım: 28.912.230 Parametre)",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#111111",
    )

    # Input
    draw_box(ax, 0.25, 3.2, 1.75, 1.35, "OCT Giriş\n3×224×224\n(Gri→3 kanal\nImageNet norm.)", fc="#e3f2fd", ec="#1565c0")

    # Backbone Stages
    draw_box(ax, 2.4, 3.05, 2.25, 1.65, "ConvNeXt-Tiny Omurga\nStage 0–1 (Dondurulmuş)\nStage 2–3 (Fine-Tune)\n27.82M param", fc="#f3e5f5", ec="#6a1b9a")
    draw_arrow(ax, 2.0, 3.88, 2.4, 3.88)

    # Upper branch: Mid-scale (Stage 2: 384x14x14)
    draw_box(ax, 5.25, 4.75, 1.95, 1.2, "1×1 Projeksiyon\n(Orta Ölçek)\n384→256 | 14×14\n98.8K param", fc="#e8f5e9", ec="#2e7d32")
    draw_box(ax, 7.6, 4.75, 2.25, 1.2, "RLSA (Bileşen 2)\n1×7 Yatay + 7×1 Dikey\n+ Satır Dikkat Kapısı\n256×14×14 | 201K param", fc="#fff3e0", ec="#e65100", lw=1.9)
    draw_box(ax, 10.25, 4.75, 1.75, 1.2, "Kapılı Odak-Tepe\nHavuzlama (MS-FPF)\nα·GMP + (1−α)·GAP\n(B, 256) | 131K", fc="#e1f5fe", ec="#0277bd", lw=1.9)

    # Lower branch: Deep-scale (Stage 3: 768x7x7)
    draw_box(ax, 5.25, 2.15, 1.95, 1.2, "1×1 Projeksiyon\n(Derin Ölçek)\n768→256 | 7×7\n197.1K param", fc="#e8f5e9", ec="#2e7d32")
    draw_box(ax, 7.6, 2.15, 2.25, 1.2, "RLSA (Bileşen 2)\n1×7 Yatay + 7×1 Dikey\n+ Satır Dikkat Kapısı\n256×7×7 | 201K param", fc="#fff3e0", ec="#e65100", lw=1.9)
    draw_box(ax, 10.25, 2.15, 1.75, 1.2, "Kapılı Odak-Tepe\nHavuzlama (MS-FPF)\nα·GMP + (1−α)·GAP\n(B, 256) | 131K", fc="#e1f5fe", ec="#0277bd", lw=1.9)

    # Arrows from backbone to mid/deep branches
    draw_arrow(ax, 4.65, 4.3, 5.25, 5.35, label="384×14×14", lx=4.72, ly=5.15)
    draw_arrow(ax, 4.65, 3.45, 5.25, 2.75, label="768×7×7", lx=4.72, ly=2.85)
    draw_arrow(ax, 7.2, 5.35, 7.6, 5.35)
    draw_arrow(ax, 9.85, 5.35, 10.25, 5.35)
    draw_arrow(ax, 7.2, 2.75, 7.6, 2.75)
    draw_arrow(ax, 9.85, 2.75, 10.25, 2.75)

    # Fusion node
    draw_box(ax, 12.45, 3.35, 2.3, 1.4, "Çok Ölçekli Füzyon\nConcat(512) → Linear(256)\nLayerNorm + SiLU\n131.8K param", fc="#e8eaf6", ec="#283593", lw=1.9)
    draw_arrow(ax, 12.0, 5.35, 12.45, 4.35)
    draw_arrow(ax, 12.0, 2.75, 12.45, 3.75)

    # Primary Classifier Head (Top right)
    draw_box(ax, 12.45, 5.35, 2.3, 1.25, "Hastalık Sınıflandırıcı\nDropout(0.10) → Linear(4)\nCNV | DME | DRUSEN | NORM\n1.0K param", fc="#e0f2f1", ec="#00695c", lw=2.0)
    draw_arrow(ax, 13.6, 4.75, 13.6, 5.35, label="e ∈ R^256", lx=14.22, ly=5.05)

    # Training-Only CDANN Branch (Bottom right, dashed border!)
    draw_box(ax, 6.2, 0.35, 3.1, 1.2, "GRL (Deneysel v3 — CDANN)\nİleri: I(e) | Geri: −λ(p)·∇\nλ(p) = λ_max·(2/(1+e^-10p)−1)\nVal ablasyonu sonrası v2'de kapalı", fc="#ffebee", ec="#c62828", lw=1.8, ls="--")
    draw_box(ax, 9.85, 0.35, 4.9, 1.2, "Sınıf-Koşullu İkili Alan Başlıkları (512×512 vs Diğer)\nHead_DME (256→64→1) + Head_NORMAL (256→64→1)\nSınıf Ağırlıklı BCE | 33.0K param (Çıkarımda 0 param / 0 ms)", fc="#ffebee", ec="#c62828", lw=1.8, ls="--")

    draw_arrow(ax, 13.6, 3.35, 13.6, 1.8, color="#c62828", ls="--")
    ax.plot([13.6, 7.75], [1.8, 1.8], color="#c62828", linestyle="--", linewidth=1.5)
    draw_arrow(ax, 7.75, 1.8, 7.75, 1.55, color="#c62828", ls="--")
    draw_arrow(ax, 9.3, 0.95, 9.85, 0.95, color="#c62828", ls="--")

    # Legend / summary note bottom-left
    ax.text(
        0.3, 0.95,
        "Özgün Bileşen Özeti (+3.2% ek çıkarım parametresi):\n"
        "• Bileşen 1 (MS-FPF): Orta (14×14) + Derin (7×7) kapılı Avg+Max odak-tepe havuzlama\n"
        "• Bileşen 2 (RLSA): Yatay (1×7) + Dikey (7×1) şerit konvolüsyon + satır dikkat kapısı\n"
        "• Bileşen 3 (Deneysel v3 CDANN): Yalnızca eğitimde aktif GRL; format probe sonrası v2'de devre dışı",
        ha="left", va="center", fontsize=8.3, color="#222222",
        bbox=dict(boxstyle="round,pad=0.4", fc="#fafafa", ec="#999999", lw=1.0),
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_workflow_diagram(fig_dir / "fig00_project_workflow.png")
    make_architecture_diagram(fig_dir / "fig00b_retinalayer_cdann_arch.png")
    print("Generated 300 dpi workflow and RetinaLayer-CDANN architecture diagrams!")


if __name__ == "__main__":
    main()
