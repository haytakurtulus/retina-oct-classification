"""CPU-only XAI Audit:

1. Quantifies Grad-CAM and Integrated Gradients heatmap mass falling on:
   - White padding pixels (intensity >= 250)
   - Outer 10% border frame (22 px margin on 224x224)
   - Central 80% retinal interior
   across the 21 explained test images for RetinaLayer-Net (v2, seed 42) and tuned_convnext_tiny (seed 42).
2. Builds a 100% genuine 10-error qualitative table & clean fig16_xai_error_analysis_10.png:
   - All 7 misclassified test images of RetinaLayer-Net (v2, seed 42)
   - Plus 3 diverse CNV/DME/DRUSEN misclassified val_non512 images of RetinaLayer-Net (v2, seed 42).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from challenging_tasks import load_checkpoint_model
from dataset import build_transforms
from metrics_utils import CLASS_ORDER, CLASS_TO_IDX
from xai_analysis import compute_ig_map, get_gradcam_target_layer, overlay_heatmap


def heatmap_region_stats(hm: np.ndarray, gray_224: np.ndarray) -> dict:
    h = np.clip(hm.astype(np.float64), 0.0, None)
    total = float(h.sum()) + 1e-12
    H, W = h.shape
    m = int(round(0.10 * H))
    border_mask = np.ones((H, W), dtype=bool)
    border_mask[m : H - m, m : W - m] = False
    white_mask = gray_224 >= 250
    # Center of mass y-fraction (0=top vitreous, 0.5=mid retina, 1=bottom choroid)
    ys = np.arange(H, dtype=np.float64)[:, None]
    cy_frac = float((h * ys).sum() / total / H)
    return {
        "border10_mass_pct": round(100.0 * float(h[border_mask].sum()) / total, 2),
        "interior80_mass_pct": round(100.0 * float(h[~border_mask].sum()) / total, 2),
        "white_pad_mass_pct": round(100.0 * float(h[white_mask].sum()) / total, 2),
        "white_pad_area_pct": round(100.0 * float(white_mask.mean()), 2),
        "y_center_frac": round(cy_frac, 3),
    }


def main() -> None:
    # Run strictly on CPU so we never compete with GPU training!
    device = torch.device("cpu")
    orig_ckpt = ROOT / "outputs/checkpoints/orig_convnext_tiny_v2_msfpf_rlsa_seed42/best_model.pt"
    tr_ckpt = ROOT / "outputs/checkpoints/tuned_convnext_tiny_seed42/best_model.pt"
    orig_model, m_o, s_o, sz_o, _ = load_checkpoint_model(orig_ckpt, device)
    tr_model, m_t, s_t, sz_t, _ = load_checkpoint_model(tr_ckpt, device)
    tf_o = build_transforms(sz_o, m_o, s_o, is_train=False)
    tf_t = build_transforms(sz_t, m_t, s_t, is_train=False)

    cam_o = GradCAM(model=orig_model, target_layers=get_gradcam_target_layer(orig_model))
    cam_t = GradCAM(model=tr_model, target_layers=get_gradcam_target_layer(tr_model))

    test_df = pd.read_csv(ROOT / "splits/test.csv", dtype={"patient_id": str})
    xai_old = json.loads((ROOT / "outputs/xai/xai_summary.json").read_text(encoding="utf-8"))

    # 1. Border & white-padding mass across all 21 explained test examples
    gcam_o_stats, ig_o_stats, gcam_t_stats = [], [], []
    for rec in xai_old["explained_examples"]:
        row = test_df.loc[int(rec["idx"])]
        g = cv2.imread(str(ROOT / row["path"]), cv2.IMREAD_GRAYSCALE)
        g224 = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
        xo = tf_o(image=rgb)["image"].unsqueeze(0)
        xt = tf_t(image=rgb)["image"].unsqueeze(0)
        pred_o = CLASS_TO_IDX[rec["orig_pred"]]
        pred_t = CLASS_TO_IDX[rec["tr_pred"]]

        hm_o = cam_o(input_tensor=xo, targets=[ClassifierOutputTarget(pred_o)])[0]
        hm_ig = compute_ig_map(orig_model, xo.clone().requires_grad_(True), pred_o, n_steps=16)
        hm_t = cam_t(input_tensor=xt, targets=[ClassifierOutputTarget(pred_t)])[0]
        gcam_o_stats.append(heatmap_region_stats(hm_o, g224))
        ig_o_stats.append(heatmap_region_stats(hm_ig, g224))
        gcam_t_stats.append(heatmap_region_stats(hm_t, g224))

    def agg(lst):
        return {k: round(float(np.mean([d[k] for d in lst])), 2) for k in lst[0]}

    border_summary = {
        "n_test_images": len(gcam_o_stats),
        "orig_v2_gradcam_mean": agg(gcam_o_stats),
        "orig_v2_integrated_gradients_mean": agg(ig_o_stats),
        "tuned_convnext_gradcam_mean": agg(gcam_t_stats),
        "uniform_baseline_border10_area_pct": 36.0,  # 1 - 0.8*0.8 = 36% area
    }

    # 2. Build 100% genuine 10-error list: all 7 test errors of v2 + 3 val_non512 errors of v2
    z_te = np.load(ROOT / "outputs/metrics/orig_convnext_tiny_v2_msfpf_rlsa_seed42/test_outputs.npz")
    te_preds = z_te["probs"].argmax(1)
    te_confs = z_te["probs"].max(1)
    te_err_idxs = np.where(te_preds != z_te["y_true"])[0].tolist()

    val_df = pd.read_csv(ROOT / "splits/val.csv", dtype={"patient_id": str})
    z_va = np.load(ROOT / "outputs/metrics/orig_convnext_tiny_v2_msfpf_rlsa_seed42/val_outputs.npz")
    va_preds = z_va["probs"].argmax(1)
    va_confs = z_va["probs"].max(1)
    non512 = ~((val_df["width"] == 512) & (val_df["height"] == 512)).to_numpy()

    # Pick 3 diverse val_non512 errors (1 CNV->DRUSEN, 1 DME->CNV, 1 DRUSEN->CNV, distinct patients)
    va_picks = []
    used_pids = set()
    for true_c, pred_c in [(0, 2), (1, 0), (2, 0)]:
        cand = np.where(non512 & (z_va["y_true"] == true_c) & (va_preds == pred_c))[0]
        # pick moderate-to-high confidence error for informative qualitative analysis
        cand = sorted(cand, key=lambda i: float(va_confs[i]), reverse=True)
        for ci in cand:
            pid = str(val_df.loc[int(ci), "patient_id"])
            if pid not in used_pids:
                va_picks.append(int(ci))
                used_pids.add(pid)
                break

    error_entries = []
    fig_items = []
    for idx in te_err_idxs:
        row = test_df.loc[idx]
        error_entries.append(("Test", row["path"], row["class"], CLASS_ORDER[int(te_preds[idx])], float(te_confs[idx])))
    for idx in va_picks[: max(0, 10 - len(error_entries))]:
        row = val_df.loc[idx]
        error_entries.append(("Val", row["path"], row["class"], CLASS_ORDER[int(va_preds[idx])], float(va_confs[idx])))

    detailed_10 = []
    for split_tag, rel_p, t_cls, p_cls, conf in error_entries[:10]:
        g = cv2.imread(str(ROOT / rel_p), cv2.IMREAD_GRAYSCALE)
        g224 = cv2.resize(g, (224, 224), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
        xo = tf_o(image=rgb)["image"].unsqueeze(0)
        hm_o = cam_o(input_tensor=xo, targets=[ClassifierOutputTarget(CLASS_TO_IDX[p_cls])])[0]
        hm_ig = compute_ig_map(orig_model, xo.clone().requires_grad_(True), CLASS_TO_IDX[p_cls], n_steps=16)
        st_g = heatmap_region_stats(hm_o, g224)
        st_i = heatmap_region_stats(hm_ig, g224)
        fig_items.append((split_tag, Path(rel_p).name, t_cls, p_cls, conf, g224, hm_o))
        detailed_10.append({
            "split": split_tag,
            "filename": Path(rel_p).name,
            "true_class": t_cls,
            "pred_class": p_cls,
            "confidence": round(conf, 4),
            "gradcam_border10_pct": st_g["border10_mass_pct"],
            "gradcam_white_pad_pct": st_g["white_pad_mass_pct"],
            "ig_border10_pct": st_i["border10_mass_pct"],
            "ig_y_center": st_i["y_center_frac"],
        })

    # Re-render clean, zero-overlap fig16_xai_error_analysis_10.png (ALL 10 genuine errors!)
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 7.2), dpi=300)
    for i, (stag, fn, t_cls, p_cls, conf, g224, hm) in enumerate(fig_items):
        ax = axes[i // 5, i % 5]
        ax.imshow(overlay_heatmap(g224, hm))
        ax.set_title(f"[{stag}] G:{t_cls} → T:{p_cls} ({conf:.2f})\n{fn}", fontsize=8.0, pad=5)
        ax.axis("off")
    fig.suptitle(
        "Nitel Hata Analizi — RetinaLayer-Net (v2) 10 Yanlış Sınıflandırılan Örnek (7 Test + 3 Val, Grad-CAM)",
        fontsize=11.0,
        fontweight="bold",
        y=0.98,
    )
    plt.subplots_adjust(hspace=0.34, wspace=0.08, top=0.89, bottom=0.02, left=0.01, right=0.99)
    fig.savefig(ROOT / "outputs/figures/fig16_xai_error_analysis_10.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    out = {"border_and_padding_audit": border_summary, "genuine_10_errors": detailed_10}
    out_p = ROOT / "outputs/xai/xai_10_errors_and_border.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
