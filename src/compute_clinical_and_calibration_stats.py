"""Compute all additional statistical & clinical checks requested(CPU, <5 sec):

- Item 8:  McNemar (Hybrid vs RetinaLayer-Net v2) + Hybrid Ensemble 15-bin calibration (ECE/Brier + val Temp Scaling).
- Item 10: Per-class Sensitivity & Specificity + Clinically Costliest Error count
           (urgent anti-VEGF pathology CNV or DME misclassified as NORMAL or DRUSEN) on val_non512 & test.
- Item 12: Exact total GPU compute hours summed from results.csv + Optuna logs.
- Item 13: Exact McNemar test on the 512 leaky_train MD5-duplicate test images (leaky vs clean ResNet-50).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metrics_utils import CLASS_ORDER, CLASS_TO_IDX, compute_classification_metrics, compute_ece_and_brier, softmax_np


def mcnemar_exact(y_true: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> dict:
    ca = pa == y_true
    cb = pb == y_true
    b = int(np.sum(ca & (~cb)))
    c = int(np.sum((~ca) & cb))
    n = b + c
    p = float(binomtest(min(b, c), n=n, p=0.5).pvalue) if n > 0 else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "discordant": n, "p_exact": round(p, 6)}


def fit_temp_from_probs(probs: np.ndarray, y: np.ndarray) -> float:
    log_p = np.log(np.clip(probs, 1e-12, 1.0))

    def nll(t: float) -> float:
        q = softmax_np(log_p / t)
        return float(-np.mean(np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1.0))))

    res = minimize_scalar(nll, bounds=(0.15, 5.0), method="bounded")
    return float(res.x)


def costly_error_count(y_true: np.ndarray, preds: np.ndarray) -> dict:
    """Clinically costliest error: urgent anti-VEGF (CNV=0 or DME=1) missed as DRUSEN=2 or NORMAL=3."""
    urgent = (y_true == CLASS_TO_IDX["CNV"]) | (y_true == CLASS_TO_IDX["DME"])
    benign_or_dry = (preds == CLASS_TO_IDX["DRUSEN"]) | (preds == CLASS_TO_IDX["NORMAL"])
    cnv_missed = int(np.sum((y_true == 0) & benign_or_dry))
    dme_missed = int(np.sum((y_true == 1) & benign_or_dry))
    cnv_as_norm = int(np.sum((y_true == 0) & (preds == 3)))
    dme_as_norm = int(np.sum((y_true == 1) & (preds == 3)))
    total_urgent = int(np.sum(urgent))
    total_missed = cnv_missed + dme_missed
    return {
        "urgent_total": total_urgent,
        "urgent_missed_as_drusen_or_normal": total_missed,
        "urgent_missed_rate_pct": round(100.0 * total_missed / max(1, total_urgent), 2),
        "cnv_as_drusen_or_normal": cnv_missed,
        "dme_as_drusen_or_normal": dme_missed,
        "cnv_or_dme_as_normal_only": cnv_as_norm + dme_as_norm,
    }


def main() -> None:
    hval = json.loads((ROOT / "outputs/metrics/hybrid_ensemble/hybrid_val_summary.json").read_text(encoding="utf-8"))
    members = hval["members"]
    weights = hval["weighted_avg_weights"]

    # Reconstruct Hybrid val & test probabilities
    val_df = pd.read_csv(ROOT / "splits/val.csv", dtype={"patient_id": str})
    val_non512_mask = ~((val_df["width"] == 512) & (val_df["height"] == 512)).to_numpy()

    def load_split(rid: str, split_name: str):
        z = np.load(ROOT / "outputs/metrics" / rid / f"{split_name}_outputs.npz")
        return z["y_true"], z["probs"], z["logits"]

    v_probs_list, t_probs_list = [], []
    y_val, y_test = None, None
    for m in members:
        yv, pv, _ = load_split(m, "val")
        yt, pt, _ = load_split(m, "test")
        v_probs_list.append(pv)
        t_probs_list.append(pt)
        y_val, y_test = yv, yt

    hyb_val_probs = sum(w * p for w, p in zip(weights, v_probs_list))
    hyb_test_probs = sum(w * p for w, p in zip(weights, t_probs_list))

    # Item 8a: McNemar Hybrid vs RetinaLayer-Net v2 (top-2 models by val_non512!)
    _, v2_test_probs, _ = load_split("orig_convnext_tiny_v2_msfpf_rlsa_seed42", "test")
    mcn_hyb_vs_v2 = mcnemar_exact(y_test, hyb_test_probs.argmax(1), v2_test_probs.argmax(1))

    # Item 8b: Hybrid 15-bin Calibration (val Temperature Scaling)
    t_hyb = fit_temp_from_probs(hyb_val_probs, y_val)
    hyb_test_cal = softmax_np(np.log(np.clip(hyb_test_probs, 1e-12, 1.0)) / t_hyb)
    ece_b, br_b, _ = compute_ece_and_brier(y_test, hyb_test_probs, n_bins=15)
    ece_a, br_a, _ = compute_ece_and_brier(y_test, hyb_test_cal, n_bins=15)
    hyb_cal = {
        "temperature_val": round(t_hyb, 4),
        "ece_before": round(ece_b, 4),
        "brier_before": round(br_b, 4),
        "ece_after": round(ece_a, 4),
        "brier_after": round(br_a, 4),
    }

    # Item 10: Clinical Sensitivity, Specificity & Costliest Error Table
    clin_models = {
        "Hibrit Topluluk (3 Aile, s42)": (hyb_val_probs, hyb_test_probs),
        "RetinaLayer-Net v2 (Özgün, s42)": (load_split("orig_convnext_tiny_v2_msfpf_rlsa_seed42", "val")[1], v2_test_probs),
        "ConvNeXt-Tiny (Tuned, s42)": (load_split("tuned_convnext_tiny_seed42", "val")[1], load_split("tuned_convnext_tiny_seed42", "test")[1]),
        "Scratch-DWCNN (Tuned, s42)": (load_split("tuned_scratch_dwcnn_seed42", "val")[1], load_split("tuned_scratch_dwcnn_seed42", "test")[1]),
        "Swin-Tiny (Tuned, s42)": (load_split("tuned_swin_tiny_seed42", "val")[1], load_split("tuned_swin_tiny_seed42", "test")[1]),
    }
    clinical = {}
    for mname, (vp, tp) in clin_models.items():
        m_val = compute_classification_metrics(y_val[val_non512_mask], vp[val_non512_mask].argmax(1), vp[val_non512_mask])
        m_te = compute_classification_metrics(y_test, tp.argmax(1), tp)
        clinical[mname] = {
            "test_per_class_sens_spec": {
                c: {
                    "sensitivity": m_te["per_class"][c]["sensitivity"],
                    "specificity": m_te["per_class"][c]["specificity"],
                }
                for c in CLASS_ORDER
            },
            "val_non512_per_class_sens_spec": {
                c: {
                    "sensitivity": m_val["per_class"][c]["sensitivity"],
                    "specificity": m_val["per_class"][c]["specificity"],
                }
                for c in CLASS_ORDER
            },
            "costly_error_test": costly_error_count(y_test, tp.argmax(1)),
            "costly_error_val_non512": costly_error_count(y_val[val_non512_mask], vp[val_non512_mask].argmax(1)),
        }

    # Item 13: Exact McNemar on the 512 leaky_train MD5-duplicate test images
    test_df = pd.read_csv(ROOT / "splits/test.csv", dtype={"patient_id": str})
    ltr_md5 = set(pd.read_csv(ROOT / "splits/leaky_official_train.csv", usecols=["md5"])["md5"].astype(str))
    m512 = test_df["md5"].astype(str).isin(ltr_md5).to_numpy()
    _, lk_tp, _ = load_split("ref_leaky_resnet50_seed42", "test")
    _, cl_tp, _ = load_split("resnet50_weighted_ce_seed42", "test")
    mcn_leak_512 = mcnemar_exact(y_test[m512], lk_tp[m512].argmax(1), cl_tp[m512].argmax(1))
    mcn_leak_1000 = mcnemar_exact(y_test, lk_tp.argmax(1), cl_tp.argmax(1))

    # Item 12: Total GPU compute time from results.csv + optuna JSONs
    res_df = pd.read_csv(ROOT / "results.csv")
    train_sec = float(pd.to_numeric(res_df.loc[res_df["model_family"] != "Classical", "train_time_sec"], errors="coerce").fillna(0).sum())
    opt_sec = sum(
        float(json.loads(p.read_text(encoding="utf-8")).get("elapsed_sec", 0.0))
        for p in (ROOT / "outputs/optuna").glob("*_best.json")
    )
    compute_summary = {
        "n_neural_runs_logged": int((res_df["model_family"] != "Classical").sum()),
        "total_training_hours": round(train_sec / 3600.0, 2),
        "total_optuna_hours": round(opt_sec / 3600.0, 2),
        "total_gpu_hours": round((train_sec + opt_sec) / 3600.0, 2),
    }

    out = {
        "mcnemar_hybrid_vs_v2_test": mcn_hyb_vs_v2,
        "hybrid_calibration_test": hyb_cal,
        "clinical_sens_spec_and_costly_errors": clinical,
        "mcnemar_leakage_512_dup": mcn_leak_512,
        "mcnemar_leakage_full_1000": mcn_leak_1000,
        "compute_summary": compute_summary,
    }
    out_p = ROOT / "outputs/metrics/clinical_and_calibration_stats.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
