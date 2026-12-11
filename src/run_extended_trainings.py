"""Run the 3 approved trainings+ targeted single-shot test eval + 3-seed Hybrid ablation.

1. 7th valid ImageNet transfer model: `xception` (`xception41.tf_in1k`, exact Stage-4 protocol:
   3+12 ep, weighted_ce, ls=0.05, seed=42, 224x224, AMP ON, drop_last=False, freeze_bn=False, tuned=no).
2. `tuned_swin_tiny` seed 123 & seed 2026 (exact Optuna HP from seed 42:
   lr=6.678e-5, wd=2.265e-3, drop=0.35, ls=0.08, tuned=yes).
3. Single-shot test evaluation + same-hardware RTX 4070 latency benchmark of ONLY the 3 newly trained checkpoints
   (updating results.csv cleanly without re-evaluating or altering any finalized model selection).
4. 3-seed matched Hybrid Ensemble ablation (s42, s123, s2026) -> outputs/metrics/hybrid_ensemble/hybrid_3seed_ablation.json.
   NOTE: Final hybrid remains seed-42 (0.9980); seeds 123 & 2026 quantify ablation variance only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from challenging_tasks import load_checkpoint_model, predict_logits
from dataset import OCTDataset, build_transforms
from evaluate_test import benchmark_latency_bs1
from hybrid_ensemble import cross_fit_stacking, optimize_simplex_weights
from metrics_utils import RESULTS_CSV_COLUMNS, compute_classification_metrics, softmax_np

PY = sys.executable


def run_cmd(title: str, cmd: list[str]) -> None:
    print(f"\n{'='*72}\n[ExtendedTrain] START: {title}\nCMD: {' '.join(cmd)}\n{'='*72}", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, env=os.environ.copy())
    dt = (time.time() - t0) / 60.0
    if p.returncode != 0:
        raise RuntimeError(f"Failed ({p.returncode}): {title}")
    print(f"[ExtendedTrain] DONE: {title} ({dt:.1f} min)", flush=True)


def evaluate_new_checkpoints(run_ids: list[str]) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_label = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    test_df = pd.read_csv(ROOT / "splits/test.csv", dtype={"patient_id": str})
    noise_df = pd.read_csv(ROOT / "outputs/audit/official_test_md5_label_conflicts.csv")
    clean994_mask = (~test_df["rel_path"].isin(set(noise_df["test_rel_path"]))).to_numpy()
    res_df = pd.read_csv(ROOT / "results.csv", dtype=str).fillna("")

    for rid in run_ids:
        ckpt_file = ROOT / "outputs/checkpoints" / rid / "best_model.pt"
        model, mean, std, input_size, label = load_checkpoint_model(ckpt_file, device)
        tf = build_transforms(input_size, mean, std, is_train=False)
        test_ds = OCTDataset(ROOT / "splits/test.csv", transform=tf)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
        logits, y_test = predict_logits(model, test_loader, device)
        probs = softmax_np(logits)
        preds = probs.argmax(1)
        m_full = compute_classification_metrics(y_test, preds, probs)
        m_994 = compute_classification_metrics(y_test[clean994_mask], preds[clean994_mask], probs[clean994_mask])
        lat_med, lat_p95 = benchmark_latency_bs1(model, test_df, tf, device)

        mdir = ROOT / "outputs/metrics" / rid
        mdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(mdir / "test_outputs.npz", y_true=y_test, logits=logits, probs=probs)
        (mdir / "test_summary.json").write_text(
            json.dumps({"run_id": rid, "hardware": dev_label, "test_1000": m_full, "test_994": m_994,
                        "latency_median_ms": lat_med, "latency_p95_ms": lat_p95}, indent=2),
            encoding="utf-8",
        )
        mask = res_df["run_id"] == rid
        if mask.any():
            updates = {
                "test_acc": m_full["accuracy"],
                "test_bal_acc": m_full["balanced_accuracy"],
                "test_macro_prec": m_full["macro_precision"],
                "test_macro_rec": m_full["macro_recall"],
                "test_macro_f1": m_full["macro_f1"],
                "test_weighted_f1": m_full["weighted_f1"],
                "test_kappa": m_full["kappa"],
                "test_mcc": m_full["mcc"],
                "test_macro_roc_auc": m_full["macro_roc_auc"],
                "test_micro_roc_auc": m_full["micro_roc_auc"],
                "test_macro_pr_auc": m_full["macro_pr_auc"],
                "test_clean994_macro_f1": m_994["macro_f1"],
                "latency_median_ms": lat_med,
                "latency_p95_ms": lat_p95,
                "latency_device": dev_label,
            }
            for k, v in updates.items():
                res_df.loc[mask, k] = str(v)
        print(f"  [Test Eval] {rid} | Macro-F1={m_full['macro_f1']:.4f} (n994={m_994['macro_f1']:.4f}) | Lat={lat_med:.2f}/{lat_p95:.2f} ms", flush=True)

    res_df = res_df[RESULTS_CSV_COLUMNS]
    res_df.to_csv(ROOT / "results.csv", index=False)


def run_3seed_hybrid_ablation() -> None:
    val_df = pd.read_csv(ROOT / "splits/val.csv", dtype={"patient_id": str})
    val_pids = val_df["patient_id"].to_numpy()
    val_non512 = ~((val_df["width"] == 512) & (val_df["height"] == 512)).to_numpy()
    res_df = pd.read_csv(ROOT / "results.csv").set_index("run_id")

    seeds = [42, 123, 2026]
    per_seed = {}
    agg_keys = [
        "member_v2",
        "member_swin",
        "member_dwcnn",
        "fusion1_simple_avg",
        "fusion2_weighted_avg",
        "fusion3a_stacking_logreg_5fold",
        "fusion3b_stacking_mlp_5fold",
    ]
    val_f1_hist = {k: [] for k in agg_keys}
    val_ba_hist = {k: [] for k in agg_keys}
    te_f1_hist = {k: [] for k in agg_keys}
    te_ba_hist = {k: [] for k in agg_keys}

    for sd in seeds:
        m_ids = [
            f"orig_convnext_tiny_v2_msfpf_rlsa_seed{sd}",
            f"tuned_swin_tiny_seed{sd}",
            f"tuned_scratch_dwcnn_seed{sd}",
        ]
        vz = [np.load(ROOT / "outputs/metrics" / m / "val_outputs.npz") for m in m_ids]
        tz = [np.load(ROOT / "outputs/metrics" / m / "test_outputs.npz") for m in m_ids]
        y_val = vz[0]["y_true"]
        y_te = tz[0]["y_true"]
        vp_list = [z["probs"] for z in vz]
        tp_list = [z["probs"] for z in tz]
        vl_cat = np.concatenate([z["logits"] for z in vz], axis=1)
        tl_cat = np.concatenate([z["logits"] for z in tz], axis=1)

        w_opt, _ = optimize_simplex_weights(vp_list, y_val, val_non512, step=0.05)
        oof_lr, clf_lr = cross_fit_stacking(vl_cat, y_val, val_pids, val_non512, kind="logreg", seed=sd)
        oof_mlp, clf_mlp = cross_fit_stacking(vl_cat, y_val, val_pids, val_non512, kind="mlp", seed=sd)

        val_cands = {
            "member_v2": vp_list[0],
            "member_swin": vp_list[1],
            "member_dwcnn": vp_list[2],
            "fusion1_simple_avg": sum(vp_list) / 3.0,
            "fusion2_weighted_avg": sum(w * p for w, p in zip(w_opt, vp_list)),
            "fusion3a_stacking_logreg_5fold": oof_lr,
            "fusion3b_stacking_mlp_5fold": oof_mlp,
        }
        te_cands = {
            "member_v2": tp_list[0],
            "member_swin": tp_list[1],
            "member_dwcnn": tp_list[2],
            "fusion1_simple_avg": sum(tp_list) / 3.0,
            "fusion2_weighted_avg": sum(w * p for w, p in zip(w_opt, tp_list)),
            "fusion3a_stacking_logreg_5fold": clf_lr.predict_proba(tl_cat),
            "fusion3b_stacking_mlp_5fold": clf_mlp.predict_proba(tl_cat),
        }
        seed_rec = {"members": m_ids, "weighted_avg_weights": w_opt, "methods": {}}
        for k in agg_keys:
            mv = compute_classification_metrics(y_val[val_non512], val_cands[k][val_non512].argmax(1), val_cands[k][val_non512])
            mt = compute_classification_metrics(y_te, te_cands[k].argmax(1), te_cands[k])
            val_f1_hist[k].append(mv["balanced_macro_f1"])
            val_ba_hist[k].append(mv["balanced_accuracy"])
            te_f1_hist[k].append(mt["macro_f1"])
            te_ba_hist[k].append(mt["balanced_accuracy"])
            seed_rec["methods"][k] = {
                "val_non512_bal_macro_f1": mv["balanced_macro_f1"],
                "val_non512_bal_acc": mv["balanced_accuracy"],
                "test_macro_f1": mt["macro_f1"],
                "test_bal_acc": mt["balanced_accuracy"],
            }
        per_seed[f"seed_{sd}"] = seed_rec
        print(f"  [3-Seed Hybrid] seed={sd} weights={w_opt} | val_weighted={seed_rec['methods']['fusion2_weighted_avg']['val_non512_bal_macro_f1']:.4f} | test_weighted={seed_rec['methods']['fusion2_weighted_avg']['test_macro_f1']:.4f}", flush=True)

    # Parameter & latency sums (using seed 42 reference)
    m42 = [f"orig_convnext_tiny_v2_msfpf_rlsa_seed42", "tuned_swin_tiny_seed42", "tuned_scratch_dwcnn_seed42"]
    params_map = {
        "member_v2": int(float(res_df.loc[m42[0], "params_total"])),
        "member_swin": int(float(res_df.loc[m42[1], "params_total"])),
        "member_dwcnn": int(float(res_df.loc[m42[2], "params_total"])),
    }
    lat_map = {
        "member_v2": float(res_df.loc[m42[0], "latency_median_ms"]),
        "member_swin": float(res_df.loc[m42[1], "latency_median_ms"]),
        "member_dwcnn": float(res_df.loc[m42[2], "latency_median_ms"]),
    }
    sum_p = sum(params_map.values())
    sum_l = round(sum(lat_map.values()), 2)

    summary = {}
    ref_val = float(np.mean(val_f1_hist["fusion2_weighted_avg"]))
    ref_te = float(np.mean(te_f1_hist["fusion2_weighted_avg"]))
    for k in agg_keys:
        vf_m, vf_s = float(np.mean(val_f1_hist[k])), float(np.std(val_f1_hist[k], ddof=1))
        vb_m, vb_s = float(np.mean(val_ba_hist[k])), float(np.std(val_ba_hist[k], ddof=1))
        tf_m, tf_s = float(np.mean(te_f1_hist[k])), float(np.std(te_f1_hist[k], ddof=1))
        tb_m, tb_s = float(np.mean(te_ba_hist[k])), float(np.std(te_ba_hist[k], ddof=1))
        summary[k] = {
            "val_non512_bal_macro_f1_mean": round(vf_m, 4),
            "val_non512_bal_macro_f1_std": round(vf_s, 4),
            "val_non512_bal_acc_mean": round(vb_m, 4),
            "val_non512_bal_acc_std": round(vb_s, 4),
            "val_delta_vs_selected": round(vf_m - ref_val, 4),
            "test_macro_f1_mean": round(tf_m, 4),
            "test_macro_f1_std": round(tf_s, 4),
            "test_bal_acc_mean": round(tb_m, 4),
            "test_bal_acc_std": round(tb_s, 4),
            "test_delta_vs_selected": round(tf_m - ref_te, 4),
            "params_total": params_map.get(k, sum_p),
            "latency_med_ms": round(lat_map.get(k, sum_l), 2),
        }

    out = {"per_seed": per_seed, "summary_3seed": summary}
    out_p = ROOT / "outputs/metrics/hybrid_ensemble/hybrid_3seed_ablation.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[ExtendedTrain] Saved 3-seed hybrid ablation -> {out_p}", flush=True)


def main() -> None:
    t0 = time.time()
    # 1. Xception41 (7th valid ImageNet transfer model, exact Stage-4 protocol)
    if not (ROOT / "outputs/metrics/xception_weighted_ce_seed42/val_summary.json").exists():
        run_cmd(
            "1/3 Xception41 (7th valid ImageNet Transfer CNN, seed=42)",
            [
                PY, "-u", "src/train.py",
                "--model", "xception",
                "--loss", "weighted_ce",
                "--seed", "42",
                "--batch-size", "64",
                "--config", "configs/base.json",
                "--cache-dir", "Dataset/cache",
                "--output-dir", "outputs",
                "--results-csv", "results.csv",
                "--num-workers", "4",
                "--resume",
            ],
        )

    # 2–3. Tuned Swin-Tiny seeds 123 & 2026 (exact Optuna HP from seed 42)
    for idx, sd in enumerate([123, 2026], start=2):
        rid = f"tuned_swin_tiny_seed{sd}"
        if not (ROOT / f"outputs/metrics/{rid}/val_summary.json").exists():
            run_cmd(
                f"{idx}/3 Tuned Swin-Tiny (seed={sd})",
                [
                    PY, "-u", "src/train.py",
                    "--model", "swin_tiny",
                    "--loss", "weighted_ce",
                    "--seed", str(sd),
                    "--run-id", rid,
                    "--lr", "0.00006678",
                    "--weight-decay", "0.002265",
                    "--dropout", "0.35",
                    "--label-smoothing", "0.08",
                    "--tuned", "yes",
                    "--batch-size", "64",
                    "--config", "configs/base.json",
                    "--cache-dir", "Dataset/cache",
                    "--output-dir", "outputs",
                    "--results-csv", "results.csv",
                    "--num-workers", "4",
                    "--resume",
                ],
            )

    # 4. Targeted single-shot test eval of ONLY the 3 new models
    evaluate_new_checkpoints([
        "xception_weighted_ce_seed42",
        "tuned_swin_tiny_seed123",
        "tuned_swin_tiny_seed2026",
    ])

    # 5. 3-seed matched Hybrid Ensemble ablation
    run_3seed_hybrid_ablation()

    print(f"\n[ExtendedTrain] ALL GPU TRAININGS + 3-SEED HYBRID ABLATION COMPLETE in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
