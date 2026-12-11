"""Mechanistic CDANN Format Probe on Frozen 256-dim Embeddings (Train/Val ONLY).

Pre-registered:
Evaluates whether adding Class-Conditional Binary Domain-Adversarial Learning
(CDANN, v3_full_cdann) reduces linear recoverability of the 512x512 format
shortcut inside the frozen 256-dim embeddings compared to v2_msfpf_rlsa
(no CDANN) and v0_baseline, strictly within DME and NORMAL classes on train/val
(ZERO test set access).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.evaluate_test import run_cdann_format_probe


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[FormatProbe] Using device: {device}", flush=True)

    targets = [
        "orig_convnext_tiny_v0_baseline_seed42",
        "orig_convnext_tiny_v2_msfpf_rlsa_seed42",
        "orig_convnext_tiny_v2_msfpf_rlsa_seed123",
        "orig_convnext_tiny_v2_msfpf_rlsa_seed2026",
        "orig_convnext_tiny_v3_full_cdann_seed42",
        "orig_convnext_tiny_v3_full_cdann_seed123",
        "orig_convnext_tiny_v3_full_cdann_seed2026",
    ]

    results = {}
    for rid in targets:
        ckpt = Path("outputs/checkpoints") / rid / "best_model.pt"
        if not ckpt.exists():
            print(f"[WARN] Missing checkpoint: {ckpt}", flush=True)
            continue
        out = run_cdann_format_probe(ckpt, "splits/train.csv", "splits/val.csv", "Dataset/cache", device)
        results[rid] = out
        print(
            f"{rid:42s} | DME: BalAcc={out['DME']['val_probe_bal_acc']:.4f} "
            f"AUC={out['DME']['val_probe_roc_auc']:.4f} | "
            f"NORMAL: BalAcc={out['NORMAL']['val_probe_bal_acc']:.4f} "
            f"AUC={out['NORMAL']['val_probe_roc_auc']:.4f}",
            flush=True,
        )

    summary = {}
    for grp in ["v2_msfpf_rlsa", "v3_full_cdann"]:
        rids = [f"orig_convnext_tiny_{grp}_seed{s}" for s in (42, 123, 2026)]
        if all(r in results for r in rids):
            dme_ba = [results[r]["DME"]["val_probe_bal_acc"] for r in rids]
            dme_auc = [results[r]["DME"]["val_probe_roc_auc"] for r in rids]
            nor_ba = [results[r]["NORMAL"]["val_probe_bal_acc"] for r in rids]
            nor_auc = [results[r]["NORMAL"]["val_probe_roc_auc"] for r in rids]
            summary[grp] = {
                "DME_bal_acc_mean": round(float(np.mean(dme_ba)), 4),
                "DME_bal_acc_std": round(float(np.std(dme_ba, ddof=1)), 4),
                "DME_auc_mean": round(float(np.mean(dme_auc)), 4),
                "DME_auc_std": round(float(np.std(dme_auc, ddof=1)), 4),
                "NORMAL_bal_acc_mean": round(float(np.mean(nor_ba)), 4),
                "NORMAL_bal_acc_std": round(float(np.std(nor_ba, ddof=1)), 4),
                "NORMAL_auc_mean": round(float(np.mean(nor_auc)), 4),
                "NORMAL_auc_std": round(float(np.std(nor_auc, ddof=1)), 4),
            }
            print(
                f"SUMMARY {grp:16s} | DME BalAcc={summary[grp]['DME_bal_acc_mean']:.4f}+/-{summary[grp]['DME_bal_acc_std']:.4f} "
                f"AUC={summary[grp]['DME_auc_mean']:.4f} | "
                f"NORMAL BalAcc={summary[grp]['NORMAL_bal_acc_mean']:.4f}+/-{summary[grp]['NORMAL_bal_acc_std']:.4f} "
                f"AUC={summary[grp]['NORMAL_auc_mean']:.4f}",
                flush=True,
            )

    out_path = Path("outputs/metrics/cdann_format_probe_val.json")
    out_path.write_text(json.dumps({"per_run": results, "summary": summary}, indent=2), encoding="utf-8")
    print(f"[FormatProbe] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
