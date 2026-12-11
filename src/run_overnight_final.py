"""Overnight Local RTX 4070 Runner: Complete All Remaining Pre-Test Runs + Hybrid Ensemble + b3 Retrain.

Runs the final ablation, ensemble, and diagnostic pipeline:
1. Reference Leaky Baseline (Option B, patient-grouped val):
   - ref_leaky_resnet50_seed42 (already done -> skipped if val_summary.json exists)
2–8. Unconfounded 3-Seed Ablation Set for Finalized Original Model v2 (`RetinaLayer-Net`):
   - v0_baseline  x {123, 2026} (seed 42 already done)
   - v1_msfpf     x {123, 2026} (v2 - RLSA; seed 42 already done)
   - v2_rlsa_only x {42, 123, 2026} (v2 - MS-FPF)
9. Stage 6 Hybrid Ensemble:
   - orig_convnext_tiny_v2_msfpf_rlsa_seed42 + tuned_swin_tiny_seed42 + tuned_scratch_dwcnn_seed42
10. Clean `efficientnet_b3_weighted_ce_seed42` retrain:
   - Attempt 1: ONLY `--drop-last` (AMP ON, bs=32, grad-accum=2, Dataset/cache).
   - Check pass criteria: max(val_loss) < 2.0 AND min(BatchNorm running_var) >= 1e-4.
   - If Attempt 1 fails either criterion, archive Attempt 1 and run Attempt 2 with `--drop-last --freeze-bn`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch

# Load cached timm weights immediately without offline HEAD retries
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

PY = sys.executable

ORIG_HP = [
    "--backbone", "convnext_tiny",
    "--lr", "0.0001928",
    "--weight-decay", "0.0006405",
    "--dropout", "0.10",
    "--label-smoothing", "0.12",
    "--lambda-max", "0.30",
    "--tuned", "yes",
    "--cache-dir", "Dataset/cache",
    "--output-dir", "outputs",
    "--results-csv", "results.csv",
    "--num-workers", "4",
    "--resume",
]


def run_step(title: str, cmd: list[str]) -> None:
    print(f"\n{'='*72}\n[Overnight] START: {title}\nCMD: {' '.join(cmd)}\n{'='*72}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, env=os.environ.copy())
    dt = (time.time() - t0) / 60.0
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed (exit={proc.returncode}): {title}")
    print(f"[Overnight] DONE: {title} ({dt:.1f} min)", flush=True)


def check_b3_bn_health(ckpt_path: Path, history_csv: Path) -> dict:
    hist = pd.read_csv(history_csv)
    max_val_loss = float(hist["val_loss"].max())
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    min_var = float("inf")
    min_var_name = ""
    below_1e4 = 0
    for k, v in sd.items():
        if k.endswith("running_var"):
            mv = float(v.min().item())
            if mv < min_var:
                min_var = mv
                min_var_name = k
            if mv < 1e-4:
                below_1e4 += 1
    passed = (max_val_loss < 2.0) and (min_var >= 1e-4)
    return {
        "max_val_loss": round(max_val_loss, 4),
        "min_running_var": min_var,
        "min_running_var_layer": min_var_name,
        "bn_layers_below_1e4": below_1e4,
        "passed": passed,
    }


def main() -> None:
    t_all = time.time()

    # 1. Leaky Option B Reference Run
    if not Path("outputs/metrics/ref_leaky_resnet50_seed42/val_summary.json").exists():
        run_step(
            "1/10 Reference Leaky ResNet50 (Option B, seed=42)",
            [
                PY, "-u", "src/train.py",
                "--model", "resnet50",
                "--loss", "weighted_ce",
                "--seed", "42",
                "--run-id", "ref_leaky_resnet50_seed42",
                "--train-csv", "splits/leaky_official_train.csv",
                "--val-csv", "splits/leaky_official_val.csv",
                "--config", "configs/base.json",
                "--batch-size", "64",
                "--num-workers", "4",
                "--resume",
            ],
        )
    else:
        print("[Overnight] SKIP 1/10 (already done): ref_leaky_resnet50_seed42", flush=True)

    # 2–8. Unconfounded 3-seed ablations for RetinaLayer-Net (v2)
    orig_jobs = [
        ("v0_baseline",  123),
        ("v0_baseline",  2026),
        ("v1_msfpf",     123),
        ("v1_msfpf",     2026),
        ("v2_rlsa_only", 42),
        ("v2_rlsa_only", 123),
        ("v2_rlsa_only", 2026),
    ]
    for idx, (ver, sd) in enumerate(orig_jobs, start=2):
        rid = f"orig_convnext_tiny_{ver}_seed{sd}"
        if Path(f"outputs/metrics/{rid}/val_summary.json").exists():
            print(f"[Overnight] SKIP {idx}/10 (already done): {rid}", flush=True)
            continue
        run_step(
            f"{idx}/10 RetinaLayer-Net Ablation: {ver} (seed={sd})",
            [PY, "-u", "src/train_original.py", "--version", ver, "--seed", str(sd), *ORIG_HP],
        )

    # 9. Stage 6 Hybrid Ensemble
    run_step(
        "9/10 Stage 6 Hybrid Ensemble (v2_seed42 + tuned_swin_seed42 + tuned_dwcnn_seed42)",
        [
            PY, "-u", "src/hybrid_ensemble.py",
            "--members",
            "orig_convnext_tiny_v2_msfpf_rlsa_seed42",
            "tuned_swin_tiny_seed42",
            "tuned_scratch_dwcnn_seed42",
            "--val-csv", "splits/val.csv",
            "--metrics-dir", "outputs/metrics",
            "--out-dir", "outputs/metrics/hybrid_ensemble",
            "--ckpt-out", "outputs/checkpoints/hybrid_ensemble_meta.joblib",
        ],
    )

    # 10. Clean efficientnet_b3 retrain(Attempt 1: --drop-last ONLY)
    b3_rid = "efficientnet_b3_weighted_ce_seed42"
    b3_diag_out = Path("outputs/metrics/efficientnet_b3_bn_retrain_log.json")
    if not b3_diag_out.exists():
        b3_metrics = Path(f"outputs/metrics/{b3_rid}")
        b3_ckpt_dir = Path(f"outputs/checkpoints/{b3_rid}")
        b3_archive = Path("outputs/metrics/efficientnet_b3_broken_archive")
        if b3_metrics.exists() and not b3_archive.exists():
            shutil.copytree(b3_metrics, b3_archive)
            print(f"[Overnight] Archived original broken b3 metrics -> {b3_archive}", flush=True)
        # Clear broken checkpoint/metrics so fresh retrain starts from epoch 1
        if b3_ckpt_dir.exists():
            shutil.rmtree(b3_ckpt_dir)
        if b3_metrics.exists():
            shutil.rmtree(b3_metrics)

        run_step(
            "10/10 EfficientNet-B3 Retrain Attempt 1 (--drop-last ONLY, AMP ON, bs=32, grad_accum=2)",
            [
                PY, "-u", "src/train.py",
                "--model", "efficientnet_b3",
                "--loss", "weighted_ce",
                "--seed", "42",
                "--batch-size", "32",
                "--grad-accum-steps", "2",
                "--drop-last",
                "--config", "configs/base.json",
                "--cache-dir", "Dataset/cache",
                "--output-dir", "outputs",
                "--results-csv", "results.csv",
                "--num-workers", "4",
            ],
        )
        health1 = check_b3_bn_health(b3_ckpt_dir / "best_model.pt", b3_metrics / "history.csv")
        print(f"[Overnight] EfficientNet-B3 Attempt 1 BN Health: {json.dumps(health1)}", flush=True)
        log_data = {"attempt_1_drop_last_only": health1}

        if not health1["passed"]:
            print("[Overnight] Attempt 1 failed BN criteria -> archiving and running Attempt 2 (--drop-last --freeze-bn)", flush=True)
            att1_arch = Path("outputs/metrics/efficientnet_b3_attempt1_archive")
            if att1_arch.exists():
                shutil.rmtree(att1_arch)
            shutil.copytree(b3_metrics, att1_arch)
            shutil.rmtree(b3_ckpt_dir)
            shutil.rmtree(b3_metrics)
            run_step(
                "10b/10 EfficientNet-B3 Retrain Attempt 2 (--drop-last --freeze-bn, AMP ON, bs=32, grad_accum=2)",
                [
                    PY, "-u", "src/train.py",
                    "--model", "efficientnet_b3",
                    "--loss", "weighted_ce",
                    "--seed", "42",
                    "--batch-size", "32",
                    "--grad-accum-steps", "2",
                    "--drop-last",
                    "--freeze-bn",
                    "--config", "configs/base.json",
                    "--cache-dir", "Dataset/cache",
                    "--output-dir", "outputs",
                    "--results-csv", "results.csv",
                    "--num-workers", "4",
                ],
            )
            health2 = check_b3_bn_health(b3_ckpt_dir / "best_model.pt", b3_metrics / "history.csv")
            print(f"[Overnight] EfficientNet-B3 Attempt 2 BN Health: {json.dumps(health2)}", flush=True)
            log_data["attempt_2_drop_last_and_freeze_bn"] = health2

        b3_diag_out.write_text(json.dumps(log_data, indent=2), encoding="utf-8")
    else:
        print("[Overnight] SKIP 10/10 (already done): efficientnet_b3 retrain", flush=True)

    total_min = (time.time() - t_all) / 60.0
    print(f"\n[Overnight] ALL 10 PRE-TEST STEPS COMPLETED SUCCESSFULLY in {total_min:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
