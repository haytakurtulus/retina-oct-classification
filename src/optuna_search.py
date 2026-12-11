"""
Stage 5: Systematic Hyperparameter Optimization with Optuna (>= 20 Trials)
Dataset: VS02 Kermany Retina OCT (Stratified Patient-Grouped 25% Train Subset + Full Val)

Follows the pre-registered experimental protocol:
- Searches ONLY dataset-size-invariant hyperparameters (transferable to full train):
  lr (log-uniform), weight_decay (log-uniform), dropout, label_smoothing, and
  lambda_max (for RetinaLayer-CDANN only). NEVER tunes epoch budget or schedule steps!
- Uses TPESampler(seed=42) + MedianPruner(n_startup_trials=5, n_warmup_steps=2).
- Objective: maximize `val_non512_bal_macro_f1` (strictly on validation; NEVER touches test).
- Supports BOTH standard Stage-4 models (e.g., convnext_tiny, swin_tiny, scratch_dwcnn,
  densenet121) AND our Stage-6 Original Model (`retinalayer_cdann`).
- Saves full trial table CSV, best params JSON, and Optuna history/importance plots.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict

import numpy as np
import optuna
import pandas as pd
import torch
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import OCTDataset, build_transforms
from metrics_utils import compute_classification_metrics
from models.factory import MODEL_REGISTRY, build_model, freeze_backbone_keep_head, unfreeze_top_layers_for_finetuning
from models.retinalayer_cdann import RetinaLayerCDANN, VERSION_CONFIGS
from train import build_loss, evaluate_loader, set_seed, train_one_epoch
from train_original import compute_domain_pos_weights, evaluate_loader_cdann, train_one_epoch_cdann

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5 Optuna HPO (>=20 trials) on VS02 OCT2017.")
    parser.add_argument("--model", type=str, required=True, help="Stage-4 model key OR 'retinalayer_cdann'.")
    parser.add_argument("--backbone", type=str, default="densenet121", choices=["densenet121", "convnext_tiny"], help="Backbone if model=retinalayer_cdann.")
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--head-epochs", type=int, default=1)
    parser.add_argument("--ft-epochs", type=int, default=5, help="Shortened epoch budget per trial for subset search.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-csv", type=str, default="splits/optuna_train_subset.csv")
    parser.add_argument("--val-csv", type=str, default="splits/val.csv")
    parser.add_argument("--data-root", type=str, default="")
    parser.add_argument("--cache-dir", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="outputs/optuna")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    study_name = f"optuna_{args.model}_{args.backbone}" if args.model == "retinalayer_cdann" else f"optuna_{args.model}"
    storage_url = f"sqlite:///{(out_dir / f'{study_name}.db').resolve()}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    is_orig = args.model == "retinalayer_cdann"
    is_scratch = (not is_orig) and (not bool(MODEL_REGISTRY[args.model]["is_pretrained"]))

    # Resolve normalization stats once
    if is_orig:
        tmp_m = RetinaLayerCDANN(backbone_key=args.backbone, pretrained=False)
        mean, std = list(tmp_m.data_config["mean"]), list(tmp_m.data_config["std"])
        del tmp_m
    else:
        tmp_m, meta = build_model(args.model, pretrained=False)
        mean, std = list(meta["mean"]), list(meta["std"])
        del tmp_m

    train_tf = build_transforms(224, mean, std, is_train=True)
    eval_tf = build_transforms(224, mean, std, is_train=False)
    tr_cache = Path(args.cache_dir) / f"{Path(args.train_csv).stem}_256.npy" if args.cache_dir else None
    va_cache = Path(args.cache_dir) / "val_224.npy" if args.cache_dir else None
    max_s = 256 if args.smoke_test else None

    train_ds = OCTDataset(
        args.train_csv, transform=train_tf, data_root_override=args.data_root,
        cache_npy_path=tr_cache, max_samples=max_s, seed=args.seed, return_domain=is_orig,
    )
    val_ds = OCTDataset(
        args.val_csv, transform=eval_tf, data_root_override=args.data_root,
        cache_npy_path=va_cache, max_samples=max_s, seed=args.seed, return_domain=is_orig,
    )
    nw = 0 if args.smoke_test else args.num_workers
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=use_amp, persistent_workers=(nw > 0))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=min(2, nw), pin_memory=use_amp, persistent_workers=False)

    val_non512_mask = ~val_ds.is_512x512
    dme_pw_t = norm_pw_t = None
    if is_orig:
        dpw, npw = compute_domain_pos_weights(train_ds.labels, train_ds.is_512x512.astype(int))
        dme_pw_t = torch.tensor(dpw, dtype=torch.float32, device=device)
        norm_pw_t = torch.tensor(npw, dtype=torch.float32, device=device)

    def objective(trial: optuna.Trial) -> float:
        set_seed(args.seed + trial.number)
        if is_scratch:
            lr = trial.suggest_float("lr", 2e-4, 3e-3, log=True)
        else:
            lr = trial.suggest_float("lr", 2e-5, 5e-4, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 3e-3, log=True)
        dropout = trial.suggest_float("dropout", 0.10, 0.40, step=0.05)
        label_smoothing = trial.suggest_float("label_smoothing", 0.0, 0.12, step=0.02)
        lambda_max = trial.suggest_float("lambda_max", 0.05, 0.30, step=0.05) if is_orig else 0.0

        head_ep = 0 if is_scratch else (1 if args.smoke_test else args.head_epochs)
        ft_ep = 1 if args.smoke_test else args.ft_epochs
        tot_ep = head_ep + ft_ep

        criterion = build_loss("weighted_ce", train_ds.labels, label_smoothing, 2.0, device)
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

        if is_orig:
            model = RetinaLayerCDANN(
                backbone_key=args.backbone, num_classes=4, dropout=dropout,
                pretrained=not args.smoke_test, **VERSION_CONFIGS["v3_full_cdann"],
            ).to(device)
        else:
            model, _ = build_model(args.model, num_classes=4, dropout=dropout, pretrained=not args.smoke_test)
            model = model.to(device)

        best_val = 0.0

        def _make_opt(phase: str, p_ep: int):
            if phase == "head":
                if is_orig:
                    model.freeze_backbone()
                else:
                    freeze_backbone_keep_head(model)
                opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=weight_decay)
            elif phase == "ft":
                if is_orig:
                    model.unfreeze_top_backbone()
                else:
                    unfreeze_top_layers_for_finetuning(model, args.model)
                opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, p_ep), eta_min=lr * 0.05)
            return opt, sched

        cur_phase = "head" if head_ep > 0 else ("scratch" if is_scratch else "ft")
        opt, sched = _make_opt(cur_phase, head_ep if cur_phase == "head" else ft_ep)

        for ep in range(1, tot_ep + 1):
            if head_ep > 0 and ep == head_ep + 1 and cur_phase == "head":
                cur_phase = "ft"
                opt, sched = _make_opt("ft", ft_ep)

            if is_orig:
                train_one_epoch_cdann(
                    model, train_loader, criterion, dme_pw_t, norm_pw_t,
                    opt, scaler, device, use_amp, ep, tot_ep, lambda_max, 1,
                )
                _, y_va, va_probs, _, _ = evaluate_loader_cdann(model, val_loader, criterion, device, use_amp)
            else:
                train_one_epoch(model, train_loader, criterion, opt, scaler, device, use_amp, 1)
                _, y_va, va_probs, _ = evaluate_loader(model, val_loader, criterion, device, use_amp)
            sched.step()

            va_preds = va_probs.argmax(axis=1)
            m_non512 = compute_classification_metrics(y_va[val_non512_mask], va_preds[val_non512_mask], va_probs[val_non512_mask])
            score = float(m_non512["balanced_macro_f1"])
            best_val = max(best_val, score)

            trial.report(score, step=ep)
            if trial.should_prune():
                del model
                torch.cuda.empty_cache()
                raise optuna.TrialPruned()

        del model
        torch.cuda.empty_cache()
        return best_val

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    n_run = 2 if args.smoke_test else max(0, args.n_trials - len([t for t in study.trials if t.state.is_finished()]))
    print(f"=== [Optuna] {study_name} | target_trials={args.n_trials} | remaining={n_run} ===", flush=True)
    t0 = time.time()
    if n_run > 0:
        study.optimize(objective, n_trials=n_run, gc_after_trial=True)

    df_trials = study.trials_dataframe()
    df_trials.to_csv(out_dir / f"{study_name}_trials.csv", index=False)

    best_info: Dict[str, Any] = {
        "study_name": study_name,
        "model": args.model,
        "backbone": args.backbone if is_orig else None,
        "n_trials_total": len(study.trials),
        "best_trial_number": study.best_trial.number,
        "best_val_non512_bal_macro_f1": round(float(study.best_value), 4),
        "best_params": study.best_params,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(out_dir / f"{study_name}_best.json", "w", encoding="utf-8") as f:
        json.dump(best_info, f, indent=2, ensure_ascii=False)

    print(f"\n=== [Optuna Done] {study_name} | best={best_info['best_val_non512_bal_macro_f1']:.4f} | params={best_info['best_params']} ===", flush=True)


if __name__ == "__main__":
    main()
