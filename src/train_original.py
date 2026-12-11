"""
Stage 6 Trainer: Original Model (RetinaLayer-CDANN) Design Iterations & 3-Seed Ablations
Dataset: VS02 Kermany Retina OCT (Frozen Leak-Free Splits)

Implements all rules agreed:
- Supports versions: v0_baseline, v1_msfpf, v2_msfpf_rlsa, v3_full_cdann,
  abl1_no_cdann, abl2_no_rlsa, abl3_no_msfpf.
- Binary Class-Conditional DANN (CDANN) on DME & NORMAL separately with class-weighted BCE
  and standard progressive GRL schedule: lambda(p) = lambda_max * (2 / (1 + exp(-10*p)) - 1).
- Logs domain-head balanced accuracy on val (target ~0.50 = format invariance) AND
  exact apples-to-apples shortcut gap metrics (delta_dme_recall, delta_normal_recall,
  val_non512_dme_normal_2cls_f1).
- Excludes training-only CDANN heads when reporting inference parameter count.
- Never touches test set during training or ablation selection.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import OCTDataset, build_transforms
from metrics_utils import (
    CLASS_ORDER,
    CLASS_TO_IDX,
    append_result_row,
    bootstrap_macro_f1_ci,
    compute_classification_metrics,
    compute_shortcut_gap_metrics,
    softmax_np,
)
from models.retinalayer_cdann import RetinaLayerCDANN, VERSION_CONFIGS
from train import build_loss, plot_training_curves, set_seed

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

DME_IDX = CLASS_TO_IDX["DME"]
NORM_IDX = CLASS_TO_IDX["NORMAL"]


def compute_domain_pos_weights(labels: np.ndarray, is_512: np.ndarray) -> Tuple[float, float]:
    """Compute BCE pos_weight = n_neg / n_pos separately for DME and NORMAL on train."""
    def _pw(cls_idx: int) -> float:
        mask = labels == cls_idx
        n_pos = int((is_512[mask] == 1).sum())
        n_neg = int((is_512[mask] == 0).sum())
        if n_pos == 0 or n_neg == 0:
            return 1.0
        return float(n_neg / n_pos)
    return _pw(DME_IDX), _pw(NORM_IDX)


def dann_lambda(progress: float, lambda_max: float) -> float:
    return float(lambda_max * (2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0))


def train_one_epoch_cdann(
    model: RetinaLayerCDANN,
    loader: DataLoader,
    cls_criterion: nn.Module,
    dme_pos_weight: torch.Tensor,
    norm_pos_weight: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    total_epochs: int,
    lambda_max: float,
    grad_accum_steps: int = 1,
) -> Tuple[float, float, float, float]:
    model.train()
    running_cls_loss = 0.0
    running_dom_loss = 0.0
    dom_steps = 0
    correct = 0
    total = 0
    last_lam = 0.0
    optimizer.zero_grad(set_to_none=True)

    n_batches = max(1, len(loader))
    for step, (images, targets, domains) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        domains_f = domains.float().to(device, non_blocking=True)

        progress = ((epoch - 1) * n_batches + (step - 1)) / max(1, total_epochs * n_batches)
        lam = dann_lambda(progress, lambda_max) if model.use_cdann else 0.0
        last_lam = lam

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits, dom_dme_logit, dom_norm_logit = model(images, grl_lambda=lam, return_domain=True)
            cls_loss = cls_criterion(logits, targets)

            dom_loss = torch.tensor(0.0, device=device)
            if model.use_cdann and dom_dme_logit is not None and dom_norm_logit is not None:
                dme_mask = targets == DME_IDX
                norm_mask = targets == NORM_IDX
                parts = []
                if dme_mask.any():
                    parts.append(
                        F.binary_cross_entropy_with_logits(
                            dom_dme_logit[dme_mask], domains_f[dme_mask], pos_weight=dme_pos_weight
                        )
                    )
                if norm_mask.any():
                    parts.append(
                        F.binary_cross_entropy_with_logits(
                            dom_norm_logit[norm_mask], domains_f[norm_mask], pos_weight=norm_pos_weight
                        )
                    )
                if parts:
                    dom_loss = sum(parts) / len(parts)
                    running_dom_loss += float(dom_loss.item())
                    dom_steps += 1

            total_loss = (cls_loss + dom_loss) / grad_accum_steps

        scaler.scale(total_loss).backward()
        if step % grad_accum_steps == 0 or step == n_batches:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        bs = targets.size(0)
        running_cls_loss += float(cls_loss.item()) * bs
        correct += int((logits.argmax(dim=1) == targets).sum().item())
        total += bs

    avg_dom = running_dom_loss / max(1, dom_steps)
    return running_cls_loss / max(1, total), correct / max(1, total), avg_dom, last_lam


@torch.no_grad()
def evaluate_loader_cdann(
    model: RetinaLayerCDANN,
    loader: DataLoader,
    cls_criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    model.eval()
    running_loss = 0.0
    total = 0
    all_logits: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    all_domains: List[np.ndarray] = []
    dme_dom_probs: List[np.ndarray] = []
    norm_dom_probs: List[np.ndarray] = []

    for images, targets, domains in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits, dme_dl, norm_dl = model(images, grl_lambda=0.0, return_domain=True)
            loss = cls_criterion(logits, targets)
        bs = targets.size(0)
        running_loss += float(loss.item()) * bs
        total += bs
        all_logits.append(logits.float().cpu().numpy())
        all_targets.append(targets.cpu().numpy())
        all_domains.append(domains.numpy())
        if dme_dl is not None and norm_dl is not None:
            dme_dom_probs.append(torch.sigmoid(dme_dl.float()).cpu().numpy())
            norm_dom_probs.append(torch.sigmoid(norm_dl.float()).cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    domains_np = np.concatenate(all_domains, axis=0)
    probs_np = softmax_np(logits_np)

    dom_stats = {"val_dom_dme_bal_acc": 0.0, "val_dom_norm_bal_acc": 0.0}
    if dme_dom_probs and norm_dom_probs:
        d_p = np.concatenate(dme_dom_probs, axis=0)
        n_p = np.concatenate(norm_dom_probs, axis=0)
        dme_m = targets_np == DME_IDX
        norm_m = targets_np == NORM_IDX
        if dme_m.any() and len(set(domains_np[dme_m].tolist())) == 2:
            dom_stats["val_dom_dme_bal_acc"] = round(
                float(balanced_accuracy_score(domains_np[dme_m], (d_p[dme_m] >= 0.5).astype(int))), 4
            )
        if norm_m.any() and len(set(domains_np[norm_m].tolist())) == 2:
            dom_stats["val_dom_norm_bal_acc"] = round(
                float(balanced_accuracy_score(domains_np[norm_m], (n_p[norm_m] >= 0.5).astype(int))), 4
            )

    return running_loss / max(1, total), targets_np, probs_np, logits_np, dom_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 6 Original Model (RetinaLayer-CDANN) & Ablations.")
    parser.add_argument("--backbone", type=str, default="densenet121", choices=["densenet121", "convnext_tiny"])
    parser.add_argument("--version", type=str, default="v3_full_cdann", choices=sorted(VERSION_CONFIGS.keys()))
    parser.add_argument("--config", type=str, default="configs/base.json")
    parser.add_argument("--run-id", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--lambda-max", type=float, default=0.15, help="CDANN max GRL weight.")
    parser.add_argument("--embed-dim", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--ft-epochs", type=int, default=12)
    parser.add_argument("--tuned", type=str, default="no", choices=["no", "yes"])
    parser.add_argument("--train-csv", type=str, default="splits/train.csv")
    parser.add_argument("--val-csv", type=str, default="splits/val.csv")
    parser.add_argument("--data-root", type=str, default="")
    parser.add_argument("--cache-dir", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--results-csv", type=str, default="results.csv")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    vflags = VERSION_CONFIGS[args.version]
    input_size = int(cfg["input_size"])
    run_id = args.run_id or f"orig_{args.backbone}_{args.version}_seed{args.seed}"
    if args.smoke_test:
        run_id = f"smoke_{run_id}"

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    print(
        f"=== [Original] run_id={run_id} | backbone={args.backbone} | version={args.version} "
        f"| flags={vflags} | lambda_max={args.lambda_max} | device={gpu_name} | seed={args.seed} ===",
        flush=True,
    )

    model = RetinaLayerCDANN(
        backbone_key=args.backbone,
        num_classes=int(cfg["num_classes"]),
        embed_dim=args.embed_dim,
        dropout=args.dropout,
        pretrained=not args.no_pretrained,
        **vflags,
    ).to(device)

    mean = list(model.data_config["mean"])
    std = list(model.data_config["std"])
    train_tf = build_transforms(input_size, mean, std, is_train=True)
    eval_tf = build_transforms(input_size, mean, std, is_train=False)

    max_tr = 256 if args.smoke_test else None
    max_va = 256 if args.smoke_test else None
    tr_cache = Path(args.cache_dir) / f"{Path(args.train_csv).stem}_256.npy" if args.cache_dir else None
    va_cache = Path(args.cache_dir) / "val_224.npy" if args.cache_dir else None

    train_ds = OCTDataset(
        args.train_csv, transform=train_tf, data_root_override=args.data_root,
        cache_npy_path=tr_cache, max_samples=max_tr, seed=args.seed, return_domain=True,
    )
    val_ds = OCTDataset(
        args.val_csv, transform=eval_tf, data_root_override=args.data_root,
        cache_npy_path=va_cache, max_samples=max_va, seed=args.seed, return_domain=True,
    )

    nw = 0 if args.smoke_test else args.num_workers
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=nw, pin_memory=(device.type == "cuda"), persistent_workers=(nw > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=min(2, nw), pin_memory=(device.type == "cuda"), persistent_workers=False,
    )

    cls_criterion = build_loss("weighted_ce", train_ds.labels, args.label_smoothing, 2.0, device)
    dme_pw, norm_pw = compute_domain_pos_weights(train_ds.labels, train_ds.is_512x512.astype(int))
    dme_pw_t = torch.tensor(dme_pw, dtype=torch.float32, device=device)
    norm_pw_t = torch.tensor(norm_pw, dtype=torch.float32, device=device)
    print(f"[Original] CDANN pos_weights (train-only): DME={dme_pw:.3f}, NORMAL={norm_pw:.3f}", flush=True)

    head_epochs = 1 if args.smoke_test else args.head_epochs
    ft_epochs = 1 if args.smoke_test else args.ft_epochs
    total_epochs = head_epochs + ft_epochs
    patience = int(cfg["early_stopping_patience"])
    ma_window = int(cfg["ma_window"])

    output_root = Path(args.output_dir)
    run_metrics_dir = output_root / "metrics" / run_id
    run_ckpt_dir = output_root / "checkpoints" / run_id
    run_curves_dir = output_root / "figures" / "curves"
    run_metrics_dir.mkdir(parents=True, exist_ok=True)
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_curves_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = run_ckpt_dir / "last_checkpoint.pt"
    best_ckpt_path = run_ckpt_dir / "best_model.pt"

    def make_phase_optim(phase: str, phase_ep: int):
        if phase == "head":
            model.freeze_backbone()
            opt = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=1e-3,
                weight_decay=args.weight_decay,
            )
        else:
            model.unfreeze_top_backbone()
            bb_params, custom_params = [], []
            for n, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if n.startswith("backbone."):
                    bb_params.append(p)
                else:
                    custom_params.append(p)
            groups = []
            if bb_params:
                groups.append({"params": bb_params, "lr": args.lr})
            if custom_params:
                groups.append({"params": custom_params, "lr": args.lr * 3.0})
            opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, phase_ep), eta_min=args.lr * 0.01)
        return opt, sched

    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    current_phase = "head" if head_epochs > 0 else "ft"
    optimizer, scheduler = make_phase_optim(current_phase, head_epochs if current_phase == "head" else ft_epochs)

    start_epoch = 1
    history: List[Dict[str, Any]] = []
    best_ma_score = -1.0
    best_epoch = 1
    no_improve = 0
    elapsed_prior = 0.0
    score_window: deque[float] = deque(maxlen=ma_window)

    if args.resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        start_epoch = int(ckpt["epoch"]) + 1
        current_phase = ckpt["phase"]
        optimizer, scheduler = make_phase_optim(current_phase, head_epochs if current_phase == "head" else ft_epochs)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        history = ckpt["history"]
        best_ma_score = float(ckpt["best_ma_score"])
        best_epoch = int(ckpt["best_epoch"])
        no_improve = int(ckpt["no_improve"])
        elapsed_prior = float(ckpt.get("elapsed_sec", 0.0))
        for h in history[-ma_window:]:
            score_window.append(float(h["val_non512_bal_macro_f1"]))
        print(f"[Original] Resumed at epoch {start_epoch} (best_epoch={best_epoch}, best_ma={best_ma_score:.4f})", flush=True)

    inf_params = model.count_inference_parameters()
    tot_params = sum(p.numel() for p in model.parameters())
    print(f"[Original] Inference params={inf_params:,} (total w/ train-only CDANN={tot_params:,})", flush=True)

    t_start = time.time()
    val_non512_mask = ~val_ds.is_512x512
    val_512_mask = val_ds.is_512x512

    for epoch in range(start_epoch, total_epochs + 1):
        if head_epochs > 0 and epoch == head_epochs + 1 and current_phase == "head":
            current_phase = "ft"
            optimizer, scheduler = make_phase_optim("ft", ft_epochs)
            no_improve = 0
            tr_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"\n[Original] >>> Entering Phase 2 Fine-Tuning (trainable={tr_p:,}) <<<", flush=True)

        t_ep = time.time()
        tr_loss, tr_acc, tr_dom_loss, last_lam = train_one_epoch_cdann(
            model, train_loader, cls_criterion, dme_pw_t, norm_pw_t,
            optimizer, scaler, device, use_amp, epoch, total_epochs,
            args.lambda_max, args.grad_accum_steps,
        )
        scheduler.step()

        va_loss, y_va, va_probs, _, dom_stats = evaluate_loader_cdann(model, val_loader, cls_criterion, device, use_amp)
        va_preds = va_probs.argmax(axis=1)

        m_all = compute_classification_metrics(y_va, va_preds, va_probs)
        m_non512 = compute_classification_metrics(y_va[val_non512_mask], va_preds[val_non512_mask], va_probs[val_non512_mask])
        m_512 = compute_classification_metrics(y_va[val_512_mask], va_preds[val_512_mask]) if val_512_mask.any() else {"macro_f1": 0.0}
        sgap = compute_shortcut_gap_metrics(y_va, va_preds, val_ds.is_512x512)

        cur_sel = float(m_non512["balanced_macro_f1"])
        score_window.append(cur_sel)
        ma_score = float(np.mean(score_window))
        ep_sec = time.time() - t_ep

        history.append(
            {
                "epoch": epoch,
                "phase": current_phase,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "grl_lambda": round(last_lam, 4),
                "train_loss": round(tr_loss, 5),
                "train_dom_loss": round(tr_dom_loss, 5),
                "train_acc": round(tr_acc, 4),
                "val_loss": round(va_loss, 5),
                "val_all_acc": m_all["accuracy"],
                "val_all_macro_f1": m_all["macro_f1"],
                "val_non512_bal_macro_f1": m_non512["balanced_macro_f1"],
                "val_non512_bal_macro_f1_ma": round(ma_score, 4),
                "val_non512_bal_acc": m_non512["balanced_accuracy"],
                "val_non512_drusen_f1": m_non512["per_class"]["DRUSEN"]["f1"],
                "val_non512_dme_f1": m_non512["per_class"]["DME"]["f1"],
                "delta_dme_recall": sgap["delta_dme_recall"],
                "delta_normal_recall": sgap["delta_normal_recall"],
                "val_dom_dme_bal_acc": dom_stats["val_dom_dme_bal_acc"],
                "val_dom_norm_bal_acc": dom_stats["val_dom_norm_bal_acc"],
                "epoch_sec": round(ep_sec, 1),
            }
        )

        improved = ma_score > best_ma_score + 1e-4
        if improved:
            best_ma_score = ma_score
            best_epoch = epoch
            no_improve = 0
            # Strip training-only CDANN heads when saving inference-clean best checkpoint
            inf_state = {k: v for k, v in model.state_dict().items() if not k.startswith("domain_head_")}
            torch.save(
                {
                    "run_id": run_id,
                    "model_type": "RetinaLayerCDANN",
                    "backbone": args.backbone,
                    "version": args.version,
                    "flags": vflags,
                    "embed_dim": args.embed_dim,
                    "dropout": args.dropout,
                    "mean": mean,
                    "std": std,
                    "input_size": input_size,
                    "class_order": CLASS_ORDER,
                    "seed": args.seed,
                    "epoch": epoch,
                    "best_ma_score": best_ma_score,
                    "model_state": inf_state,
                    "full_model_state": model.state_dict(),
                },
                best_ckpt_path,
            )
        else:
            if epoch > head_epochs:
                no_improve += 1

        elapsed_total = elapsed_prior + (time.time() - t_start)
        torch.save(
            {
                "epoch": epoch,
                "phase": current_phase,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
                "history": history,
                "best_ma_score": best_ma_score,
                "best_epoch": best_epoch,
                "no_improve": no_improve,
                "elapsed_sec": elapsed_total,
            },
            last_ckpt_path,
        )

        star = " *BEST*" if improved else ""
        dom_msg = f" | domAcc(DME/N)={dom_stats['val_dom_dme_bal_acc']:.2f}/{dom_stats['val_dom_norm_bal_acc']:.2f} lam={last_lam:.2f}" if model.use_cdann else ""
        print(
            f"Ep {epoch:02d}/{total_epochs:02d} [{current_phase:4s}] ({ep_sec:5.1f}s) | "
            f"tr={tr_loss:.4f} va={va_loss:.4f} | val_non512 BalF1={cur_sel:.4f} (MA={ma_score:.4f}) "
            f"BalAcc={m_non512['balanced_accuracy']:.4f} DRUSEN={m_non512['per_class']['DRUSEN']['f1']:.3f} "
            f"ΔDME_rec={sgap['delta_dme_recall']:+.3f}{dom_msg}{star}",
            flush=True,
        )

        if epoch > head_epochs and no_improve >= patience:
            print(f"[Original] Early stopping triggered at epoch {epoch}.", flush=True)
            break

    # Restore best weights & evaluate validation
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["full_model_state"])
    _, y_va, va_probs, va_logits, best_dom_stats = evaluate_loader_cdann(model, val_loader, cls_criterion, device, use_amp)
    va_preds = va_probs.argmax(axis=1)

    val_all_best = compute_classification_metrics(y_va, va_preds, va_probs)
    val_non512_best = compute_classification_metrics(y_va[val_non512_mask], va_preds[val_non512_mask], va_probs[val_non512_mask])
    val_512_best = compute_classification_metrics(y_va[val_512_mask], va_preds[val_512_mask]) if val_512_mask.any() else {"macro_f1": 0.0}
    shortcut_gap = compute_shortcut_gap_metrics(y_va, va_preds, val_ds.is_512x512)
    val_non512_ci = bootstrap_macro_f1_ci(
        y_va[val_non512_mask], va_preds[val_non512_mask], n_bootstrap=200 if args.smoke_test else 1000, seed=args.seed
    )

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(run_metrics_dir / "history.csv", index=False)
    np.savez_compressed(
        run_metrics_dir / "val_outputs.npz",
        y_true=y_va,
        logits=va_logits,
        probs=va_probs,
        is_512x512=val_ds.is_512x512,
    )
    plot_training_curves(hist_df, best_epoch, f"RetinaLayer-{args.version}", run_curves_dir / f"{run_id}_curves.png")

    train_time_total = round(elapsed_prior + (time.time() - t_start), 2)
    model_size_mb = round(best_ckpt_path.stat().st_size / (1024 * 1024), 3)
    trainable_final = sum(p.numel() for p in model.parameters() if p.requires_grad)

    summary = {
        "run_id": run_id,
        "model_type": "RetinaLayerCDANN",
        "backbone": args.backbone,
        "version": args.version,
        "flags": vflags,
        "lambda_max": args.lambda_max,
        "seed": args.seed,
        "tuned": args.tuned,
        "gpu": gpu_name,
        "epochs_budget": total_epochs,
        "epochs_trained": len(history),
        "best_epoch": best_epoch,
        "params_inference": inf_params,
        "params_total_with_cdann": tot_params,
        "model_size_mb": model_size_mb,
        "train_time_sec": train_time_total,
        "val_all": val_all_best,
        "val_non512": val_non512_best,
        "val_non512_bootstrap_95ci": val_non512_ci,
        "val_512": val_512_best,
        "shortcut_gap_metrics": shortcut_gap,
        "cdann_val_domain_stats": best_dom_stats,
    }
    with open(run_metrics_dir / "val_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if not args.smoke_test:
        append_result_row(
            {
                "run_id": run_id,
                "model_name": f"RetinaLayer-CDANN ({args.backbone}, {args.version})",
                "model_family": "Original_Model",
                "protocol": "clean_option_A",
                "tuned": args.tuned,
                "seed": args.seed,
                "input_size": f"{input_size}x{input_size}",
                "params_total": inf_params,
                "params_trainable": trainable_final,
                "epochs_budget": total_epochs,
                "epochs_trained": len(history),
                "best_epoch": best_epoch,
                "batch_size": args.batch_size * args.grad_accum_steps,
                "optimizer": "AdamW",
                "lr": args.lr,
                "loss_fn": f"weighted_ce+cdann(lam={args.lambda_max})" if model.use_cdann else "weighted_ce",
                "train_time_sec": train_time_total,
                "model_size_mb": model_size_mb,
                "val_all_macro_f1": val_all_best["macro_f1"],
                "val_all_bal_acc": val_all_best["balanced_accuracy"],
                "val_non512_bal_macro_f1": val_non512_best["balanced_macro_f1"],
                "val_non512_macro_f1": val_non512_best["macro_f1"],
                "val_non512_bal_acc": val_non512_best["balanced_accuracy"],
                "val_non512_dme_f1": val_non512_best["per_class"]["DME"]["f1"],
                "val_512_macro_f1": val_512_best["macro_f1"],
                "delta_dme_recall_512_vs_non512": shortcut_gap["delta_dme_recall"],
                "delta_normal_recall_512_vs_non512": shortcut_gap["delta_normal_recall"],
                "val_non512_dme_normal_2cls_f1": shortcut_gap["val_non512_dme_normal_2cls_f1"],
                "notes": f"GPU={gpu_name}; inf_params={inf_params}; val_non512 CI [{val_non512_ci['bal_macro_f1_ci_low']}, {val_non512_ci['bal_macro_f1_ci_high']}]",
            },
            csv_path=args.results_csv,
        )

    print(
        f"\n=== [Done] {run_id} | best_epoch={best_epoch} | val_non512 BalMacroF1={val_non512_best['balanced_macro_f1']:.4f} "
        f"| ΔDME_rec={shortcut_gap['delta_dme_recall']:+.4f} | ΔNORM_rec={shortcut_gap['delta_normal_recall']:+.4f} | time={train_time_total:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
