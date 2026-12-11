"""
Stage 4+: Unified Colab-First & Local-GPU PyTorch Training Engine
Dataset: VS02 Kermany Retina OCT (Frozen Leak-Free Splits)

Key Engineering & Scientific Guarantees:
1. 100% deterministic seeding (Python, NumPy, PyTorch, CUDA).
2. Two-stage transfer learning (frozen feature extractor -> unfrozen top stages)
   and end-to-end training for from-scratch CNNs.
3. Consistent AMP (fp16) across all models + automatic per-epoch checkpointing
   (`last_checkpoint.pt`) for instant resume after Google Colab disconnects.
4. Primary checkpoint & early-stopping selection strictly on smoothed (3-epoch MA)
   class-balanced `val_non512` Macro-F1 (matching balanced test prior, immune to
   the 512x512 DME/NORMAL shortcut). Also logs `val_non512_bal_acc`, `val_all`, `val_512`.
5. Test split is NEVER touched during training (`--evaluate-test` disabled by default;
   use dedicated single-shot `src/evaluate_test.py` after all selections finish).
6. Automatically generates 300 dpi train/val loss & accuracy curves and logs a
   standardized row to `results.csv`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import warnings
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Ensure `src/` is on sys.path whether invoked as `python src/train.py` or from notebooks
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import OCTDataset, build_transforms
from metrics_utils import (
    CLASS_ORDER,
    append_result_row,
    bootstrap_macro_f1_ci,
    compute_classification_metrics,
    compute_shortcut_gap_metrics,
    softmax_np,
)
from models.factory import (
    MODEL_REGISTRY,
    build_model,
    count_parameters,
    freeze_backbone_keep_head,
    unfreeze_top_layers_for_finetuning,
)

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional per-class alpha weights."""

    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("alpha", alpha if alpha is not None else torch.ones(4))
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        at = self.alpha.to(logits.device).gather(0, targets)
        loss = -at * ((1.0 - pt) ** self.gamma) * log_pt
        return loss.mean()


def compute_class_weights_from_labels(labels: np.ndarray, num_classes: int = 4) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = len(labels) / (num_classes * counts)
    # Normalize so mean weight == 1.0
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def build_loss(loss_name: str, train_labels: np.ndarray, label_smoothing: float, focal_gamma: float, device: torch.device) -> nn.Module:
    cls_weights = compute_class_weights_from_labels(train_labels).to(device)
    if loss_name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=label_smoothing)
    if loss_name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if loss_name == "focal":
        return FocalLoss(alpha=cls_weights, gamma=focal_gamma).to(device)
    raise ValueError(f"Unknown loss_fn: {loss_name}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_accum_steps: int = 1,
    freeze_bn: bool = False,
) -> Tuple[float, float]:
    model.train()
    if freeze_bn:
        for mod in model.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                params = list(mod.parameters())
                if params and all(not p.requires_grad for p in params):
                    mod.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    optimizer.zero_grad(set_to_none=True)

    for step, (images, targets) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets) / grad_accum_steps

        scaler.scale(loss).backward()
        if step % grad_accum_steps == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        bs = targets.size(0)
        running_loss += float(loss.item() * grad_accum_steps) * bs
        preds = logits.argmax(dim=1)
        correct += int((preds == targets).sum().item())
        total += bs

    return running_loss / max(1, total), correct / max(1, total)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    running_loss = 0.0
    total = 0
    all_logits: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)
        bs = targets.size(0)
        running_loss += float(loss.item()) * bs
        total += bs
        all_logits.append(logits.float().cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    probs_np = softmax_np(logits_np)
    return running_loss / max(1, total), targets_np, probs_np, logits_np


def plot_training_curves(history_df: pd.DataFrame, best_epoch: int, model_label: str, out_path: Path) -> None:
    """Save publication-ready 300 dpi loss, accuracy & val_non512 selection curves."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=300)
    epochs = history_df["epoch"].to_numpy()

    # 1. Loss curve
    axes[0].plot(epochs, history_df["train_loss"], "-o", markersize=3.5, label="Eğitim (Train)", color="#1f77b4")
    axes[0].plot(epochs, history_df["val_loss"], "--s", markersize=3.5, label="Doğrulama (Val)", color="#ff7f0e")
    axes[0].axvline(best_epoch, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"En İyi Epoch ({best_epoch})")
    axes[0].set_title(f"{model_label} — Kayıp (Loss)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # 2. Accuracy curve
    axes[1].plot(epochs, history_df["train_acc"], "-o", markersize=3.5, label="Eğitim Acc", color="#1f77b4")
    axes[1].plot(epochs, history_df["val_all_acc"], "--s", markersize=3.5, label="Val_all Acc", color="#ff7f0e")
    axes[1].plot(epochs, history_df["val_non512_bal_acc"], "-.^", markersize=3.5, label="Val_non512 BalAcc", color="#9467bd")
    axes[1].axvline(best_epoch, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"En İyi Epoch ({best_epoch})")
    axes[1].set_title(f"{model_label} — Doğruluk (Accuracy)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Skor")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    # 3. Primary selection curve (val_non512 Balanced Macro-F1 + MA)
    axes[2].plot(epochs, history_df["val_non512_bal_macro_f1"], "-o", markersize=3.5, label="Val_non512 BalMacroF1", color="#d62728")
    axes[2].plot(epochs, history_df["val_non512_bal_macro_f1_ma"], "-", linewidth=2.2, label="3-Epoch Hareketli Ort.", color="#2ca02c")
    axes[2].plot(epochs, history_df["val_all_macro_f1"], ":d", markersize=3.0, label="Val_all MacroF1", color="#7f7f7f")
    axes[2].axvline(best_epoch, color="#2ca02c", linestyle=":", linewidth=1.5)
    axes[2].set_title(f"{model_label} — Model Seçim Ölçütü", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro-F1")
    axes[2].set_ylim(0, 1.02)
    axes[2].legend(fontsize=8)
    axes[2].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Stage-4+ model on VS02 Kermany Retina OCT.")
    parser.add_argument("--model", type=str, required=True, choices=sorted(MODEL_REGISTRY.keys()))
    parser.add_argument("--config", type=str, default="configs/base.json")
    parser.add_argument("--run-id", type=str, default="")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--loss", type=str, default=None, choices=["weighted_ce", "ce", "focal"])
    parser.add_argument("--lr", type=float, default=None, help="Override main/FT learning rate.")
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--input-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override total epochs (scratch or FT stage).")
    parser.add_argument("--head-epochs", type=int, default=None, help="Override frozen-head warmup epochs.")
    parser.add_argument("--full-unfreeze", action="store_true", help="Unfreeze entire backbone during Phase 2 (control/tuned).")
    parser.add_argument("--tuned", type=str, default="no", choices=["no", "yes"])
    parser.add_argument("--train-csv", type=str, default="splits/train.csv")
    parser.add_argument("--val-csv", type=str, default="splits/val.csv")
    parser.add_argument("--data-root", type=str, default="", help="Override image root dir (e.g., /content/OCT2017 on Colab).")
    parser.add_argument("--cache-dir", type=str, default="", help="Optional memmap cache dir built by prepare_data.py (4-6x faster I/O).")
    parser.add_argument("--output-dir", type=str, default="", help="Override output root (e.g., Drive folder on Colab).")
    parser.add_argument("--results-csv", type=str, default="results.csv")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet download (for offline unit tests only).")
    parser.add_argument("--no-amp", action="store_true", help="Force fp32 training (e.g. for fp16-sensitive backbones like efficientnet_b3).")
    parser.add_argument("--drop-last", action="store_true", help="Drop final tiny trailing batch (prevents BN running_var collapse on 2-sample tail).")
    parser.add_argument("--freeze-bn", action="store_true", help="Keep frozen backbone BatchNorm layers in eval() mode during training.")
    parser.add_argument("--smoke-test", action="store_true", help="Fast 1-epoch 256-sample sanity check.")
    parser.add_argument("--resume", action="store_true", help="Resume from last_checkpoint.pt if present.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = json.load(f)

    seed = args.seed if args.seed is not None else int(cfg["seed"])
    loss_name = args.loss if args.loss is not None else str(cfg["loss_fn"])
    batch_size = args.batch_size if args.batch_size is not None else int(cfg["batch_size"])
    grad_accum = args.grad_accum_steps if args.grad_accum_steps is not None else int(cfg.get("grad_accum_steps", 1))
    input_size = args.input_size if args.input_size is not None else int(cfg["input_size"])
    dropout = args.dropout if args.dropout is not None else float(cfg["dropout"])
    label_smoothing = args.label_smoothing if args.label_smoothing is not None else float(cfg["label_smoothing"])
    num_workers = args.num_workers if args.num_workers is not None else int(cfg["num_workers"])
    data_root = args.data_root or str(cfg.get("data_root_override", ""))
    output_root = Path(args.output_dir or str(cfg.get("output_dir", "outputs")))

    run_id = args.run_id or f"{args.model}_{loss_name}_seed{seed}"
    if args.smoke_test:
        run_id = f"smoke_{args.model}_seed{seed}"

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and bool(cfg.get("amp", True)) and device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    print(f"=== [Train] run_id={run_id} | model={args.model} | device={gpu_name} | amp={use_amp} | seed={seed} ===", flush=True)

    # Build model & get its exact normalization mean/std
    model, model_meta = build_model(
        model_key=args.model,
        num_classes=int(cfg["num_classes"]),
        dropout=dropout,
        pretrained=not args.no_pretrained,
        train_pixel_mean=tuple(cfg["train_pixel_mean"]),
        train_pixel_std=tuple(cfg["train_pixel_std"]),
    )
    model = model.to(device)
    is_pretrained = bool(model_meta["is_pretrained"])

    # Build Datasets & DataLoaders
    train_tf = build_transforms(input_size, model_meta["mean"], model_meta["std"], is_train=True)
    eval_tf = build_transforms(input_size, model_meta["mean"], model_meta["std"], is_train=False)

    max_tr = 256 if args.smoke_test else None
    max_va = 256 if args.smoke_test else None

    tr_cache = None
    va_cache = None
    if args.cache_dir:
        cdir = Path(args.cache_dir)
        tr_stem = Path(args.train_csv).stem
        cand_tr = cdir / f"{tr_stem}_256.npy"
        cand_va = cdir / "val_224.npy"
        if cand_tr.exists():
            tr_cache = cand_tr
            print(f"[Train] Using fast memmap train cache: {tr_cache}", flush=True)
        if cand_va.exists():
            va_cache = cand_va
            print(f"[Train] Using fast memmap val cache:   {va_cache}", flush=True)

    train_ds = OCTDataset(args.train_csv, transform=train_tf, data_root_override=data_root, cache_npy_path=tr_cache, max_samples=max_tr, seed=seed)
    val_ds = OCTDataset(args.val_csv, transform=eval_tf, data_root_override=data_root, cache_npy_path=va_cache, max_samples=max_va, seed=seed)

    if args.smoke_test:
        num_workers = 0

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=bool(args.drop_last),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(2, num_workers),
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )

    criterion = build_loss(
        loss_name=loss_name,
        train_labels=train_ds.labels,
        label_smoothing=label_smoothing,
        focal_gamma=float(cfg["focal_gamma"]),
        device=device,
    )

    # Epoch budget
    if args.smoke_test:
        head_epochs = 1 if is_pretrained else 0
        ft_epochs = 1
    elif is_pretrained:
        head_epochs = args.head_epochs if args.head_epochs is not None else int(cfg["epochs_transfer_head"])
        ft_epochs = args.epochs if args.epochs is not None else int(cfg["epochs_transfer_ft"])
    else:
        head_epochs = 0
        ft_epochs = args.epochs if args.epochs is not None else int(cfg["epochs_scratch"])

    total_epochs = head_epochs + ft_epochs
    lr_head = float(cfg["lr_transfer_head"])
    lr_main = args.lr if args.lr is not None else (float(cfg["lr_transfer_ft"]) if is_pretrained else float(cfg["lr_scratch"]))
    weight_decay = args.weight_decay if args.weight_decay is not None else float(cfg["weight_decay"])
    patience = int(cfg["early_stopping_patience"])
    ma_window = int(cfg["ma_window"])

    run_metrics_dir = output_root / "metrics" / run_id
    run_ckpt_dir = output_root / "checkpoints" / run_id
    run_curves_dir = output_root / "figures" / "curves"
    run_metrics_dir.mkdir(parents=True, exist_ok=True)
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_curves_dir.mkdir(parents=True, exist_ok=True)

    last_ckpt_path = run_ckpt_dir / "last_checkpoint.pt"
    best_ckpt_path = run_ckpt_dir / "best_model.pt"

    # Helper to configure optimizer & scheduler per phase
    def make_phase_optim(phase: str, phase_epochs: int) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        if phase == "head":
            freeze_backbone_keep_head(model)
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=lr_head, weight_decay=weight_decay)
        elif phase == "ft":
            if args.full_unfreeze:
                for p in model.parameters():
                    p.requires_grad = True
            else:
                unfreeze_top_layers_for_finetuning(model, args.model)
            head_params, body_params = [], []
            for n, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if any(k in n for k in ("fc", "classifier", "head")):
                    head_params.append(p)
                else:
                    body_params.append(p)
            param_groups = []
            if body_params:
                param_groups.append({"params": body_params, "lr": lr_main})
            if head_params:
                param_groups.append({"params": head_params, "lr": lr_main * 3.0})
            opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
        else:
            for p in model.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW(model.parameters(), lr=lr_main, weight_decay=weight_decay)

        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, phase_epochs), eta_min=lr_main * 0.01)
        return opt, sched

    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    start_epoch = 1
    history: List[Dict[str, Any]] = []
    best_ma_score = -1.0
    best_epoch = 1
    no_improve_epochs = 0
    elapsed_prior = 0.0
    score_window: deque[float] = deque(maxlen=ma_window)

    # Optional resume after Colab disconnect
    current_phase = "head" if head_epochs > 0 else ("scratch" if not is_pretrained else "ft")
    optimizer, scheduler = make_phase_optim(current_phase, head_epochs if current_phase == "head" else ft_epochs)

    if args.resume and last_ckpt_path.exists():
        print(f"[Train] Resuming from {last_ckpt_path}...", flush=True)
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        start_epoch = int(ckpt["epoch"]) + 1
        current_phase = ckpt["phase"]
        rem_phase_ep = head_epochs if current_phase == "head" else ft_epochs
        optimizer, scheduler = make_phase_optim(current_phase, rem_phase_ep)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        history = ckpt["history"]
        best_ma_score = float(ckpt["best_ma_score"])
        best_epoch = int(ckpt["best_epoch"])
        no_improve_epochs = int(ckpt["no_improve_epochs"])
        elapsed_prior = float(ckpt.get("elapsed_sec", 0.0))
        for h in history[-ma_window:]:
            score_window.append(float(h["val_non512_bal_macro_f1"]))
        print(f"  Resumed at epoch {start_epoch} (best_epoch={best_epoch}, best_ma={best_ma_score:.4f})", flush=True)

    params_total, params_trainable = count_parameters(model)
    print(f"[Train] Phase='{current_phase}' | params_total={params_total:,} | params_trainable={params_trainable:,}", flush=True)

    t_run_start = time.time()
    val_non512_mask = ~val_ds.is_512x512
    val_512_mask = val_ds.is_512x512

    for epoch in range(start_epoch, total_epochs + 1):
        # Transition from Phase 1 (frozen head) -> Phase 2 (fine-tuning)
        if is_pretrained and head_epochs > 0 and epoch == head_epochs + 1 and current_phase == "head":
            current_phase = "ft"
            optimizer, scheduler = make_phase_optim("ft", ft_epochs)
            params_total, params_trainable = count_parameters(model)
            no_improve_epochs = 0  # Reset patience when unfreezing backbone
            print(f"\n[Train] >>> Entering Phase 2 Fine-Tuning (unfrozen top stages, trainable={params_trainable:,}) <<<", flush=True)

        t_ep = time.time()
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_amp, grad_accum, freeze_bn=bool(args.freeze_bn)
        )
        scheduler.step()

        va_loss, y_va, va_probs, _ = evaluate_loader(model, val_loader, criterion, device, use_amp)
        va_preds = va_probs.argmax(axis=1)

        m_all = compute_classification_metrics(y_va, va_preds, va_probs)
        m_non512 = compute_classification_metrics(
            y_va[val_non512_mask], va_preds[val_non512_mask], va_probs[val_non512_mask]
        )
        m_512 = (
            compute_classification_metrics(y_va[val_512_mask], va_preds[val_512_mask])
            if val_512_mask.any()
            else {"macro_f1": 0.0}
        )

        cur_sel = float(m_non512["balanced_macro_f1"])
        score_window.append(cur_sel)
        ma_score = float(np.mean(score_window))
        cur_lr = float(optimizer.param_groups[0]["lr"])
        ep_sec = time.time() - t_ep

        row_hist = {
            "epoch": epoch,
            "phase": current_phase,
            "lr": cur_lr,
            "train_loss": round(tr_loss, 5),
            "train_acc": round(tr_acc, 4),
            "val_loss": round(va_loss, 5),
            "val_all_acc": m_all["accuracy"],
            "val_all_macro_f1": m_all["macro_f1"],
            "val_all_bal_acc": m_all["balanced_accuracy"],
            "val_non512_bal_macro_f1": m_non512["balanced_macro_f1"],
            "val_non512_bal_macro_f1_ma": round(ma_score, 4),
            "val_non512_macro_f1": m_non512["macro_f1"],
            "val_non512_bal_acc": m_non512["balanced_accuracy"],
            "val_non512_dme_f1": m_non512["per_class"]["DME"]["f1"],
            "val_non512_drusen_f1": m_non512["per_class"]["DRUSEN"]["f1"],
            "val_512_macro_f1": m_512["macro_f1"],
            "epoch_sec": round(ep_sec, 1),
        }
        history.append(row_hist)

        improved = ma_score > best_ma_score + 1e-4
        if improved:
            best_ma_score = ma_score
            best_epoch = epoch
            no_improve_epochs = 0
            torch.save(
                {
                    "run_id": run_id,
                    "model_key": args.model,
                    "model_meta": model_meta,
                    "input_size": input_size,
                    "class_order": CLASS_ORDER,
                    "seed": seed,
                    "epoch": epoch,
                    "best_ma_score": best_ma_score,
                    "model_state": model.state_dict(),
                },
                best_ckpt_path,
            )
        else:
            if epoch > head_epochs:
                no_improve_epochs += 1

        # Always save resumable last checkpoint
        elapsed_total = elapsed_prior + (time.time() - t_run_start)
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
                "no_improve_epochs": no_improve_epochs,
                "elapsed_sec": elapsed_total,
            },
            last_ckpt_path,
        )

        star = " *BEST*" if improved else ""
        print(
            f"Ep {epoch:02d}/{total_epochs:02d} [{current_phase:7s}] ({ep_sec:5.1f}s) | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | va_loss={va_loss:.4f} | "
            f"val_non512 BalMacroF1={cur_sel:.4f} (MA={ma_score:.4f}) BalAcc={m_non512['balanced_accuracy']:.4f} "
            f"DRUSEN={m_non512['per_class']['DRUSEN']['f1']:.3f} DME={m_non512['per_class']['DME']['f1']:.3f} | "
            f"val_all F1={m_all['macro_f1']:.4f}{star}",
            flush=True,
        )

        if epoch > head_epochs and no_improve_epochs >= patience:
            print(f"[Train] Early stopping triggered at epoch {epoch} (patience={patience}).", flush=True)
            break

    # Final validation evaluation using RESTORED BEST WEIGHTS
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    _, y_va, va_probs, va_logits = evaluate_loader(model, val_loader, criterion, device, use_amp)
    va_preds = va_probs.argmax(axis=1)

    val_all_best = compute_classification_metrics(y_va, va_preds, va_probs)
    val_non512_best = compute_classification_metrics(
        y_va[val_non512_mask], va_preds[val_non512_mask], va_probs[val_non512_mask]
    )
    val_512_best = (
        compute_classification_metrics(y_va[val_512_mask], va_preds[val_512_mask])
        if val_512_mask.any()
        else {"macro_f1": 0.0}
    )
    shortcut_gap = compute_shortcut_gap_metrics(y_va, va_preds, val_ds.is_512x512)
    val_non512_ci = bootstrap_macro_f1_ci(
        y_va[val_non512_mask], va_preds[val_non512_mask], n_bootstrap=200 if args.smoke_test else 1000, seed=seed
    )

    # Save history CSV, best val probabilities (for ensembling/temperature scaling later!), curves & JSON
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(run_metrics_dir / "history.csv", index=False)
    np.savez_compressed(
        run_metrics_dir / "val_outputs.npz",
        y_true=y_va,
        logits=va_logits,
        probs=va_probs,
        is_512x512=val_ds.is_512x512,
    )
    plot_training_curves(hist_df, best_epoch, args.model, run_curves_dir / f"{run_id}_curves.png")

    train_time_total = round(elapsed_prior + (time.time() - t_run_start), 2)
    model_size_mb = round(best_ckpt_path.stat().st_size / (1024 * 1024), 3)
    params_total, params_trainable = count_parameters(model)

    val_summary = {
        "run_id": run_id,
        "model_key": args.model,
        "model_family": model_meta["family"],
        "seed": seed,
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "input_size": input_size,
        "batch_size": batch_size,
        "loss_fn": loss_name,
        "lr_main": lr_main,
        "epochs_budget": int(total_epochs),
        "epochs_trained": int(len(history)),
        "best_epoch": int(best_epoch),
        "tuned": args.tuned,
        "full_unfreeze": bool(args.full_unfreeze),
        "params_total": params_total,
        "params_trainable_final": params_trainable,
        "model_size_mb": model_size_mb,
        "train_time_sec": train_time_total,
        "val_all": val_all_best,
        "val_non512": val_non512_best,
        "val_non512_bootstrap_95ci": val_non512_ci,
        "val_512": val_512_best,
        "shortcut_gap_metrics": shortcut_gap,
    }
    with open(run_metrics_dir / "val_summary.json", "w", encoding="utf-8") as f:
        json.dump(val_summary, f, indent=2, ensure_ascii=False)

    if not args.smoke_test:
        append_result_row(
            {
                "run_id": run_id,
                "model_name": args.model,
                "model_family": model_meta["family"],
                "protocol": "clean_option_A",
                "tuned": args.tuned,
                "seed": seed,
                "input_size": f"{input_size}x{input_size}",
                "params_total": params_total,
                "params_trainable": params_trainable,
                "epochs_budget": total_epochs,
                "epochs_trained": len(history),
                "best_epoch": best_epoch,
                "batch_size": batch_size * grad_accum,
                "optimizer": "AdamW",
                "lr": lr_main,
                "loss_fn": loss_name,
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
                "notes": f"GPU={gpu_name}; val_non512 BalMacroF1 95% CI [{val_non512_ci['bal_macro_f1_ci_low']}, {val_non512_ci['bal_macro_f1_ci_high']}]",
            },
            csv_path=args.results_csv,
        )

    print(
        f"\n=== [Done] {run_id} | best_epoch={best_epoch} | "
        f"val_non512 BalMacroF1={val_non512_best['balanced_macro_f1']:.4f} "
        f"(95% CI [{val_non512_ci['bal_macro_f1_ci_low']:.4f}, {val_non512_ci['bal_macro_f1_ci_high']:.4f}]) | "
        f"BalAcc={val_non512_best['balanced_accuracy']:.4f} | time={train_time_total:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
