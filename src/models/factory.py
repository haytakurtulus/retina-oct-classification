"""
Unified Model Factory for All Stage 4 Neural Networks (Scratch, Transfer, Attention/ViT)
Project: VS02 Kermany Retina OCT

Mandatory 10 Stage-4 models (plus Stage 6 Original + Hybrid -> 12+ total):
- Scratch CNNs (2):     scratch_rescnn, scratch_dwcnn
- ImageNet Transfer (7): resnet50, densenet121, efficientnet_b0, efficientnet_b3,
                         mobilenetv3_large_100, convnext_tiny, inception_v3
- Attention / ViT (1):   swin_tiny_patch4_window7_224
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch.nn as nn

from models.scratch_cnns import ScratchDepthwiseCNN, ScratchResCNN

try:
    import timm
    _HAS_TIMM = True
except ImportError:
    _HAS_TIMM = False

MODEL_REGISTRY: Dict[str, Dict[str, object]] = {
    # 2 From-scratch CNNs
    "scratch_rescnn": {"family": "Scratch_CNN", "is_pretrained": False, "timm_name": None, "default_size": 224},
    "scratch_dwcnn": {"family": "Scratch_CNN", "is_pretrained": False, "timm_name": None, "default_size": 224},
    # 7 ImageNet Transfer Learning models
    "resnet50": {"family": "Transfer_CNN", "is_pretrained": True, "timm_name": "resnet50", "default_size": 224},
    "densenet121": {"family": "Transfer_CNN", "is_pretrained": True, "timm_name": "densenet121", "default_size": 224},
    "efficientnet_b0": {"family": "Transfer_CNN", "is_pretrained": True, "timm_name": "efficientnet_b0", "default_size": 224},
    "efficientnet_b3": {"family": "Transfer_CNN", "is_pretrained": True, "timm_name": "efficientnet_b3", "default_size": 224},
    "mobilenetv3_large_100": {"family": "Transfer_CNN", "is_pretrained": True, "timm_name": "mobilenetv3_large_100", "default_size": 224},
    "convnext_tiny": {"family": "Transfer_CNN", "is_pretrained": True, "timm_name": "convnext_tiny", "default_size": 224},
    "inception_v3": {"family": "Transfer_CNN", "is_pretrained": True, "timm_name": "inception_v3", "default_size": 224},
    "xception": {"family": "Transfer_CNN", "is_pretrained": True, "timm_name": "xception41.tf_in1k", "default_size": 224},
    # 1 Attention / Vision Transformer
    "swin_tiny": {"family": "Vision_Transformer", "is_pretrained": True, "timm_name": "swin_tiny_patch4_window7_224", "default_size": 224},
}


def build_model(
    model_key: str,
    num_classes: int = 4,
    dropout: float = 0.2,
    pretrained: bool = True,
    train_pixel_mean: Tuple[float, float, float] = (0.18256, 0.18256, 0.18256),
    train_pixel_std: Tuple[float, float, float] = (0.215768, 0.215768, 0.215768),
) -> Tuple[nn.Module, Dict[str, object]]:
    """Build model and return (model, meta_info) including exact normalization stats."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_key}'. Available: {sorted(MODEL_REGISTRY.keys())}")

    spec = MODEL_REGISTRY[model_key]
    if model_key == "scratch_rescnn":
        model = ScratchResCNN(num_classes=num_classes, dropout=dropout)
        meta = {
            "family": spec["family"],
            "is_pretrained": False,
            "mean": list(train_pixel_mean),
            "std": list(train_pixel_std),
        }
        return model, meta

    if model_key == "scratch_dwcnn":
        model = ScratchDepthwiseCNN(num_classes=num_classes, dropout=dropout)
        meta = {
            "family": spec["family"],
            "is_pretrained": False,
            "mean": list(train_pixel_mean),
            "std": list(train_pixel_std),
        }
        return model, meta

    if not _HAS_TIMM:
        raise ImportError("timm is required for pretrained models. Install with `pip install timm`.")

    timm_name = str(spec["timm_name"])
    model = timm.create_model(
        timm_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout,
    )
    data_cfg = timm.data.resolve_model_data_config(model)
    meta = {
        "family": spec["family"],
        "is_pretrained": True,
        "timm_name": timm_name,
        "mean": list(data_cfg["mean"]),
        "std": list(data_cfg["std"]),
    }
    return model, meta


def freeze_backbone_keep_head(model: nn.Module) -> None:
    """Phase 1 of transfer learning: freeze all backbone params, train classifier head only."""
    for p in model.parameters():
        p.requires_grad = False

    if hasattr(model, "get_classifier"):
        head = model.get_classifier()
        if isinstance(head, nn.Module):
            for p in head.parameters():
                p.requires_grad = True
            return

    # Fallback by parameter name
    for name, p in model.named_parameters():
        if any(k in name for k in ("fc", "classifier", "head")):
            p.requires_grad = True


def unfreeze_top_layers_for_finetuning(model: nn.Module, model_key: str) -> None:
    """Phase 2 of transfer learning: unfreeze selected top stages/blocks + classifier head.

    Per project spec (p.6): first train frozen feature extractor, then fine-tune
    selected upper layers (keeping early low-level stem filters frozen to prevent
    overfitting and preserve general edge representations).
    """
    freeze_backbone_keep_head(model)

    # Top-layer prefix rules per architecture family
    unfreeze_prefixes: Dict[str, List[str]] = {
        "resnet50": ["layer3", "layer4", "fc"],
        "densenet121": ["features.denseblock3", "features.transition3", "features.denseblock4", "features.norm5", "classifier"],
        "efficientnet_b0": ["blocks.4", "blocks.5", "blocks.6", "conv_head", "bn2", "classifier"],
        "efficientnet_b3": ["blocks.4", "blocks.5", "blocks.6", "conv_head", "bn2", "classifier"],
        "mobilenetv3_large_100": ["blocks.4", "blocks.5", "blocks.6", "conv_head", "classifier"],
        "convnext_tiny": ["stages.2", "stages.3", "head"],
        "inception_v3": ["Mixed_6", "Mixed_7", "fc"],
        "xception": ["blocks.8", "blocks.9", "blocks.10", "blocks.11", "blocks.12", "head.fc"],
        "swin_tiny": ["layers.2", "layers.3", "norm", "head"],
    }

    prefixes = unfreeze_prefixes.get(model_key, [])
    if not prefixes:
        for p in model.parameters():
            p.requires_grad = True
        return

    matched = 0
    for name, p in model.named_parameters():
        if any(name.startswith(pref) or f".{pref}" in name for pref in prefixes):
            p.requires_grad = True
            matched += 1
    if matched == 0:
        for p in model.parameters():
            p.requires_grad = True


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)
