"""
Stage 6 Original Model Architecture: RetinaLayer-CDANN
Dataset: VS02 Kermany Retina OCT (4 classes: CNV, DME, DRUSEN, NORMAL)

Scientifically motivated by Stage 1–4 empirical findings:
1. MS-FPF (Multi-Scale Focal-Peak Feature Fusion):
   - Extracts mid-resolution (14x14) and deep (7x7) backbone feature maps.
   - Applies learned Gated Avg+Max Pooling (preserving peak localized activations of
     tiny sub-RPE DRUSEN bumps and DME micro-cysts that GAP washes out).
2. RLSA (Anisotropic Retinal-Layer Strip Attention):
   - Tailored specifically to horizontal retinal OCT layer stratification (RNFL->RPE->Choroid).
   - Combines parallel depthwise horizontal (1x7) & vertical (7x1) strip convolutions
     with row-wise horizontal layer attention gating to separate RPE focal bumps
     (DRUSEN) from subretinal fluid / layer disruption (CNV, DME).
3. CDANN (Class-Conditional Binary Domain-Adversarial Learning via GRL):
   - Targets our Stage 2b shortcut finding: 512x512 format occurs ONLY in DME (74.5%)
     and NORMAL (23.5%) in train, and 0% in test.
   - Uses TWO separate lightweight domain heads (one for DME, one for NORMAL) behind a
     Gradient Reversal Layer (GRL) predicting binary format (512x512 vs non-512x512).
   - Training-only branch: discarded completely at inference -> ZERO extra inference
     parameters and ZERO latency overhead!

Supports all Design Iteration Versions (v0..v3) & 3 Independent Ablations via flags:
- v0 (baseline):    use_ms_fpf=False, use_rlsa=False, use_cdann=False
- v1 (+MS-FPF):     use_ms_fpf=True,  use_rlsa=False, use_cdann=False
- v2 (+RLSA):       use_ms_fpf=True,  use_rlsa=True,  use_cdann=False
- v3 (Full Model):  use_ms_fpf=True,  use_rlsa=True,  use_cdann=True
- Abl 1 (-CDANN):   use_ms_fpf=True,  use_rlsa=True,  use_cdann=False  (same arch as v2)
- Abl 2 (-RLSA):    use_ms_fpf=True,  use_rlsa=False, use_cdann=True
- Abl 3 (-MS-FPF):  use_ms_fpf=False, use_rlsa=True,  use_cdann=True
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class _GradReverseFn(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


class AnisotropicRetinalLayerStripAttention(nn.Module):
    """RLSA: Anisotropic (1x7 horizontal + 7x1 vertical) strip convs + row-wise layer gate.

    Designed for horizontally stratified OCT B-scans:
    - Horizontal 1x7 depthwise strip tracks continuous retinal boundaries (RPE, ELM, RNFL).
    - Vertical 7x1 depthwise strip detects vertical fluid columns, cysts, and RPE elevation.
    - Row-wise (horizontal-mean) attention emphasizes informative retinal depth bands
      and suppresses vitreous/choroid background rows.
    """

    def __init__(self, channels: int, strip_k: int = 7) -> None:
        super().__init__()
        pad = strip_k // 2
        self.h_conv = nn.Conv2d(
            channels, channels, kernel_size=(1, strip_k), padding=(0, pad), groups=channels, bias=False
        )
        self.v_conv = nn.Conv2d(
            channels, channels, kernel_size=(strip_k, 1), padding=(pad, 0), groups=channels, bias=False
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        # Row-wise (horizontal pooling) vertical-depth band gate: (B, C, H, 1)
        mid = max(32, channels // 4)
        self.row_gate = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=(3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        # Residual spatial scaling gate initialized near 0 for stable transfer fine-tuning
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_feat = self.h_conv(x)
        v_feat = self.v_conv(x)
        hv = self.fuse(torch.cat([h_feat, v_feat], dim=1))
        # Pool along horizontal axis (W) -> preserve vertical retinal layer profile (H)
        row_profile = hv.mean(dim=3, keepdim=True)  # (B, C, H, 1)
        attn = self.row_gate(row_profile)           # (B, C, H, 1)
        return x + self.gamma * (hv * attn)


class GatedFocalPeakPool(nn.Module):
    """Learnable per-channel gate blending Global Average Pooling & Global Max Pooling.

    GAP captures diffuse fluid / global layer curvature (CNV, NORMAL), while GMP
    preserves localized peak activations from tiny focal DRUSEN deposits or micro-cysts.
    """

    def __init__(self, in_ch: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, out_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.proj(x)
        gap = z.mean(dim=(2, 3))
        gmp = z.amax(dim=(2, 3))
        alpha = self.gate(torch.cat([gap, gmp], dim=1))
        return alpha * gmp + (1.0 - alpha) * gap


class RetinaLayerCDANN(nn.Module):
    """Original OCT Model: RetinaLayer-CDANN.

    Supported backbones:
    - 'densenet121': out_indices=(3, 4) -> mid (14x14, 1024 ch), deep (7x7, 1024 ch)
    - 'convnext_tiny': out_indices=(2, 3) -> mid (14x14, 384 ch), deep (7x7, 768 ch)
    """

    BACKBONE_SPECS: Dict[str, Dict[str, object]] = {
        "densenet121": {"timm_name": "densenet121", "out_indices": (3, 4)},
        "convnext_tiny": {"timm_name": "convnext_tiny", "out_indices": (2, 3)},
    }

    def __init__(
        self,
        backbone_key: str = "densenet121",
        num_classes: int = 4,
        embed_dim: int = 256,
        dropout: float = 0.25,
        pretrained: bool = True,
        use_ms_fpf: bool = True,
        use_rlsa: bool = True,
        use_cdann: bool = True,
    ) -> None:
        super().__init__()
        if backbone_key not in self.BACKBONE_SPECS:
            raise ValueError(f"Unsupported backbone '{backbone_key}'. Choose from {list(self.BACKBONE_SPECS)}")

        spec = self.BACKBONE_SPECS[backbone_key]
        self.backbone_key = backbone_key
        self.use_ms_fpf = use_ms_fpf
        self.use_rlsa = use_rlsa
        self.use_cdann = use_cdann

        self.backbone = timm.create_model(
            str(spec["timm_name"]),
            pretrained=pretrained,
            features_only=True,
            out_indices=tuple(spec["out_indices"]),
        )
        feat_channels: List[int] = self.backbone.feature_info.channels()
        mid_ch, deep_ch = feat_channels[0], feat_channels[1]

        # Lightweight 1x1 projections into shared 256-dim retinal feature space
        # (prevents parameter bloat in RLSA so ablations compare inductive bias fairly!)
        self.proj_deep = nn.Sequential(
            nn.Conv2d(deep_ch, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.SiLU(inplace=True),
        )
        # Component 2: Anisotropic Retinal-Layer Strip Attention on deep spatial map (256 ch)
        self.rlsa_deep = AnisotropicRetinalLayerStripAttention(embed_dim, strip_k=7) if use_rlsa else nn.Identity()

        # Component 1: Multi-Scale Focal-Peak Feature Fusion (mid 14x14 + deep 7x7)
        if use_ms_fpf:
            self.proj_mid = nn.Sequential(
                nn.Conv2d(mid_ch, embed_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(embed_dim),
                nn.SiLU(inplace=True),
            )
            self.rlsa_mid = AnisotropicRetinalLayerStripAttention(embed_dim, strip_k=7) if use_rlsa else nn.Identity()
            self.gate_mid = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.Sigmoid())
            self.gate_deep = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.Sigmoid())
            self.fusion = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.SiLU(inplace=True),
            )
            rep_dim = embed_dim
        else:
            # Simple GAP projection (v0 baseline or Ablation 3 without MS-FPF)
            self.simple_norm = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.SiLU(inplace=True),
            )
            rep_dim = embed_dim

        # Primary 4-class disease classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(rep_dim, num_classes),
        )

        # Component 3: Class-Conditional Binary Domain Heads (CDANN — training-only!)
        # Separate binary heads (512x512 vs non-512x512) for DME and NORMAL
        if use_cdann:
            self.domain_head_dme = nn.Sequential(
                nn.Linear(rep_dim, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.2),
                nn.Linear(64, 1),
            )
            self.domain_head_normal = nn.Sequential(
                nn.Linear(rep_dim, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.2),
                nn.Linear(64, 1),
            )
        else:
            self.domain_head_dme = None
            self.domain_head_normal = None

        self.data_config = timm.data.resolve_model_data_config(self.backbone)

    @staticmethod
    def _gated_pool(z: torch.Tensor, gate_layer: nn.Module) -> torch.Tensor:
        gap = z.mean(dim=(2, 3))
        gmp = z.amax(dim=(2, 3))
        alpha = gate_layer(torch.cat([gap, gmp], dim=1))
        return alpha * gmp + (1.0 - alpha) * gap

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        f_mid, f_deep = self.backbone(x)
        z_deep = self.rlsa_deep(self.proj_deep(f_deep))
        if self.use_ms_fpf:
            z_mid = self.rlsa_mid(self.proj_mid(f_mid))
            e_mid = self._gated_pool(z_mid, self.gate_mid)
            e_deep = self._gated_pool(z_deep, self.gate_deep)
            return self.fusion(torch.cat([e_mid, e_deep], dim=1))
        gap_deep = z_deep.mean(dim=(2, 3))
        return self.simple_norm(gap_deep)

    def forward(
        self,
        x: torch.Tensor,
        grl_lambda: float = 0.0,
        return_domain: bool = False,
    ):
        emb = self.extract_embedding(x)
        class_logits = self.classifier(emb)

        if not return_domain:
            return class_logits

        if not self.use_cdann or self.domain_head_dme is None or self.domain_head_normal is None:
            return class_logits, None, None

        rev_emb = grad_reverse(emb, grl_lambda)
        dom_dme_logit = self.domain_head_dme(rev_emb).squeeze(-1)
        dom_norm_logit = self.domain_head_normal(rev_emb).squeeze(-1)
        return class_logits, dom_dme_logit, dom_norm_logit

    def freeze_backbone(self) -> None:
        """Phase 1: Freeze ImageNet backbone, train all newly designed OCT modules & heads."""
        for p in self.parameters():
            p.requires_grad = True
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_top_backbone(self) -> None:
        """Phase 2: Unfreeze upper backbone stages + keep all OCT modules trainable."""
        self.freeze_backbone()
        if self.backbone_key == "densenet121":
            prefixes = ("features_denseblock3", "features_transition3", "features_denseblock4", "features_norm5")
        else:
            prefixes = ("stages_2", "stages_3")

        matched = 0
        for name, p in self.backbone.named_parameters():
            if any(pref in name for pref in prefixes):
                p.requires_grad = True
                matched += 1
        if matched == 0:
            for p in self.backbone.parameters():
                p.requires_grad = True

    def count_inference_parameters(self) -> int:
        """Count parameters active at inference (excludes training-only CDANN heads)."""
        total = 0
        for name, p in self.named_parameters():
            if name.startswith("domain_head_"):
                continue
            total += p.numel()
        return int(total)


VERSION_CONFIGS: Dict[str, Dict[str, bool]] = {
    "v0_baseline":     {"use_ms_fpf": False, "use_rlsa": False, "use_cdann": False},
    "v1_msfpf":        {"use_ms_fpf": True,  "use_rlsa": False, "use_cdann": False},
    "v2_rlsa_only":    {"use_ms_fpf": False, "use_rlsa": True,  "use_cdann": False},
    "v2_msfpf_rlsa":   {"use_ms_fpf": True,  "use_rlsa": True,  "use_cdann": False},
    "v3_full_cdann":   {"use_ms_fpf": True,  "use_rlsa": True,  "use_cdann": True},
    # Explicit 3 independent ablations (v2 == abl1_no_cdann)
    "abl1_no_cdann":   {"use_ms_fpf": True,  "use_rlsa": True,  "use_cdann": False},
    "abl2_no_rlsa":    {"use_ms_fpf": True,  "use_rlsa": False, "use_cdann": True},
    "abl3_no_msfpf":   {"use_ms_fpf": False, "use_rlsa": True,  "use_cdann": True},
}
