"""
PyTorch Dataset & Clinically Valid OCT Transforms (Colab- & Local-Ready)
Dataset: VS02 Kermany Retina OCT (Frozen Leak-Free Splits)

Design rules:
- Grayscale OCT replicated cleanly to 3 channels.
- Pretrained models use their own ImageNet/timm mean & std; scratch CNNs use train-only
  pixel mean (0.18256) & std (0.215768).
- Train-only augmentations: RandomResizedCrop(scale=(0.80,1.0), ratio=(0.85,1.25)),
  HorizontalFlip (left/right eye symmetry), Rotate(+-10 deg, black border fill),
  mild brightness/contrast/gamma jitter (weakens scanner intensity shortcut).
- Vertical flip is STRICTLY FORBIDDEN (destroys anatomical retinal layer order).
- Validation & test use uniform direct resize (preserves wide-field peripheral lesions).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from metrics_utils import CLASS_TO_IDX

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    _HAS_ALBUMENTATIONS = True
except ImportError:
    _HAS_ALBUMENTATIONS = False
    from PIL import Image
    from torchvision import transforms as T


def build_transforms(
    input_size: int,
    mean: Sequence[float],
    std: Sequence[float],
    is_train: bool,
):
    """Build albumentations (preferred) or torchvision fallback transforms."""
    if _HAS_ALBUMENTATIONS:
        if is_train:
            return A.Compose(
                [
                    A.RandomResizedCrop(
                        size=(input_size, input_size),
                        scale=(0.80, 1.0),
                        ratio=(0.85, 1.25),
                        interpolation=cv2.INTER_AREA,
                        p=1.0,
                    ),
                    A.HorizontalFlip(p=0.5),
                    A.Rotate(
                        limit=10,
                        interpolation=cv2.INTER_LINEAR,
                        border_mode=cv2.BORDER_CONSTANT,
                        fill=0,
                        p=0.5,
                    ),
                    A.RandomBrightnessContrast(
                        brightness_limit=0.15,
                        contrast_limit=0.15,
                        p=0.5,
                    ),
                    A.RandomGamma(gamma_limit=(85, 115), p=0.3),
                    A.Normalize(mean=tuple(mean), std=tuple(std)),
                    ToTensorV2(),
                ]
            )
        return A.Compose(
            [
                A.Resize(height=input_size, width=input_size, interpolation=cv2.INTER_AREA),
                A.Normalize(mean=tuple(mean), std=tuple(std)),
                ToTensorV2(),
            ]
        )

    # Pure torchvision fallback (e.g., if albumentations is not installed yet)
    if is_train:
        return T.Compose(
            [
                T.RandomResizedCrop(input_size, scale=(0.80, 1.0), ratio=(0.85, 1.25)),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(degrees=10, fill=0),
                T.ColorJitter(brightness=0.15, contrast=0.15),
                T.ToTensor(),
                T.Normalize(mean=list(mean), std=list(std)),
            ]
        )
    return T.Compose(
        [
            T.Resize((input_size, input_size)),
            T.ToTensor(),
            T.Normalize(mean=list(mean), std=list(std)),
        ]
    )


class OCTDataset(Dataset):
    """Retina OCT Dataset reading from frozen split CSVs.

    Supports `data_root_override` for Google Colab / Kaggle where extracted data
    lives on fast local session disk (e.g., `/content/OCT2017`) while `rel_path`
    is `train/CNV/CNV-....jpeg`.
    """

    def __init__(
        self,
        csv_path: str | Path,
        transform,
        data_root_override: str = "",
        cache_npy_path: str | Path | None = None,
        max_samples: Optional[int] = None,
        seed: int = 42,
        return_domain: bool = False,
    ) -> None:
        df = pd.read_csv(csv_path, dtype={"patient_id": str})
        self._orig_indices = np.arange(len(df), dtype=np.int64)
        if max_samples is not None and max_samples < len(df):
            # Stratified deterministic subsample (for quick 1-epoch smoke tests only)
            parts = [
                g.sample(n=max(1, int(round(max_samples * len(g) / len(df)))), random_state=seed)
                for _, g in df.groupby("class")
            ]
            sub = pd.concat(parts)
            self._orig_indices = sub.index.to_numpy(dtype=np.int64)
            df = sub.reset_index(drop=True)
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.return_domain = return_domain
        self.data_root_override = Path(data_root_override) if data_root_override else None
        self.cache_npy_path = str(cache_npy_path) if cache_npy_path and Path(cache_npy_path).exists() else None
        self._mmap = None
        self.labels = self.df["class"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
        self.is_512x512 = ((self.df["width"] == 512) & (self.df["height"] == 512)).to_numpy(dtype=bool)
        self.res_str = (self.df["width"].astype(str) + "x" + self.df["height"].astype(str)).tolist()

        if self.data_root_override is not None:
            self.paths = [str(self.data_root_override / rp) for rp in self.df["rel_path"]]
        else:
            self.paths = self.df["path"].tolist()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if self.cache_npy_path is not None:
            if self._mmap is None:
                self._mmap = np.load(self.cache_npy_path, mmap_mode="r")
            gray = np.array(self._mmap[int(self._orig_indices[idx])], copy=True)
        else:
            path = self.paths[idx]
            gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise RuntimeError(f"Could not read OCT image: {path}")
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        if _HAS_ALBUMENTATIONS:
            tensor = self.transform(image=rgb)["image"]
        else:
            tensor = self.transform(Image.fromarray(rgb))

        if self.return_domain:
            return tensor, int(self.labels[idx]), int(self.is_512x512[idx])
        return tensor, int(self.labels[idx])
