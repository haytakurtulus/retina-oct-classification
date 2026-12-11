"""
Stage 9: Standalone Single-Image Inference CLI (CPU-Ready, Zero Training-Data Dependency)
Project: Kermany Retina OCT Classification

Usage:
  python predict.py path/to/retina_oct.jpeg
  python predict.py path/to/retina_oct.jpeg --checkpoint outputs/checkpoints/best_final_model.pt --json

Runs cleanly on CPU by default using only the saved model checkpoint (which bundles
architecture metadata, class names, normalization mean/std, input resolution, and
optional calibration temperature).
DISCLAIMER: For educational and research purposes only — NOT a clinical decision tool.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.factory import build_model
from models.retinalayer_cdann import RetinaLayerCDANN

DEFAULT_CKPT = ROOT_DIR / "outputs" / "checkpoints" / "best_final_model.pt"


def preprocess_single_oct(image_path: Path, input_size: int, mean: List[float], std: List[float]) -> torch.Tensor:
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Görüntü okunamadı veya geçersiz dosya: {image_path}")
    resized = cv2.resize(gray, (input_size, input_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    normed = (rgb - mean_arr) / std_arr
    chw = np.transpose(normed, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0)


def load_saved_model(ckpt_path: Path, device: torch.device):
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Model dosyası bulunamadı: {ckpt_path}\n"
            "En iyi modeli --checkpoint parametresiyle belirtin veya README.md adımlarını izleyin."
        )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_order: List[str] = list(ckpt.get("class_order", ["CNV", "DME", "DRUSEN", "NORMAL"]))
    input_size = int(ckpt.get("input_size", 224))
    temperature = float(ckpt.get("temperature", 1.0))

    if ckpt.get("model_type") == "RetinaLayerCDANN":
        flags = dict(ckpt["flags"])
        flags["use_cdann"] = False  # Training-only adversary discarded at inference
        model = RetinaLayerCDANN(
            backbone_key=ckpt["backbone"],
            num_classes=len(class_order),
            embed_dim=int(ckpt.get("embed_dim", 256)),
            dropout=float(ckpt.get("dropout", 0.1)),
            pretrained=False,
            **flags,
        )
        model.load_state_dict(ckpt["model_state"], strict=True)
        mean, std = list(ckpt["mean"]), list(ckpt["std"])
        model_label = (
            f"RetinaLayer-Net ({ckpt['backbone']}, {ckpt['version']})"
            if ckpt["version"] == "v2_msfpf_rlsa"
            else f"RetinaLayer ({ckpt['backbone']}, {ckpt['version']})"
        )
    else:
        mkey = ckpt["model_key"]
        model, _ = build_model(mkey, num_classes=len(class_order), pretrained=False)
        model.load_state_dict(ckpt["model_state"], strict=True)
        mean, std = list(ckpt["model_meta"]["mean"]), list(ckpt["model_meta"]["std"])
        model_label = mkey

    model = model.to(device).eval()
    return model, class_order, input_size, mean, std, temperature, model_label


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="VS02 Kermany Retina OCT — Tek Görüntü Tahmin Aracı (CPU uyumlu)."
    )
    parser.add_argument("image_path", type=str, help="Tahmin yapılacak OCT görüntüsünün dosya yolu.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CKPT),
        help="Kaydedilmiş en iyi model (.pt) yolu.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Çalıştırma donanımı (varsayılan: cpu).",
    )
    parser.add_argument("--json", action="store_true", help="Çıktıyı JSON biçiminde yazdır.")
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    img_path = Path(args.image_path)
    ckpt_path = Path(args.checkpoint)

    model, class_order, input_size, mean, std, temperature, model_label = load_saved_model(ckpt_path, device)
    x = preprocess_single_oct(img_path, input_size, mean, std).to(device)
    logits = model(x) / temperature
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred_idx = int(np.argmax(probs))
    pred_class = class_order[pred_idx]
    confidence = float(probs[pred_idx])

    probs_dict: Dict[str, float] = {cls: round(float(p), 6) for cls, p in zip(class_order, probs)}

    if args.json:
        print(
            json.dumps(
                {
                    "image": str(img_path),
                    "model": model_label,
                    "device": str(device),
                    "temperature": temperature,
                    "predicted_class": pred_class,
                    "confidence": round(confidence, 6),
                    "probabilities": probs_dict,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    print("=" * 60)
    print(f"Model           : {model_label}")
    print(f"Görüntü         : {img_path}")
    print(f"Donanım         : {device} (T={temperature:.3f})")
    print(f"Tahmin Edilen   : {pred_class} (Güven: {confidence * 100:.2f}%)")
    print("-" * 60)
    print("Sınıf Olasılıkları:")
    for cls, p in sorted(probs_dict.items(), key=lambda kv: -kv[1]):
        bar = "#" * int(round(p * 30))
        print(f"  {cls:8s}: {p * 100:6.2f}%  {bar}")
    print("=" * 60)
    print("UYARI: Yalnızca eğitim/araştırma amaçlıdır; klinik tanı aracı değildir.")


if __name__ == "__main__":
    main()
