"""
Stage 6: Hybrid / Ensemble Model (3 Distinct Model Families, Zero Metadata Inputs)
Dataset: VS02 Kermany Retina OCT (Frozen Leak-Free Splits)

Follows the pre-registered experimental protocol:
- Combines 3 genuinely distinct model families using image-derived logits/probabilities ONLY
  (zero image-size or metadata features to avoid shortcut leakage!):
  1. Original Model / CNN family: `RetinaLayer-CDANN` (convnext_tiny backbone)
  2. Vision Transformer family:   `swin_tiny`
  3. From-Scratch CNN family:     `scratch_dwcnn`
- Compares 3 fusion methods strictly on `val` (`val_non512_bal_macro_f1`):
  1. Simple unweighted probability average
  2. `val_non512`-optimized weighted probability average (simplex grid + Dirichlet search)
  3. Learned stacking MLP/Logistic meta-learner evaluated via **patient-grouped 5-fold
     cross-fitting on `val`**.
     Final meta-learner is refit on full `val` before single-shot `test` evaluation.
- Produces Hybrid Ablation Table (each member alone + all 3 fusion methods) & saves
  frozen ensemble configuration (`outputs/checkpoints/hybrid_ensemble_meta.joblib`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from metrics_utils import (
    CLASS_ORDER,
    bootstrap_macro_f1_ci,
    compute_classification_metrics,
    compute_shortcut_gap_metrics,
    softmax_np,
)


def load_val_outputs(run_id: str, metrics_dir: Path) -> Dict[str, np.ndarray]:
    npz_path = metrics_dir / run_id / "val_outputs.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing val_outputs.npz for {run_id}: {npz_path}")
    z = np.load(npz_path)
    return {
        "y_true": z["y_true"],
        "logits": z["logits"],
        "probs": z["probs"],
        "is_512x512": z["is_512x512"].astype(bool),
    }


def optimize_simplex_weights(
    probs_list: List[np.ndarray],
    y_true: np.ndarray,
    non512_mask: np.ndarray,
    step: float = 0.05,
) -> Tuple[List[float], float]:
    """Deterministic grid search over 3-simplex weights maximizing val_non512_bal_macro_f1."""
    assert len(probs_list) == 3, "Expected 3 member models for 3-simplex search."
    best_w = [1 / 3, 1 / 3, 1 / 3]
    best_score = -1.0
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, step), 4)
    y_sub = y_true[non512_mask]
    p_subs = [p[non512_mask] for p in probs_list]

    for w0 in grid:
        for w1 in grid:
            w2 = round(1.0 - w0 - w1, 4)
            if w2 < -1e-6:
                continue
            w2 = max(0.0, w2)
            comb = w0 * p_subs[0] + w1 * p_subs[1] + w2 * p_subs[2]
            preds = comb.argmax(axis=1)
            m = compute_classification_metrics(y_sub, preds)
            if m["balanced_macro_f1"] > best_score:
                best_score = m["balanced_macro_f1"]
                best_w = [float(w0), float(w1), float(w2)]
    return best_w, best_score


def cross_fit_stacking(
    X_logits: np.ndarray,
    y_true: np.ndarray,
    patient_groups: np.ndarray,
    non512_mask: np.ndarray,
    kind: str = "mlp",
    seed: int = 42,
) -> Tuple[np.ndarray, Any]:
    """Patient-grouped 5-fold cross-fitting on val to avoid stacking bias."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_probs = np.zeros((len(y_true), len(CLASS_ORDER)), dtype=np.float64)

    def _make_clf():
        if kind == "mlp":
            return Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=(16,),
                            activation="relu",
                            alpha=1.0,  # strong L2 regularization on val
                            max_iter=500,
                            early_stopping=False,
                            random_state=seed,
                        ),
                    ),
                ]
            )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.2,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )

    for tr_idx, va_idx in sgkf.split(X_logits, y_true, patient_groups):
        clf = _make_clf()
        clf.fit(X_logits[tr_idx], y_true[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X_logits[va_idx])

    # Refit final meta-learner on full val for single-shot test inference
    final_clf = _make_clf()
    final_clf.fit(X_logits, y_true)
    return oof_probs, final_clf


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6 Hybrid / Ensemble model optimization on val.")
    parser.add_argument(
        "--members",
        nargs=3,
        required=True,
        help="3 run_ids from 3 distinct families (e.g. orig_convnext_tiny_v3_full_cdann_seed42 tuned_swin_tiny_seed42 tuned_scratch_dwcnn_seed42).",
    )
    parser.add_argument("--metrics-dir", type=str, default="outputs/metrics")
    parser.add_argument("--val-csv", type=str, default="splits/val.csv")
    parser.add_argument("--out-dir", type=str, default="outputs/metrics/hybrid_ensemble")
    parser.add_argument("--ckpt-out", type=str, default="outputs/checkpoints/hybrid_ensemble_meta.joblib")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    metrics_dir = Path(args.metrics_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.ckpt_out).parent.mkdir(parents=True, exist_ok=True)

    val_df = pd.read_csv(args.val_csv, dtype={"patient_id": str})
    patient_groups = val_df["patient_id"].to_numpy()

    loaded = [load_val_outputs(rid, metrics_dir) for rid in args.members]
    y_true = loaded[0]["y_true"]
    is_512 = loaded[0]["is_512x512"]
    non512_mask = ~is_512
    for d in loaded[1:]:
        assert np.array_equal(y_true, d["y_true"]), "Validation label order mismatch across members!"

    probs_list = [d["probs"] for d in loaded]
    logits_concat = np.concatenate([d["logits"] for d in loaded], axis=1)  # (N, 12)

    def summarize(name: str, probs: np.ndarray) -> Dict[str, Any]:
        preds = probs.argmax(axis=1)
        m_all = compute_classification_metrics(y_true, preds, probs)
        m_non = compute_classification_metrics(y_true[non512_mask], preds[non512_mask], probs[non512_mask])
        ci = bootstrap_macro_f1_ci(y_true[non512_mask], preds[non512_mask], n_bootstrap=1000, seed=args.seed)
        sg = compute_shortcut_gap_metrics(y_true, preds, is_512)
        return {
            "name": name,
            "val_non512_bal_macro_f1": m_non["balanced_macro_f1"],
            "val_non512_bal_macro_f1_ci": [ci["bal_macro_f1_ci_low"], ci["bal_macro_f1_ci_high"]],
            "val_non512_bal_acc": m_non["balanced_accuracy"],
            "val_non512_drusen_f1": m_non["per_class"]["DRUSEN"]["f1"],
            "val_non512_dme_f1": m_non["per_class"]["DME"]["f1"],
            "val_all_macro_f1": m_all["macro_f1"],
            "shortcut_gap": sg,
        }

    ablation_rows: List[Dict[str, Any]] = []
    # Individual member models alone
    for rid, pr in zip(args.members, probs_list):
        ablation_rows.append(summarize(f"member:{rid}", pr))

    # Fusion 1: Simple unweighted probability average
    probs_simple = np.mean(probs_list, axis=0)
    ablation_rows.append(summarize("fusion1_simple_avg", probs_simple))

    # Fusion 2: Validation-optimized weighted probability average
    best_w, _ = optimize_simplex_weights(probs_list, y_true, non512_mask, step=0.05)
    probs_weighted = best_w[0] * probs_list[0] + best_w[1] * probs_list[1] + best_w[2] * probs_list[2]
    res_w = summarize("fusion2_weighted_avg", probs_weighted)
    res_w["weights"] = best_w
    ablation_rows.append(res_w)

    # Fusion 3a: Patient-grouped 5-fold cross-fitted Logistic Stacking
    oof_lr, final_lr = cross_fit_stacking(logits_concat, y_true, patient_groups, non512_mask, kind="logreg", seed=args.seed)
    ablation_rows.append(summarize("fusion3a_stacking_logreg_5fold", oof_lr))

    # Fusion 3b: Patient-grouped 5-fold cross-fitted MLP Stacking (1 hidden layer, strong L2)
    oof_mlp, final_mlp = cross_fit_stacking(logits_concat, y_true, patient_groups, non512_mask, kind="mlp", seed=args.seed)
    ablation_rows.append(summarize("fusion3b_stacking_mlp_5fold", oof_mlp))

    # Select winning fusion method strictly on val_non512_bal_macro_f1
    fusion_candidates = [r for r in ablation_rows if r["name"].startswith("fusion")]
    best_fusion = max(fusion_candidates, key=lambda r: r["val_non512_bal_macro_f1"])

    meta_artifact = {
        "members": list(args.members),
        "class_order": CLASS_ORDER,
        "selected_fusion": best_fusion["name"],
        "weighted_avg_weights": best_w,
        "stacking_logreg": final_lr,
        "stacking_mlp": final_mlp,
    }
    joblib.dump(meta_artifact, args.ckpt_out)

    summary = {
        "members": list(args.members),
        "selected_fusion": best_fusion["name"],
        "weighted_avg_weights": best_w,
        "ablation_table": ablation_rows,
    }
    with open(out_dir / "hybrid_val_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== STAGE 6 HYBRID / ENSEMBLE ABLATION TABLE (VAL_NON512) ===")
    for r in ablation_rows:
        ci = r["val_non512_bal_macro_f1_ci"]
        print(
            f"  {r['name']:46s} | BalMacroF1={r['val_non512_bal_macro_f1']:.4f} "
            f"[{ci[0]:.4f}, {ci[1]:.4f}] | BalAcc={r['val_non512_bal_acc']:.4f} | "
            f"DRUSEN={r['val_non512_drusen_f1']:.4f} | DME={r['val_non512_dme_f1']:.4f}"
        )
    print(f"\nSelected fusion method: {best_fusion['name']} (weights={best_w})")
    print(f"Saved frozen ensemble config to {args.ckpt_out}")


if __name__ == "__main__":
    main()
