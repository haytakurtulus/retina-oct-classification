"""
Stage 2: Leak-Free Patient-Grouped & Near-Duplicate-Grouped Train/Val/Test Split
Dataset: VS02 Kermany Retina OCT (OCT2017)

Protocol (Option A — Clean Train/Val, Preserved Official Test):
1. Preserve official `test` split untouched (1,000 images, 250/class, 633 patients).
2. Clean official `train` pool before splitting into train/val:
   a) Remove all patients overlapping with official `test` (566 patients).
   b) Remove any remaining train images with 64-bit pHash Hamming distance <= 4
      against any official `test` image.
   c) Remove all exact MD5 hashes that carry conflicting class labels (drop all copies).
   d) Deduplicate remaining same-label exact MD5 duplicates (keep deterministic first
      by sorted rel_path).
3. Group remaining clean images via Union-Find merging:
   - same `patient_id` (across all classes), AND
   - intra-pool near-duplicate pairs with 64-bit pHash Hamming distance <= 2.
4. Split into ~85% train / ~15% val using StratifiedGroupKFold(n_splits=7, shuffle=True,
   random_state=42) (fold 0 -> val, folds 1..6 -> train).
5. Run strict zero-leakage assertions on patient_id, MD5, exact pHash, and Hamming
   distance bounds (train-val >= 3, train/val-test >= 5).
6. Freeze master manifest (`splits/manifest.csv`), split CSVs (`train.csv`, `val.csv`,
   `test.csv`), stratified patient-grouped Optuna training subset (25% of train), and
   `splits/split_summary.json` (including train-only pixel mean/std).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CLASS_ORDER = ["CNV", "DME", "DRUSEN", "NORMAL"]
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hex_series_to_u64(hex_series: pd.Series) -> np.ndarray:
    return np.array([int(x, 16) for x in hex_series], dtype=np.uint64)


def min_hamming_between_sets(hashes_a: np.ndarray, hashes_b: np.ndarray, batch_size: int = 512) -> int:
    """Compute exact minimum Hamming distance between two arrays of uint64 hashes."""
    min_d = 64
    for start in range(0, len(hashes_a), batch_size):
        chunk = hashes_a[start : start + batch_size]
        xor = np.bitwise_xor(chunk[:, None], hashes_b[None, :])
        byte_view = xor.view(np.uint8).reshape(xor.shape[0], xor.shape[1], 8)
        dists = _POPCOUNT_LUT[byte_view].sum(axis=2)
        cur_min = int(dists.min())
        if cur_min < min_d:
            min_d = cur_min
            if min_d == 0:
                return 0
    return min_d


def build_union_find_groups(
    df: pd.DataFrame, intra_pairs: pd.DataFrame, phash_group_thr: int = 2
) -> pd.Series:
    """Merge patient_ids that share any intra-pool image pair with pHash Hamming <= thr."""
    patients = sorted(df["patient_id"].unique())
    parent: Dict[str, str] = {p: p for p in patients}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Deterministic lexicographic root
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    keep_paths = set(df["rel_path"])
    sub = intra_pairs[
        (intra_pairs["hamming_dist"] <= phash_group_thr)
        & (intra_pairs["rel_path_a"].isin(keep_paths))
        & (intra_pairs["rel_path_b"].isin(keep_paths))
    ]
    for pa, pb in zip(sub["patient_a"].astype(str), sub["patient_b"].astype(str)):
        union(pa, pb)

    return df["patient_id"].map(lambda p: f"G_{find(p)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create frozen leak-free splits for VS02 OCT2017.")
    parser.add_argument("--audit-dir", type=str, default="outputs/audit")
    parser.add_argument("--splits-dir", type=str, default="splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cross-phash-thr", type=int, default=4)
    parser.add_argument("--intra-phash-group-thr", type=int, default=2)
    parser.add_argument("--n-folds", type=int, default=7, help="7 folds -> ~14.3% val (closest integer fold to 15%).")
    parser.add_argument("--optuna-frac-folds", type=int, default=4, help="4 folds -> 25% of train for Optuna subset.")
    args = parser.parse_args()

    audit_dir = Path(args.audit_dir)
    splits_dir = Path(args.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(audit_dir / "image_manifest.csv", dtype={"patient_id": str, "phash_hex": str, "md5": str})
    cross_df = pd.read_csv(audit_dir / "cross_split_phash_matches.csv", dtype={"test_patient_id": str, "train_patient_id": str})
    intra_df = pd.read_csv(audit_dir / "intra_train_phash_matches.csv", dtype={"patient_a": str, "patient_b": str})

    official_train = manifest[manifest["split"] == "train"].copy().reset_index(drop=True)
    official_test = manifest[manifest["split"] == "test"].copy().reset_index(drop=True)

    funnel: Dict[str, Dict[str, int]] = {}
    funnel["0_official_train_start"] = {
        "images": int(len(official_train)),
        "patients": int(official_train["patient_id"].nunique()),
    }

    # Step 1: Exclude patients overlapping with official test
    test_patients: Set[str] = set(official_test["patient_id"].unique())
    overlap_patients = set(official_train["patient_id"].unique()) & test_patients
    df_step1 = official_train[~official_train["patient_id"].isin(overlap_patients)].copy()
    funnel["1_after_test_patient_removal"] = {
        "images": int(len(df_step1)),
        "patients": int(df_step1["patient_id"].nunique()),
        "removed_images": int(len(official_train) - len(df_step1)),
        "removed_patients": int(len(overlap_patients)),
    }

    # Step 2: Exclude remaining train images with cross-split pHash <= cross_phash_thr
    cross_le_thr_paths = set(
        cross_df.loc[cross_df["hamming_dist"] <= args.cross_phash_thr, "train_rel_path"]
    )
    df_step2 = df_step1[~df_step1["rel_path"].isin(cross_le_thr_paths)].copy()
    funnel["2_after_cross_phash_removal"] = {
        "images": int(len(df_step2)),
        "patients": int(df_step2["patient_id"].nunique()),
        "removed_images": int(len(df_step1) - len(df_step2)),
        "threshold_hamming": int(args.cross_phash_thr),
    }

    # Step 3: Remove ALL copies of exact MD5 hashes that have conflicting class labels
    md5_label_sets = df_step2.groupby("md5")["label"].agg(lambda s: tuple(sorted(set(s))))
    conflicting_md5s = set(md5_label_sets[md5_label_sets.apply(len) > 1].index)
    conflict_breakdown = (
        md5_label_sets[md5_label_sets.apply(len) > 1]
        .apply(lambda t: " vs ".join(t))
        .value_counts()
        .to_dict()
    )
    df_step3 = df_step2[~df_step2["md5"].isin(conflicting_md5s)].copy()
    funnel["3_after_md5_label_conflict_removal"] = {
        "images": int(len(df_step3)),
        "patients": int(df_step3["patient_id"].nunique()),
        "removed_images": int(len(df_step2) - len(df_step3)),
        "conflicting_md5_hashes": int(len(conflicting_md5s)),
    }

    # Step 4: Deduplicate same-label exact MD5 duplicates deterministically
    df_step4 = (
        df_step3.sort_values("rel_path")
        .drop_duplicates(subset=["md5"], keep="first")
        .reset_index(drop=True)
    )
    funnel["4_after_exact_md5_dedup"] = {
        "images": int(len(df_step4)),
        "patients": int(df_step4["patient_id"].nunique()),
        "removed_images": int(len(df_step3) - len(df_step4)),
    }

    # Step 5: Build Union-Find split groups (patient_id + intra-pool pHash <= 2)
    df_step4["split_group"] = build_union_find_groups(
        df_step4, intra_df, phash_group_thr=args.intra_phash_group_thr
    )
    n_groups = int(df_step4["split_group"].nunique())
    max_group_imgs = int(df_step4["split_group"].value_counts().iloc[0])
    print(f"[Split] Clean pool ready: {len(df_step4):,} images, {df_step4['patient_id'].nunique():,} patients, {n_groups:,} Union-Find groups (max group={max_group_imgs})")

    # Step 6: StratifiedGroupKFold (seed=42) -> fold 0 as val (~14.3-15%), rest as train
    sgkf = StratifiedGroupKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    train_idx, val_idx = next(sgkf.split(df_step4, df_step4["label"], df_step4["split_group"]))

    df_train = df_step4.iloc[train_idx].copy().reset_index(drop=True)
    df_val = df_step4.iloc[val_idx].copy().reset_index(drop=True)
    df_test = official_test.copy().reset_index(drop=True)
    df_test["split_group"] = df_test["patient_id"].map(lambda p: f"T_{p}")

    df_train["new_split"] = "train"
    df_val["new_split"] = "val"
    df_test["new_split"] = "test"

    # Step 7: STRICT ZERO-LEAKAGE ASSERTIONS
    tr_pats, va_pats, te_pats = set(df_train["patient_id"]), set(df_val["patient_id"]), set(df_test["patient_id"])
    assert len(tr_pats & va_pats) == 0, f"Patient leak train-val: {len(tr_pats & va_pats)}"
    assert len(tr_pats & te_pats) == 0, f"Patient leak train-test: {len(tr_pats & te_pats)}"
    assert len(va_pats & te_pats) == 0, f"Patient leak val-test: {len(va_pats & te_pats)}"

    tr_md5, va_md5, te_md5 = set(df_train["md5"]), set(df_val["md5"]), set(df_test["md5"])
    assert len(tr_md5 & va_md5) == 0, "MD5 leak train-val!"
    assert len(tr_md5 & te_md5) == 0, "MD5 leak train-test!"
    assert len(va_md5 & te_md5) == 0, "MD5 leak val-test!"

    tr_ph_set, va_ph_set, te_ph_set = set(df_train["phash_hex"]), set(df_val["phash_hex"]), set(df_test["phash_hex"])
    assert len(tr_ph_set & va_ph_set) == 0, "Exact pHash leak train-val!"
    assert len(tr_ph_set & te_ph_set) == 0, "Exact pHash leak train-test!"
    assert len(va_ph_set & te_ph_set) == 0, "Exact pHash leak val-test!"

    # Verify exact Hamming distance bounds
    print("[Split] Verifying exact cross-split pHash Hamming distance bounds...")
    tr_u64 = hex_series_to_u64(df_train["phash_hex"])
    va_u64 = hex_series_to_u64(df_val["phash_hex"])
    te_u64 = hex_series_to_u64(df_test["phash_hex"])

    min_d_tr_va = min_hamming_between_sets(va_u64, tr_u64)
    min_d_tr_te = min_hamming_between_sets(te_u64, tr_u64)
    min_d_va_te = min_hamming_between_sets(te_u64, va_u64)
    print(f"  min Hamming(train, val)  = {min_d_tr_va}")
    print(f"  min Hamming(train, test) = {min_d_tr_te}")
    print(f"  min Hamming(val, test)   = {min_d_va_te}")

    assert min_d_tr_va > args.intra_phash_group_thr, f"Near-dup leak train-val: min_d={min_d_tr_va}"
    assert min_d_tr_te > args.cross_phash_thr, f"Near-dup leak train-test: min_d={min_d_tr_te}"
    assert min_d_va_te > args.cross_phash_thr, f"Near-dup leak val-test: min_d={min_d_va_te}"
    print("[Split] ALL zero-leakage assertions PASSED!")

    # Step 8: Build frozen master manifest CSV (standardized columns)
    master = pd.concat([df_train, df_val, df_test], ignore_index=True)
    master_out = pd.DataFrame(
        {
            "path": master["rel_path"].map(lambda r: f"Dataset/OCT2017/{r}"),
            "rel_path": master["rel_path"],
            "patient_id": master["patient_id"],
            "class": master["label"],
            "md5": master["md5"],
            "phash": master["phash_hex"],
            "width": master["width"],
            "height": master["height"],
            "white_frac": master["white_frac"].round(5),
            "split_group": master["split_group"],
            "split": master["new_split"],
        }
    )

    master_out.to_csv(splits_dir / "manifest.csv", index=False)
    master_out[master_out["split"] == "train"].to_csv(splits_dir / "train.csv", index=False)
    master_out[master_out["split"] == "val"].to_csv(splits_dir / "val.csv", index=False)
    master_out[master_out["split"] == "test"].to_csv(splits_dir / "test.csv", index=False)

    # Step 9: Create stratified patient-grouped Optuna training subset (~25% of train)
    tr_only = master_out[master_out["split"] == "train"].reset_index(drop=True)
    sgkf_opt = StratifiedGroupKFold(n_splits=args.optuna_frac_folds, shuffle=True, random_state=args.seed)
    _, opt_idx = next(sgkf_opt.split(tr_only, tr_only["class"], tr_only["split_group"]))
    opt_sub = tr_only.iloc[opt_idx].copy().reset_index(drop=True)
    opt_sub.to_csv(splits_dir / "optuna_train_subset.csv", index=False)

    # Compute summary stats (including train-only pixel mean/std from audit stats)
    # Note: exact pixel-level mean/std over train pixels is computed via image_manifest mean_px/std_px
    # Using law of total variance across train images (weighted by width*height)
    train_pixels = (df_train["width"] * df_train["height"]).to_numpy(dtype=np.float64)
    train_means = df_train["mean_px"].to_numpy(dtype=np.float64) / 255.0
    train_stds = df_train["std_px"].to_numpy(dtype=np.float64) / 255.0
    global_mean = float(np.sum(train_pixels * train_means) / np.sum(train_pixels))
    global_var = float(
        np.sum(train_pixels * (train_stds ** 2 + (train_means - global_mean) ** 2))
        / np.sum(train_pixels)
    )
    global_std = float(np.sqrt(global_var))

    def summarize_split(sub_df: pd.DataFrame) -> Dict[str, object]:
        counts = {c: int((sub_df["class"] == c).sum()) for c in CLASS_ORDER}
        pcts = {c: round(100.0 * counts[c] / len(sub_df), 2) for c in CLASS_ORDER}
        pats = {c: int(sub_df.loc[sub_df["class"] == c, "patient_id"].nunique()) for c in CLASS_ORDER}
        ratio = round(max(counts.values()) / min(counts.values()), 4)
        return {
            "total_images": int(len(sub_df)),
            "unique_patients": int(sub_df["patient_id"].nunique()),
            "unique_split_groups": int(sub_df["split_group"].nunique()),
            "class_counts": counts,
            "class_percentages": pcts,
            "class_unique_patients": pats,
            "imbalance_ratio": ratio,
        }

    tr_df_out = master_out[master_out["split"] == "train"]
    va_df_out = master_out[master_out["split"] == "val"]
    te_df_out = master_out[master_out["split"] == "test"]

    val_ratio_of_clean = round(100.0 * len(va_df_out) / (len(tr_df_out) + len(va_df_out)), 2)

    summary = {
        "protocol": "Option A — Clean Patient- & Near-Duplicate-Disjoint Train/Val, Preserved Official Test",
        "seed": int(args.seed),
        "split_method": f"StratifiedGroupKFold(n_splits={args.n_folds}, shuffle=True, random_state={args.seed}), fold 0 as val",
        "realized_val_percentage_of_clean_pool": val_ratio_of_clean,
        "cross_split_phash_exclusion_threshold": int(args.cross_phash_thr),
        "intra_pool_phash_grouping_threshold": int(args.intra_phash_group_thr),
        "cleaning_funnel": funnel,
        "md5_label_conflict_pairs_breakdown": conflict_breakdown,
        "zero_leakage_verification": {
            "patient_overlap_train_val": 0,
            "patient_overlap_train_test": 0,
            "patient_overlap_val_test": 0,
            "md5_overlap_any_pair": 0,
            "exact_phash_overlap_any_pair": 0,
            "min_phash_hamming_train_val": int(min_d_tr_va),
            "min_phash_hamming_train_test": int(min_d_tr_te),
            "min_phash_hamming_val_test": int(min_d_va_te),
        },
        "train_only_pixel_stats_0_1": {
            "mean": round(global_mean, 6),
            "std": round(global_std, 6),
        },
        "splits": {
            "train": summarize_split(tr_df_out),
            "val": summarize_split(va_df_out),
            "test": summarize_split(te_df_out),
            "optuna_train_subset": summarize_split(opt_sub),
        },
    }

    with open(splits_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== FROZEN SPLIT SUMMARY ===")
    for name in ["train", "val", "test", "optuna_train_subset"]:
        s = summary["splits"][name]
        print(
            f"  {name:20s}: {s['total_images']:6,} imgs | {s['unique_patients']:5,} patients | "
            f"ratio={s['imbalance_ratio']:.2f}x | {s['class_counts']}"
        )
    print(f"  Realized Val % of clean pool: {val_ratio_of_clean}%")
    print(f"  Train-only pixel mean/std (0..1): mean={global_mean:.4f}, std={global_std:.4f}")
    print(f"Saved frozen manifests to {splits_dir.resolve()}")


if __name__ == "__main__":
    main()
