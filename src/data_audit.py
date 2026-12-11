"""
Stage 1: Data Audit, Quality Inspection, Patient Leakage & pHash Near-Duplicate Scan
Dataset: VS02 Kermany Retina OCT (OCT2017)

Checks performed:
1. Archive / directory scan for corrupt, zero-byte, or non-image files (e.g., Thumbs.db).
2. Class distribution & imbalance ratio (largest / smallest class).
3. Patient ID parsing from filename (<CLASS>-<PATIENT_ID>-<IMG_NUM>.jpeg) and
   cross-split (train vs test) / multi-class patient overlap analysis.
4. Image resolution, color mode, and pixel intensity statistics + outlier detection.
5. Exact MD5 duplicate & 64-bit DCT pHash near-duplicate scan (intra-train & train-vs-test)
   using exact Multi-Index Hashing (6 bands -> 100% exact recall for Hamming <= 5).
6. Publication-ready (>= 300 dpi) figures for class distribution, sample images, and
   resolution/quality inspection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFile

# Keep strict decoding so truncated/corrupt files are caught during audit
ImageFile.LOAD_TRUNCATED_IMAGES = False

VALID_EXTS = {".jpeg", ".jpg", ".png", ".bmp", ".tif", ".tiff"}
FILENAME_PATTERN = re.compile(r"^([A-Z]+)-(\d+)-(\d+)$")
CLASS_ORDER = ["CNV", "DME", "DRUSEN", "NORMAL"]

# Precomputed popcount lookup table for 8-bit integers
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_phash64(gray_img: np.ndarray) -> int:
    """Compute standard 64-bit DCT-based perceptual hash (pHash).

    Steps:
    1. Resize grayscale image to 32x32 (INTER_AREA).
    2. Compute 2D Type-II DCT.
    3. Take top-left 8x8 low-frequency coefficients.
    4. Threshold against median of the 63 AC coefficients (excluding DC [0,0]).
    5. Pack 64 bits into an unsigned 64-bit integer.
    """
    resized = cv2.resize(gray_img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low_freq = dct[:8, :8].flatten()
    # Exclude DC component (index 0) when computing median threshold
    med = float(np.median(low_freq[1:]))
    bits = low_freq > med
    # Pack 64 bools into uint64
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def inspect_single_file(args: Tuple[str, str, str]) -> Dict[str, Any]:
    """Worker function to audit a single file."""
    file_path_str, split_name, class_name = args
    path = Path(file_path_str)
    fname = path.name
    ext = path.suffix.lower()

    rec: Dict[str, Any] = {
        "rel_path": f"{split_name}/{class_name}/{fname}",
        "abs_path": file_path_str,
        "split": split_name,
        "label": class_name,
        "filename": fname,
        "ext": ext,
        "file_bytes": 0,
        "is_valid_image": False,
        "error": "",
        "patient_id": "",
        "img_num": -1,
        "filename_class_prefix": "",
        "width": -1,
        "height": -1,
        "mode": "",
        "mean_px": np.nan,
        "std_px": np.nan,
        "white_frac": np.nan,
        "black_frac": np.nan,
        "md5": "",
        "phash_u64": 0,
        "phash_hex": "",
    }

    try:
        size = path.stat().st_size
        rec["file_bytes"] = size
        if size == 0:
            rec["error"] = "zero_byte_file"
            return rec
        if ext not in VALID_EXTS:
            rec["error"] = f"non_image_ext:{ext}"
            return rec

        # Parse patient ID from filename stem
        m = FILENAME_PATTERN.match(path.stem)
        if m:
            rec["filename_class_prefix"] = m.group(1)
            rec["patient_id"] = m.group(2)
            rec["img_num"] = int(m.group(3))

        # Exact byte MD5
        raw_bytes = path.read_bytes()
        rec["md5"] = hashlib.md5(raw_bytes).hexdigest()

        # Verify full decode with Pillow
        with Image.open(path) as pil_img:
            pil_img.load()
            rec["width"], rec["height"] = pil_img.size
            rec["mode"] = pil_img.mode
            gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)

        rec["mean_px"] = float(gray.mean())
        rec["std_px"] = float(gray.std())
        rec["white_frac"] = float((gray >= 250).mean())
        rec["black_frac"] = float((gray <= 5).mean())

        ph = compute_phash64(gray)
        rec["phash_u64"] = ph
        rec["phash_hex"] = f"{ph:016x}"
        rec["is_valid_image"] = True
    except Exception as exc:
        rec["error"] = f"decode_error:{type(exc).__name__}:{exc}"

    return rec


def hamming_distance_vectorized(h_val: np.uint64, arr: np.ndarray) -> np.ndarray:
    """Compute Hamming distances between one uint64 hash and a 1D uint64 array."""
    xor = np.bitwise_xor(arr, h_val)
    # View uint64 array as bytes (N, 8) and sum popcounts
    byte_view = xor.view(np.uint8).reshape(-1, 8)
    return _POPCOUNT_LUT[byte_view].sum(axis=1)


def find_near_duplicates_mih(
    hashes: np.ndarray, max_dist: int = 4
) -> List[Tuple[int, int, int]]:
    """Find all pairs (i < j) with Hamming distance <= max_dist using exact Multi-Index Hashing.

    For max_dist <= 5, splitting 64 bits into 6 bands (11, 11, 11, 11, 10, 10 bits)
    guarantees by the Pigeonhole Principle that any pair within Hamming distance <= 5
    matches identically in at least one band (100% exact recall).
    """
    assert max_dist <= 5, "6-band MIH is exact up to max_dist=5."
    # Band definitions: (shift, mask)
    bands = [
        (0, (1 << 11) - 1),
        (11, (1 << 11) - 1),
        (22, (1 << 11) - 1),
        (33, (1 << 11) - 1),
        (44, (1 << 10) - 1),
        (54, (1 << 10) - 1),
    ]

    # Deduplicate identical hashes first so huge exact-duplicate clusters don't explode buckets
    unique_hashes, inverse_idx = np.unique(hashes, return_inverse=True)
    hash_to_indices: Dict[int, List[int]] = defaultdict(list)
    for orig_idx, uniq_id in enumerate(inverse_idx):
        hash_to_indices[int(uniq_id)].append(orig_idx)

    pairs: List[Tuple[int, int, int]] = []

    # 1. Exact hash matches (distance = 0)
    for idx_list in hash_to_indices.values():
        if len(idx_list) > 1:
            for a_i in range(len(idx_list)):
                for b_i in range(a_i + 1, len(idx_list)):
                    pairs.append((idx_list[a_i], idx_list[b_i], 0))

    if max_dist == 0:
        return pairs

    # 2. Near matches (1 <= distance <= max_dist) among unique hashes
    n_uniq = len(unique_hashes)
    band_tables: List[Dict[int, List[int]]] = [defaultdict(list) for _ in bands]
    for u_idx, h in enumerate(unique_hashes):
        h_int = int(h)
        for b_id, (shift, mask) in enumerate(bands):
            key = (h_int >> shift) & mask
            band_tables[b_id][key].append(u_idx)

    checked_uniq_pairs = set()
    for u_idx in range(n_uniq):
        h_val = unique_hashes[u_idx]
        h_int = int(h_val)
        candidates = set()
        for b_id, (shift, mask) in enumerate(bands):
            key = (h_int >> shift) & mask
            for cand in band_tables[b_id][key]:
                if cand > u_idx:
                    candidates.add(cand)

        if not candidates:
            continue
        cand_arr = np.array(sorted(candidates), dtype=np.int64)
        dists = hamming_distance_vectorized(h_val, unique_hashes[cand_arr])
        hit_mask = (dists > 0) & (dists <= max_dist)
        for cand_u, d in zip(cand_arr[hit_mask], dists[hit_mask]):
            key_pair = (u_idx, int(cand_u))
            if key_pair in checked_uniq_pairs:
                continue
            checked_uniq_pairs.add(key_pair)
            d_int = int(d)
            for i in hash_to_indices[u_idx]:
                for j in hash_to_indices[int(cand_u)]:
                    lo, hi = (i, j) if i < j else (j, i)
                    pairs.append((lo, hi, d_int))

    return pairs


def find_cross_split_near_duplicates(
    train_hashes: np.ndarray, test_hashes: np.ndarray, max_dist: int = 6
) -> List[Tuple[int, int, int]]:
    """Exact vectorized search between test hashes and train hashes."""
    hits: List[Tuple[int, int, int]] = []
    for test_idx, h_val in enumerate(test_hashes):
        dists = hamming_distance_vectorized(h_val, train_hashes)
        match_train_idxs = np.where(dists <= max_dist)[0]
        for tr_idx in match_train_idxs:
            hits.append((int(test_idx), int(tr_idx), int(dists[tr_idx])))
    return hits


def plot_class_distribution(df_valid: pd.DataFrame, out_path: Path) -> None:
    """Generate publication-ready class distribution bar chart (>=300 dpi)."""
    splits = sorted(df_valid["split"].unique())
    fig, axes = plt.subplots(1, len(splits), figsize=(6 * len(splits), 4.8), dpi=300)
    if len(splits) == 1:
        axes = [axes]

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    hatches = ["", "//", "..", "xx"]

    for ax, sp in zip(axes, splits):
        sub = df_valid[df_valid["split"] == sp]
        counts = [int((sub["label"] == c).sum()) for c in CLASS_ORDER]
        patients = [int(sub.loc[sub["label"] == c, "patient_id"].nunique()) for c in CLASS_ORDER]
        total = sum(counts)
        bars = ax.bar(CLASS_ORDER, counts, color=colors, edgecolor="black", linewidth=0.8)
        for bar, h in zip(bars, hatches):
            bar.set_hatch(h)

        for bar, cnt, pat in zip(bars, counts, patients):
            pct = 100.0 * cnt / total if total else 0.0
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(counts) * 0.015,
                f"{cnt:,}\n({pct:.1f}%)\n[{pat:,} hasta]",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ratio = max(counts) / min(counts) if min(counts) > 0 else float("inf")
        ax.set_title(
            f"Resmî '{sp}' Bölmesi (n = {total:,}, Oran = {ratio:.2f}x)",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Retina OCT Sınıfı", fontsize=10)
        ax.set_ylabel("Görüntü Sayısı", fontsize=10)
        ax.set_ylim(0, max(counts) * 1.22)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_sample_oct_images(df_valid: pd.DataFrame, out_path: Path, seed: int = 42) -> None:
    """Plot 3 representative images per class from official train split."""
    rng = np.random.default_rng(seed)
    tr = df_valid[df_valid["split"] == "train"]
    fig, axes = plt.subplots(4, 3, figsize=(10.5, 11.5), dpi=300)

    for row_idx, cls in enumerate(CLASS_ORDER):
        cls_df = tr[tr["label"] == cls]
        # Pick 3 distinct patients
        unique_pats = cls_df["patient_id"].unique()
        chosen_pats = rng.choice(unique_pats, size=min(3, len(unique_pats)), replace=False)
        for col_idx, pat in enumerate(chosen_pats):
            row = cls_df[cls_df["patient_id"] == pat].iloc[0]
            img = cv2.imread(row["abs_path"], cv2.IMREAD_GRAYSCALE)
            ax = axes[row_idx, col_idx]
            ax.imshow(img, cmap="gray")
            ax.set_title(
                f"{cls} | Hasta: {row['patient_id']}\n{row['width']}x{row['height']} px",
                fontsize=9,
            )
            ax.axis("off")

    fig.suptitle(
        "VS02 Kermany Retina OCT — Resmî Eğitim Kümesinden Sınıf Başına Örnek Görüntüler",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_dimensions_and_quality(df_valid: pd.DataFrame, out_path: Path) -> None:
    """Plot resolution distribution and quality artifact examples (e.g., white-border rotations)."""
    tr = df_valid[df_valid["split"] == "train"]
    fig = plt.figure(figsize=(12, 8), dpi=300)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0])

    # Top-left: Top 10 resolutions bar chart
    ax_res = fig.add_subplot(gs[0, :2])
    res_series = tr["width"].astype(str) + "x" + tr["height"].astype(str)
    top_res = res_series.value_counts().head(10)
    bars = ax_res.barh(top_res.index[::-1], top_res.values[::-1], color="#2b5c8f", edgecolor="black")
    for b in bars:
        ax_res.text(
            b.get_width() + top_res.max() * 0.01,
            b.get_y() + b.get_height() / 2.0,
            f"{int(b.get_width()):,}",
            va="center",
            fontsize=8.5,
        )
    ax_res.set_title("En Sık Görülen 10 Görüntü Çözünürlüğü (Eğitim Kümesi)", fontsize=10.5, fontweight="bold")
    ax_res.set_xlabel("Görüntü Sayısı", fontsize=9.5)
    ax_res.set_xlim(0, top_res.max() * 1.15)
    ax_res.grid(axis="x", linestyle="--", alpha=0.4)

    # Top-right: White-border fraction histogram (OCT rotation artifacts)
    ax_wh = fig.add_subplot(gs[0, 2])
    ax_wh.hist(tr["white_frac"], bins=30, color="#d95f02", edgecolor="black", alpha=0.85)
    ax_wh.set_yscale("log")
    ax_wh.set_title("Beyaz Kenar (Piksel >= 250) Oranı\n(Log Ölçek)", fontsize=10, fontweight="bold")
    ax_wh.set_xlabel("Beyaz Piksel Oranı", fontsize=9.5)
    ax_wh.set_ylabel("Görüntü Sayısı (log)", fontsize=9.5)
    ax_wh.grid(True, linestyle="--", alpha=0.4)

    # Bottom row: 3 quality/outlier examples (highest white border, lowest contrast, smallest area)
    ex_high_white = tr.sort_values("white_frac", ascending=False).iloc[0]
    ex_low_std = tr.sort_values("std_px", ascending=True).iloc[0]
    ex_smallest = tr.assign(area=tr["width"] * tr["height"]).sort_values("area", ascending=True).iloc[0]

    examples = [
        (ex_high_white, f"Yüksek Beyaz Kenar ({ex_high_white['white_frac']*100:.1f}%)\n{ex_high_white['filename']}"),
        (ex_low_std, f"Düşük Kontrast (std={ex_low_std['std_px']:.1f})\n{ex_low_std['filename']}"),
        (ex_smallest, f"En Küçük Boyut ({ex_smallest['width']}x{ex_smallest['height']})\n{ex_smallest['filename']}"),
    ]
    for col_idx, (row, title) in enumerate(examples):
        ax = fig.add_subplot(gs[1, col_idx])
        img = cv2.imread(row["abs_path"], cv2.IMREAD_GRAYSCALE)
        ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Audit for VS02 Kermany Retina OCT.")
    parser.add_argument("--data-root", type=str, default="Dataset/OCT2017")
    parser.add_argument("--out-dir", type=str, default="outputs/audit")
    parser.add_argument("--fig-dir", type=str, default="outputs/figures")
    parser.add_argument("--phash-threshold", type=int, default=4, help="Hamming distance threshold for near-duplicates (<=5).")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = parser.parse_args()

    t0 = time.time()
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    fig_dir = Path(args.fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root.resolve()}")

    # 1. Discover all files under data_root
    top_level = sorted([p.name for p in data_root.iterdir()])
    tasks: List[Tuple[str, str, str]] = []
    stray_files: List[str] = []

    for split_dir in sorted(data_root.iterdir()):
        if not split_dir.is_dir():
            stray_files.append(str(split_dir.relative_to(data_root)))
            continue
        split_name = split_dir.name
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                stray_files.append(str(cls_dir.relative_to(data_root)))
                continue
            cls_name = cls_dir.name
            for f in cls_dir.iterdir():
                if f.is_file():
                    tasks.append((str(f), split_name, cls_name))
                else:
                    stray_files.append(str(f.relative_to(data_root)))

    print(f"[Audit] Top-level entries: {top_level}")
    print(f"[Audit] Total files discovered: {len(tasks):,} (stray non-class entries: {len(stray_files)})")
    print(f"[Audit] Inspecting images with {args.workers} workers...")

    records: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, rec in enumerate(ex.map(inspect_single_file, tasks, chunksize=256), 1):
            records.append(rec)
            if idx % 20000 == 0 or idx == len(tasks):
                print(f"  Processed {idx:,} / {len(tasks):,} files ({time.time() - t0:.1f}s)")

    df = pd.DataFrame(records)
    df_invalid = df[~df["is_valid_image"]].copy()
    df_valid = df[df["is_valid_image"]].copy().reset_index(drop=True)

    print(f"[Audit] Valid images: {len(df_valid):,} | Invalid/non-image/corrupt: {len(df_invalid):,}")
    if len(df_invalid) > 0:
        print("  Invalid breakdown:", Counter(df_invalid["error"]).most_common(10))

    # 2. Class distribution & imbalance ratio
    split_summary: Dict[str, Any] = {}
    for sp, grp in df_valid.groupby("split"):
        cls_counts = {c: int((grp["label"] == c).sum()) for c in CLASS_ORDER}
        cls_patients = {c: int(grp.loc[grp["label"] == c, "patient_id"].nunique()) for c in CLASS_ORDER}
        vals = [v for v in cls_counts.values() if v > 0]
        imbalance_ratio = float(max(vals) / min(vals)) if vals else 0.0
        split_summary[sp] = {
            "total_images": int(len(grp)),
            "unique_patients": int(grp["patient_id"].nunique()),
            "class_counts": cls_counts,
            "class_unique_patients": cls_patients,
            "imbalance_ratio": round(imbalance_ratio, 4),
            "requires_imbalance_handling": bool(imbalance_ratio >= 3.0),
        }

    # 3. Filename / Patient ID audit & cross-split leakage check
    unmatched_names = int((df_valid["patient_id"] == "").sum())
    prefix_mismatch = int((df_valid["filename_class_prefix"] != df_valid["label"]).sum())

    train_df = df_valid[df_valid["split"] == "train"].reset_index(drop=True)
    test_df = df_valid[df_valid["split"] == "test"].reset_index(drop=True)

    train_pats = set(train_df["patient_id"].unique())
    test_pats = set(test_df["patient_id"].unique())
    overlap_pats = sorted(train_pats & test_pats)

    # Patients appearing in >1 class within train
    pat_class_counts_train = train_df.groupby("patient_id")["label"].nunique()
    multiclass_pats_train = int((pat_class_counts_train > 1).sum())

    pat_class_counts_test = test_df.groupby("patient_id")["label"].nunique()
    multiclass_pats_test = int((pat_class_counts_test > 1).sum())

    overlap_train_imgs = int(train_df["patient_id"].isin(overlap_pats).sum())
    overlap_test_imgs = int(test_df["patient_id"].isin(overlap_pats).sum())

    print(
        f"[Audit] Patient overlap (official train vs test): {len(overlap_pats)} patients "
        f"({overlap_train_imgs} train imgs, {overlap_test_imgs} test imgs)"
    )
    print(f"[Audit] Multi-class patients: train={multiclass_pats_train}, test={multiclass_pats_test}")

    # 4. Exact MD5 duplicates
    md5_train = set(train_df["md5"].unique())
    md5_test = set(test_df["md5"].unique())
    exact_cross_md5 = md5_train & md5_test
    exact_intra_train_dups = int(len(train_df) - len(md5_train))
    exact_intra_test_dups = int(len(test_df) - len(md5_test))

    # 5. pHash near-duplicate scan
    print(f"[Audit] Running exact pHash near-duplicate scan (threshold <= {args.phash_threshold})...")
    t_ph = time.time()
    train_hashes = train_df["phash_u64"].to_numpy(dtype=np.uint64)
    test_hashes = test_df["phash_u64"].to_numpy(dtype=np.uint64)

    # 5a. Cross-split (test vs train) up to Hamming <= 6
    cross_hits = find_cross_split_near_duplicates(train_hashes, test_hashes, max_dist=6)
    cross_rows = []
    for te_i, tr_i, dist in cross_hits:
        cross_rows.append(
            {
                "test_rel_path": test_df.at[te_i, "rel_path"],
                "test_label": test_df.at[te_i, "label"],
                "test_patient_id": test_df.at[te_i, "patient_id"],
                "train_rel_path": train_df.at[tr_i, "rel_path"],
                "train_label": train_df.at[tr_i, "label"],
                "train_patient_id": train_df.at[tr_i, "patient_id"],
                "hamming_dist": dist,
                "same_md5": bool(test_df.at[te_i, "md5"] == train_df.at[tr_i, "md5"]),
                "same_patient": bool(test_df.at[te_i, "patient_id"] == train_df.at[tr_i, "patient_id"]),
            }
        )
    cross_dup_df = pd.DataFrame(cross_rows)
    cross_dup_df.to_csv(out_dir / "cross_split_phash_matches.csv", index=False)

    # 5b. Intra-train near duplicates up to args.phash_threshold (default 4)
    intra_train_pairs = find_near_duplicates_mih(train_hashes, max_dist=args.phash_threshold)
    intra_rows = []
    for i, j, dist in intra_train_pairs:
        intra_rows.append(
            {
                "idx_a": i,
                "idx_b": j,
                "rel_path_a": train_df.at[i, "rel_path"],
                "rel_path_b": train_df.at[j, "rel_path"],
                "label_a": train_df.at[i, "label"],
                "label_b": train_df.at[j, "label"],
                "patient_a": train_df.at[i, "patient_id"],
                "patient_b": train_df.at[j, "patient_id"],
                "hamming_dist": dist,
                "same_md5": bool(train_df.at[i, "md5"] == train_df.at[j, "md5"]),
                "same_patient": bool(train_df.at[i, "patient_id"] == train_df.at[j, "patient_id"]),
            }
        )
    intra_dup_df = pd.DataFrame(intra_rows)
    intra_dup_df.to_csv(out_dir / "intra_train_phash_matches.csv", index=False)

    # Distance breakdown summaries
    cross_by_dist = (
        {str(d): int((cross_dup_df["hamming_dist"] <= d).sum()) for d in [0, 2, 4, 6]}
        if len(cross_dup_df)
        else {"0": 0, "2": 0, "4": 0, "6": 0}
    )
    cross_unique_test_at_thr = (
        int(cross_dup_df.loc[cross_dup_df["hamming_dist"] <= args.phash_threshold, "test_rel_path"].nunique())
        if len(cross_dup_df)
        else 0
    )
    intra_by_dist = (
        {str(d): int((intra_dup_df["hamming_dist"] <= d).sum()) for d in [0, 2, args.phash_threshold]}
        if len(intra_dup_df)
        else {"0": 0, "2": 0, str(args.phash_threshold): 0}
    )
    intra_diff_patient_at_thr = (
        int((~intra_dup_df["same_patient"]).sum()) if len(intra_dup_df) else 0
    )
    intra_diff_label_at_thr = (
        int((intra_dup_df["label_a"] != intra_dup_df["label_b"]).sum()) if len(intra_dup_df) else 0
    )
    print(f"[Audit] pHash scan done in {time.time() - t_ph:.1f}s.")
    print(f"  Cross-split matches (<=thr {args.phash_threshold}): {cross_by_dist.get(str(args.phash_threshold), 0)} pairs ({cross_unique_test_at_thr} unique test imgs)")
    print(f"  Intra-train matches (<=thr {args.phash_threshold}): {len(intra_dup_df):,} pairs (diff patient: {intra_diff_patient_at_thr:,}, diff label: {intra_diff_label_at_thr:,})")

    # 6. Geometry & Quality statistics
    geom_stats = {
        "modes": {str(k): int(v) for k, v in df_valid["mode"].value_counts().items()},
        "width_min_median_max": [int(df_valid["width"].min()), int(df_valid["width"].median()), int(df_valid["width"].max())],
        "height_min_median_max": [int(df_valid["height"].min()), int(df_valid["height"].median()), int(df_valid["height"].max())],
        "top_10_resolutions": {
            str(k): int(v)
            for k, v in (df_valid["width"].astype(str) + "x" + df_valid["height"].astype(str))
            .value_counts()
            .head(10)
            .items()
        },
        "high_white_border_gt10pct": int((df_valid["white_frac"] > 0.10).sum()),
        "high_white_border_gt25pct": int((df_valid["white_frac"] > 0.25).sum()),
        "low_contrast_std_lt15": int((df_valid["std_px"] < 15.0).sum()),
        "mean_px_overall": round(float(df_valid["mean_px"].mean()), 3),
        "std_px_overall": round(float(df_valid["std_px"].mean()), 3),
    }

    # Save manifest & invalid files
    manifest_cols = [
        "rel_path", "split", "label", "filename", "patient_id", "img_num",
        "width", "height", "mode", "file_bytes", "mean_px", "std_px",
        "white_frac", "black_frac", "md5", "phash_hex",
    ]
    df_valid[manifest_cols].to_csv(out_dir / "image_manifest.csv", index=False)
    if len(df_invalid) > 0:
        df_invalid[["rel_path", "filename", "file_bytes", "error"]].to_csv(
            out_dir / "invalid_files.csv", index=False
        )

    # Save summary JSON
    summary = {
        "dataset": "VS02 Kermany Retina OCT (OCT2017)",
        "data_root": str(data_root),
        "top_level_entries": top_level,
        "stray_entries": stray_files,
        "total_files_scanned": int(len(df)),
        "valid_images": int(len(df_valid)),
        "invalid_files": int(len(df_invalid)),
        "invalid_error_counts": dict(Counter(df_invalid["error"])) if len(df_invalid) else {},
        "splits": split_summary,
        "patient_audit": {
            "unmatched_filenames": unmatched_names,
            "filename_class_prefix_mismatches": prefix_mismatch,
            "train_unique_patients": int(len(train_pats)),
            "test_unique_patients": int(len(test_pats)),
            "train_test_patient_overlap_count": int(len(overlap_pats)),
            "train_test_overlap_patient_ids": overlap_pats[:50],
            "train_test_overlap_train_images": overlap_train_imgs,
            "train_test_overlap_test_images": overlap_test_imgs,
            "train_multiclass_patients": multiclass_pats_train,
            "test_multiclass_patients": multiclass_pats_test,
        },
        "duplicate_audit": {
            "phash_method": "64-bit 2D-DCT pHash (32x32 -> 8x8 low-freq, AC median threshold)",
            "phash_hamming_threshold": int(args.phash_threshold),
            "exact_md5_intra_train_excess_files": exact_intra_train_dups,
            "exact_md5_intra_test_excess_files": exact_intra_test_dups,
            "exact_md5_cross_split_unique_hashes": int(len(exact_cross_md5)),
            "cross_split_phash_pairs_cumulative": cross_by_dist,
            "cross_split_unique_test_imgs_le_threshold": cross_unique_test_at_thr,
            "intra_train_phash_pairs_cumulative": intra_by_dist,
            "intra_train_diff_patient_pairs_le_threshold": intra_diff_patient_at_thr,
            "intra_train_diff_label_pairs_le_threshold": intra_diff_label_at_thr,
        },
        "geometry_and_quality": geom_stats,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    with open(out_dir / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 7. Generate publication-ready figures
    print("[Audit] Generating >=300 dpi figures...")
    plot_class_distribution(df_valid, fig_dir / "fig01_class_distribution.png")
    plot_sample_oct_images(df_valid, fig_dir / "fig02_sample_oct_images.png")
    plot_dimensions_and_quality(df_valid, fig_dir / "fig03_image_dimensions_and_quality.png")

    print(f"[Audit] Complete in {time.time() - t0:.1f}s! Summary saved to {out_dir / 'audit_summary.json'}")


if __name__ == "__main__":
    main()
