"""Build the Official Option B (Leaky Literature) Train/Val Split.

Purpose:
To quantitatively measure how much test-set performance is inflated when
keeping official OCT2017/train intact (Option B: NO removal of overlapping
test patients or train-test MD5/pHash duplicates) while still splitting
val from train by patient_id (`StratifiedGroupKFold(n_splits=7, seed=42)`),
using the exact same ResNet-50 architecture, hyperparameters, augmentations,
and seed=42 as our clean Option A `resnet50_weighted_ce_seed42`.

This split is used ONLY for the single Discussion reference run
(`ref_leaky_resnet50_seed42`) and is NEVER used for model selection or tuning.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def main() -> None:
    manifest = pd.read_csv("outputs/audit/image_manifest.csv", dtype={"patient_id": str})
    off_train = manifest[manifest["split"] == "train"].copy().reset_index(drop=True)
    off_test = manifest[manifest["split"] == "test"].copy().reset_index(drop=True)

    df = pd.DataFrame(
        {
            "path": "Dataset/OCT2017/" + off_train["rel_path"].astype(str),
            "rel_path": off_train["rel_path"].astype(str),
            "patient_id": off_train["patient_id"].astype(str),
            "class": off_train["label"].astype(str),
            "md5": off_train["md5"].astype(str),
            "phash": off_train["phash_hex"].astype(str),
            "width": off_train["width"].astype(int),
            "height": off_train["height"].astype(int),
            "white_frac": off_train["white_frac"].astype(float),
            "split_group": "OPTB_" + off_train["patient_id"].astype(str),
        }
    )

    # Patient-grouped ~85/15 split on the untouched official train pool (Option B)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
    tr_idx, va_idx = next(sgkf.split(df, df["class"], groups=df["patient_id"]))

    tr_df = df.iloc[tr_idx].copy().reset_index(drop=True)
    va_df = df.iloc[va_idx].copy().reset_index(drop=True)
    tr_df["split"] = "train"
    va_df["split"] = "val"

    # Assert train/val patient disjointness while official train-test leakage remains intact
    assert len(set(tr_df["patient_id"]) & set(va_df["patient_id"])) == 0

    out_dir = Path("splits")
    tr_df.to_csv(out_dir / "leaky_official_train.csv", index=False)
    va_df.to_csv(out_dir / "leaky_official_val.csv", index=False)

    test_pids = set(off_test["patient_id"].astype(str))
    test_md5s = set(off_test["md5"].astype(str))
    tr_pids = set(tr_df["patient_id"])
    tr_md5s = set(tr_df["md5"])

    summary = {
        "protocol": "Option B (Untouched Official OCT2017/train, patient-grouped StratifiedGroupKFold n=7 seed=42)",
        "official_train_total": int(len(df)),
        "leaky_train_images": int(len(tr_df)),
        "leaky_val_images": int(len(va_df)),
        "leaky_train_patients": int(tr_df["patient_id"].nunique()),
        "leaky_val_patients": int(va_df["patient_id"].nunique()),
        "leaky_train_val_patient_overlap": 0,
        "leaky_train_class_counts": tr_df["class"].value_counts().to_dict(),
        "leaky_val_class_counts": va_df["class"].value_counts().to_dict(),
        "test_patients_leaked_into_leaky_train": int(len(test_pids & tr_pids)),
        "test_images_from_leaked_patients": int(off_test["patient_id"].astype(str).isin(tr_pids).sum()),
        "test_images_exact_md5_in_leaky_train": int(off_test["md5"].astype(str).isin(tr_md5s).sum()),
    }
    (out_dir / "leaky_split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
