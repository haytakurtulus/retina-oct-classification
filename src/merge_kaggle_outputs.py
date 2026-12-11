"""
Merge Downloaded Kaggle / Colab Output ZIPs into Local Project Workspace
Safely unpacks checkpoints, metrics, curves, and merges rows into master `results.csv`
by `run_id` without overwriting or duplicating existing runs.

Usage:
  python src/merge_kaggle_outputs.py outputs_batch2.zip outputs_batch1.zip ...
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from metrics_utils import RESULTS_CSV_COLUMNS, append_result_row


def merge_zip(zip_path: Path, project_root: Path) -> int:
    print(f"[Merge] Unpacking {zip_path.name}...")
    merged_rows = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)

        # Copy checkpoints, metrics, figures, optuna into project outputs/
        for sub in ["checkpoints", "metrics", "figures", "optuna"]:
            src_sub = tmp_dir / sub
            if src_sub.exists():
                dst_sub = project_root / "outputs" / sub
                dst_sub.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src_sub, dst_sub, dirs_exist_ok=True)
                print(f"  Merged outputs/{sub}/")

        # Merge any results*.csv found in ZIP root
        for csv_file in sorted(tmp_dir.glob("results*.csv")):
            df = pd.read_csv(csv_file, dtype=str).fillna("")
            for _, row in df.iterrows():
                row_dict = {col: row.get(col, "") for col in RESULTS_CSV_COLUMNS}
                append_result_row(row_dict, csv_path=project_root / "results.csv")
                merged_rows += 1
                print(
                    f"  Merged run_id={row_dict['run_id']} | "
                    f"val_non512_bal_macro_f1={row_dict['val_non512_bal_macro_f1']} | "
                    f"val_non512_bal_acc={row_dict['val_non512_bal_acc']}"
                )
    return merged_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Kaggle/Colab output ZIP archives into project.")
    parser.add_argument("zips", nargs="*", help="Paths to outputs_*.zip files (defaults to outputs_*.zip in project root).")
    args = parser.parse_args()

    project_root = Path(".").resolve()
    zip_paths = [Path(z) for z in args.zips] if args.zips else sorted(project_root.glob("outputs_*.zip"))
    if not zip_paths:
        print("No outputs_*.zip files found to merge.")
        return

    total_rows = 0
    for zp in zip_paths:
        if not zp.exists():
            print(f"Warning: {zp} does not exist, skipping.")
            continue
        total_rows += merge_zip(zp, project_root)

    print(f"\n[Merge] Done! Merged {total_rows} result row(s) into results.csv.")
    res_df = pd.read_csv(project_root / "results.csv")
    cols_show = ["run_id", "model_family", "params_total", "best_epoch", "val_non512_bal_macro_f1", "val_non512_bal_acc", "val_non512_dme_f1", "val_512_macro_f1"]
    print("\n=== CURRENT MASTER RESULTS.CSV LEADERBOARD ===")
    print(res_df[cols_show].sort_values("val_non512_bal_macro_f1", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
