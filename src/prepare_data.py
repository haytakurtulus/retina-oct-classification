"""
Automated Data Download, SHA256 Verification, Extraction & Fast Memmap Cache Builder
Dataset: VS02 Kermany Retina OCT (OCT2017.tar.gz)

Dataset preparation and integrity verification:
"Hazırlama betiği indirme, açma, dönüştürme ve etiket eşleme adımlarını elle müdahale
gerektirmeden yapmalıdır."

Usage (Kaggle / Colab / Local):
  python src/prepare_data.py --dest /kaggle/temp --build-cache --cleanup-archive
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pandas as pd

OFFICIAL_URL = (
    "https://data.mendeley.com/public-files/datasets/rscbjbr9sj/"
    "files/5699a1d8-d1b6-45db-bb92-b61051445347/file_downloaded"
)
EXPECTED_SHA256 = "F82F9C7FCF4C2F6BB393FD185D8DDF620BD8C0272F7DC559F0C3C3055D7B8C68"


def compute_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().upper()


def download_archive(dest_archive: Path) -> None:
    dest_archive.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Prepare] Downloading OCT2017.tar.gz from official Mendeley link -> {dest_archive}", flush=True)
    # Use curl -L
    cmd = ["curl", "-L", "--fail", "--retry", "3", "-o", str(dest_archive), OFFICIAL_URL]
    subprocess.run(cmd, check=True)


def extract_archive(archive_path: Path, dest_dir: Path) -> Path:
    data_root = dest_dir / "OCT2017"
    if (data_root / "train").exists() and (data_root / "test").exists():
        print(f"[Prepare] Already extracted at {data_root}", flush=True)
        return data_root
    print(f"[Prepare] Extracting {archive_path} -> {dest_dir}...", flush=True)
    t0 = time.time()
    try:
        subprocess.run(["tar", "-xzf", str(archive_path), "-C", str(dest_dir)], check=True)
    except Exception:
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(dest_dir)
    print(f"[Prepare] Extracted in {time.time() - t0:.1f}s -> {data_root}", flush=True)
    return data_root


def _load_and_resize(args: Tuple[str, int]) -> np.ndarray:
    path_str, size = args
    img = cv2.imread(path_str, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read {path_str}")
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def build_split_cache(
    csv_path: Path,
    data_root: Path,
    cache_npy_path: Path,
    size: int,
    workers: int,
) -> None:
    if cache_npy_path.exists():
        print(f"[Cache] Already exists: {cache_npy_path}", flush=True)
        return
    df = pd.read_csv(csv_path, dtype={"patient_id": str})
    paths = [str(data_root / rp) for rp in df["rel_path"]]
    n = len(paths)
    print(f"[Cache] Building {cache_npy_path.name} ({n:,} x {size}x{size} uint8) with {workers} workers...", flush=True)
    t0 = time.time()

    cache_npy_path.parent.mkdir(parents=True, exist_ok=True)
    mmap = np.lib.format.open_memmap(cache_npy_path, mode="w+", dtype=np.uint8, shape=(n, size, size))

    tasks = [(p, size) for p in paths]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, arr in enumerate(ex.map(_load_and_resize, tasks, chunksize=256)):
            mmap[idx] = arr
    mmap.flush()
    del mmap
    size_mb = cache_npy_path.stat().st_size / (1024 * 1024)
    print(f"[Cache] Done in {time.time() - t0:.1f}s ({size_mb:.1f} MB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download, verify, extract, and optionally cache VS02 OCT2017.")
    parser.add_argument("--dest", type=str, default="Dataset", help="Destination dir for OCT2017 folder.")
    parser.add_argument("--archive", type=str, default="", help="Optional existing OCT2017.tar.gz path.")
    parser.add_argument("--skip-sha256", action="store_true", help="Skip SHA256 check (not recommended).")
    parser.add_argument("--build-cache", action="store_true", help="Build fast uint8 memmap caches for train (256) & val (224).")
    parser.add_argument("--cache-dir", type=str, default="", help="Directory for memmap caches (default: <dest>/cache).")
    parser.add_argument("--splits-dir", type=str, default="splits")
    parser.add_argument("--cleanup-archive", action="store_true", help="Delete downloaded tar.gz after extraction (saves space on Kaggle/Colab).")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4))))
    args = parser.parse_args()

    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)
    data_root = dest_dir / "OCT2017"

    if not ((data_root / "train").exists() and (data_root / "test").exists()):
        archive_path = Path(args.archive) if args.archive else (dest_dir / "OCT2017.tar.gz")
        downloaded = False
        if not archive_path.exists():
            download_archive(archive_path)
            downloaded = True

        if not args.skip_sha256:
            print("[Prepare] Verifying SHA256 checksum...", flush=True)
            actual = compute_sha256(archive_path)
            print(f"  Actual SHA256:   {actual}")
            print(f"  Expected SHA256: {EXPECTED_SHA256}")
            assert actual == EXPECTED_SHA256, f"SHA256 mismatch! Got {actual}"
            print("[Prepare] SHA256 VERIFIED OK!", flush=True)

        data_root = extract_archive(archive_path, dest_dir)
        if args.cleanup_archive and downloaded and archive_path.exists():
            archive_path.unlink()
            print(f"[Prepare] Removed temporary archive {archive_path}", flush=True)
    else:
        print(f"[Prepare] Using existing extracted dataset at {data_root}", flush=True)

    if args.build_cache:
        cache_dir = Path(args.cache_dir) if args.cache_dir else (dest_dir / "cache")
        splits_dir = Path(args.splits_dir)
        build_split_cache(splits_dir / "train.csv", data_root, cache_dir / "train_256.npy", size=256, workers=args.workers)
        build_split_cache(splits_dir / "val.csv", data_root, cache_dir / "val_224.npy", size=224, workers=args.workers)
        if (splits_dir / "optuna_train_subset.csv").exists():
            build_split_cache(
                splits_dir / "optuna_train_subset.csv",
                data_root,
                cache_dir / "optuna_train_subset_256.npy",
                size=256,
                workers=args.workers,
            )


if __name__ == "__main__":
    main()
