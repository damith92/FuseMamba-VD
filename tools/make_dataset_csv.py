#!/usr/bin/env python3
"""Create train/val/test CSV files for binary violence detection datasets.

The generated CSV format is the one expected by ``Kinetics_sparse``:

    relative/path/to/video.mp4 1

By default, class directories named ``violent`` and ``non_violent`` are mapped to
labels 1 and 0 respectively.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Iterable

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def iter_videos(root: Path, class_name: str) -> Iterable[Path]:
    class_dir = root / class_name
    if not class_dir.exists():
        return []
    return sorted(p for p in class_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS)


def write_split(path: Path, rows: list[tuple[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f, delimiter=" ")
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FuseMamba-VD CSV manifests")
    parser.add_argument("--root", required=True, help="Dataset root with violent/ and non_violent/ directories")
    parser.add_argument("--output-dir", required=True, help="Where train.csv, val.csv and test.csv will be written")
    parser.add_argument("--violent-dir", default="violent")
    parser.add_argument("--non-violent-dir", default="non_violent")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    rows: list[tuple[str, int]] = []
    for class_dir, label in [(args.non_violent_dir, 0), (args.violent_dir, 1)]:
        for video in iter_videos(root, class_dir):
            rows.append((video.relative_to(root).as_posix(), label))
    if not rows:
        raise SystemExit(f"No videos found under {root}")

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    n_total = len(rows)
    n_train = int(n_total * args.train_ratio)
    n_val = int(n_total * args.val_ratio)
    splits = {
        "train.csv": rows[:n_train],
        "val.csv": rows[n_train:n_train + n_val],
        "test.csv": rows[n_train + n_val:],
    }
    out = Path(args.output_dir)
    for name, split_rows in splits.items():
        write_split(out / name, split_rows)
        print(f"{name}: {len(split_rows)} rows")


if __name__ == "__main__":
    main()
