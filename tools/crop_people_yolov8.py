#!/usr/bin/env python3
"""Spatially crop videos around detected people using YOLOv8.

This preprocessing follows the FuseMamba-VD/CUE-Net style cropping step: find
one crop box covering detected people and apply it to the whole video. If fewer
than ``--min-people`` people are detected, the original video is copied so that
scene information is not lost.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from typing import Optional, Tuple

import cv2

try:
    from ultralytics import YOLO
except ImportError as exc:  # pragma: no cover - optional dependency
    raise SystemExit("Install ultralytics first: pip install ultralytics") from exc

Box = Tuple[int, int, int, int]


def union_box(box_a: Optional[Box], box_b: Box) -> Box:
    if box_a is None:
        return box_b
    return (
        min(box_a[0], box_b[0]),
        min(box_a[1], box_b[1]),
        max(box_a[2], box_b[2]),
        max(box_a[3], box_b[3]),
    )


def detect_video_box(video_path: Path, model: YOLO, conf: float, stride: int, min_people: int, padding: float) -> Optional[Box]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_idx = 0
    max_people = 0
    crop_box: Optional[Box] = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % stride == 0:
            results = model.predict(frame, classes=[0], conf=conf, verbose=False)
            people_in_frame = 0
            for result in results:
                if result.boxes is None:
                    continue
                for xyxy in result.boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
                    if x2 <= x1 or y2 <= y1:
                        continue
                    people_in_frame += 1
                    crop_box = union_box(crop_box, (x1, y1, x2, y2))
            max_people = max(max_people, people_in_frame)
        frame_idx += 1
    cap.release()

    if crop_box is None or max_people < min_people:
        return None
    x1, y1, x2, y2 = crop_box
    pad_x = int((x2 - x1) * padding)
    pad_y = int((y2 - y1) * padding)
    return (max(0, x1 - pad_x), max(0, y1 - pad_y), min(width, x2 + pad_x), min(height, y2 + pad_y))


def write_cropped_video(src: Path, dst: Path, crop_box: Optional[Box]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if crop_box is None:
        shutil.copy2(src, dst)
        return
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    x1, y1, x2, y2 = crop_box
    writer = cv2.VideoWriter(str(dst), fourcc, fps, (x2 - x1, y2 - y1))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        crop = frame[y1:y2, x1:x2]
        writer.write(crop)
    writer.release()
    cap.release()


def process_manifest(manifest: Path, input_root: Path, output_root: Path, model: YOLO, args) -> None:
    rows = []
    with manifest.open() as f:
        reader = csv.reader(f, delimiter=args.split)
        for row in reader:
            if not row:
                continue
            rel_path, label = row[0], row[1]
            src = input_root / rel_path
            dst = output_root / rel_path
            print(f"Processing {src}")
            box = detect_video_box(src, model, args.conf, args.sample_stride, args.min_people, args.padding)
            write_cropped_video(src, dst, box)
            rows.append((rel_path, label))
    with (output_root / manifest.name).open("w", newline="") as f:
        writer = csv.writer(f, delimiter=args.split)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Crop people from videos using YOLOv8")
    parser.add_argument("--input-root", required=True, help="Root containing the source videos and CSV files")
    parser.add_argument("--output-root", required=True, help="Output root for cropped videos and copied CSV files")
    parser.add_argument("--manifests", nargs="+", default=["train.csv", "val.csv", "test.csv"], help="CSV files to process")
    parser.add_argument("--model", default="yolov8m.pt", help="YOLOv8 model name/path")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--sample-stride", type=int, default=1, help="Run detector every N frames when finding the crop box")
    parser.add_argument("--min-people", type=int, default=2)
    parser.add_argument("--padding", type=float, default=0.10)
    parser.add_argument("--split", default=" ")
    args = parser.parse_args()

    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    model = YOLO(args.model)
    for manifest_name in args.manifests:
        manifest = input_root / manifest_name
        if manifest.exists():
            process_manifest(manifest, input_root, output_root, model, args)
        else:
            print(f"Skipping missing manifest: {manifest}")


if __name__ == "__main__":
    main()
