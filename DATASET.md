# Dataset preparation

FuseMamba-VD expects clip-level binary classification manifests. The same loader is used for DVD and the combined benchmark.

## Manifest format

Create `train.csv`, `val.csv`, and `test.csv` in the dataset root. Each row contains a video path and an integer class label separated by a single space:

```text
violent/rwf_00001.mp4 1
non_violent/rwf_00002.mp4 0
```

Paths can be relative to `--prefix` or absolute paths. The training scripts set both `DATA_DIR` and `VIDEO_PREFIX`; by default `VIDEO_PREFIX=$DATA_DIR`.

## Labels

| Label | Class |
|---:|---|
| 0 | non-violent |
| 1 | violent |

## Combined benchmark

The combined benchmark is built from RWF-2000, RLVS, SURV, and VioPeru using a strict train/test separation and duplicate checking. The reference split used in the paper has:

| Split | Violent | Non-violent | Total |
|---|---:|---:|---:|
| Train | 1832 | 1832 | 3664 |
| Test | 457 | 458 | 915 |

A validation set can be made from the training split, or `val.csv` can mirror `test.csv` for final evaluation-only runs. For training, keep a validation set to select `checkpoint-best.pth`.

## DVD benchmark

DVD is converted from frame-level labels into contiguous clip-level samples. Keep all clips from one source video in the same split to prevent leakage. The reference clip-level split used in the paper has:

| Split | Violent | Non-violent | Total |
|---|---:|---:|---:|
| Train | 820 | 1167 | 1987 |
| Test | 279 | 382 | 661 |
| Total | 1099 | 1549 | 2648 |

## Optional people cropping

After creating CSV manifests, run:

```bash
python tools/crop_people_yolov8.py \
  --input-root data/combined \
  --output-root data/combined_cropped \
  --model yolov8m.pt
```

The output directory will contain cropped videos and copied CSV manifests. Use the cropped directory as `DATA_DIR` during training/evaluation.

## Quick sanity check

Before launching training, verify paths:

```bash
head data/combined_cropped/train.csv
python - <<'PY'
from pathlib import Path
root = Path('data/combined_cropped')
for split in ['train.csv', 'val.csv', 'test.csv']:
    for line in (root / split).read_text().splitlines()[:5]:
        path, label = line.split()
        assert (root / path).exists(), (root / path)
print('Dataset manifests look OK')
PY
```
