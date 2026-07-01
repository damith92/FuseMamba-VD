# FuseMamba-VD: Dual Branch VideoMamba with Gated Class Token Fusion for Violence Detection

FuseMamba-VD is a PyTorch implementation for supervised violence detection in surveillance and real-world videos. The model uses two VideoMamba branches with different scan orders and performs continuous Gated Class Token Fusion (GCTF) from the spatial-first branch into the temporal-first branch.

## Highlights

- Dual-branch VideoMamba backbone for spatial-first and temporal-first reasoning.
- Layer-wise Gated Class Token Fusion between branches.
- Optional YOLOv8 spatial cropping preprocessing to focus on human interaction regions.
- Training and evaluation scripts for the combined RWF-2000 + RLVS + SURV + VioPeru benchmark and DVD.
- Backward-compatible checkpoint loading for the original research checkpoints.

## Repository structure

```text
FuseMamba-VD/
├── configs/                  # Reference hyperparameter configs
├── datasets/                 # Video classification dataset loaders and transforms
├── engines/                  # Training, validation and testing loops
├── models/                   # VideoMamba and FuseMamba-VD model definitions
├── pretrained/               # Downloaded checkpoints go here
├── results/                  # Logged metric summaries
├── scripts/                  # Train/evaluate/download shell scripts
├── tools/                    # Dataset CSV, YOLO cropping and single-video inference tools
├── third_party/              # Ignored checkout location for OpenGVLab/VideoMamba
├── run_class_finetuning.py   # Main train/eval entry point
├── requirements.txt
└── DATASET.md
```

## Installation

Create a fresh Linux/WSL environment and install PyTorch for the CUDA version on your machine. FuseMamba-VD uses VideoMamba's bidirectional Mamba operator, so **do not install `mamba-ssm` from PyPI**. The standard PyPI package does not provide the `bimamba` argument required by VideoMamba/FuseMamba-VD. Building the VideoMamba fork requires `git`, a CUDA toolkit with `nvcc`, and a GCC version compatible with your CUDA version.

```bash
conda create -n fusemamba-vd python=3.10 -y
conda activate fusemamba-vd

# Install PyTorch for your CUDA version from https://pytorch.org/get-started/locally/
pip install torch torchvision torchaudio

# Install the regular Python dependencies. This file intentionally excludes
# mamba-ssm and causal-conv1d because the OpenGVLab forks are required.
pip install -r requirements.txt

# Clone OpenGVLab/VideoMamba and install its bundled CUDA extensions:
#   third_party/VideoMamba/causal-conv1d
#   third_party/VideoMamba/mamba
bash scripts/install_videomamba_mamba.sh
```

Verify that the correct Mamba fork is active:

```bash
python tools/check_mamba_install.py
```

For the optional YOLOv8 cropping tool:

```bash
pip install ultralytics opencv-python
```

## Dataset format

Training and evaluation use the `Kinetics_sparse` video loader. Each dataset directory should contain three manifest files:

```text
data/combined_cropped/
├── train.csv
├── val.csv
├── test.csv
├── violent/video_001.mp4
└── non_violent/video_002.mp4
```

Each CSV row is:

```text
relative/path/to/video.mp4 label
```

where `label=1` is violent and `label=0` is non-violent. See [DATASET.md](DATASET.md) for the DVD and combined-dataset split notes.

To create a simple split from class folders:

```bash
python tools/make_dataset_csv.py \
  --root data/raw_binary_dataset \
  --output-dir data/raw_binary_dataset
```

## Optional spatial cropping preprocessing

The paper uses a YOLOv8 people-cropping module. Run it once on a prepared dataset directory:

```bash
python tools/crop_people_yolov8.py \
  --input-root data/combined \
  --output-root data/combined_cropped \
  --model yolov8m.pt \
  --sample-stride 1 \
  --min-people 2 \
  --padding 0.10
```

The tool copies the original video when fewer than two people are detected, preserving context when the detector misses relevant people.

## Download pretrained checkpoints

The released checkpoints are hosted on Google Drive and are wired into the download helper.

| Checkpoint | Dataset | Link | Local filename |
|---|---|---|---|
| FuseMamba-VD-Middle | Combined RWF-2000 + RLVS + SURV + VioPeru | [Google Drive](https://drive.google.com/file/d/1PfTNAoJs9vyYoYxGybPCTmXitp2U-kaT/view?usp=sharing) | `pretrained/fusemamba_vd_combined.pth` |
| FuseMamba-VD-Middle | DVD | [Google Drive](https://drive.google.com/file/d/1iyoT7J_1THiP9eGHlQn7aSh-PRF4n44h/view?usp=sharing) | `pretrained/fusemamba_vd_dvd.pth` |

Download both checkpoints from the repository root:

```bash
bash scripts/download_weights.sh
```

The downloader uses `gdown` for Google Drive links. If you mirror the weights elsewhere, override the URLs while preserving the expected local filenames:

```bash
COMBINED_URL="https://your-mirror/fusemamba_vd_combined.pth" \
DVD_URL="https://your-mirror/fusemamba_vd_dvd.pth" \
bash scripts/download_weights.sh --force
```

The evaluation scripts assume those filenames by default.

## Training

### Combined dataset

```bash
DATA_DIR=data/combined_cropped \
VIDEO_PREFIX=data/combined_cropped \
OUTPUT_DIR=outputs/fusemamba_vd_combined \
GPUS=2 \
BATCH_SIZE=16 \
bash scripts/train_combined.sh
```

### DVD dataset

```bash
DATA_DIR=data/dvd_cropped \
VIDEO_PREFIX=data/dvd_cropped \
OUTPUT_DIR=outputs/fusemamba_vd_dvd \
GPUS=2 \
BATCH_SIZE=16 \
bash scripts/train_dvd.sh
```

The scripts compute the base LR so that the effective LR is `1.5e-5` after the training code applies batch-size scaling. To initialize from a VideoMamba/FuseMamba checkpoint, set `FINETUNE=/path/to/checkpoint.pth`.

## Evaluation

### Combined dataset

```bash
DATA_DIR=data/combined_cropped \
VIDEO_PREFIX=data/combined_cropped \
CHECKPOINT=pretrained/fusemamba_vd_combined.pth \
OUTPUT_DIR=outputs/eval_combined \
GPUS=1 \
bash scripts/test_combined.sh
```

### DVD dataset

```bash
DATA_DIR=data/dvd_cropped \
VIDEO_PREFIX=data/dvd_cropped \
CHECKPOINT=pretrained/fusemamba_vd_dvd.pth \
OUTPUT_DIR=outputs/eval_dvd \
GPUS=1 \
bash scripts/test_dvd.sh
```

The output directory will contain per-video prediction files and `log.txt` with the final Top-1 score.

## Single-video inference

```bash
python tools/infer_video.py \
  --video path/to/video.mp4 \
  --checkpoint pretrained/fusemamba_vd_combined.pth \
  --num-frames 64 \
  --input-size 224
```

## Reference results

| Dataset | Top-1 | F1 violent | F1 non-violent | Params | FLOPs |
|---|---:|---:|---:|---:|---:|
| Combined RWF-2000 + RLVS + SURV + VioPeru | 95.85 | 95.89 | 95.81 | 154.3M | 1912G |
| DVD | 74.13 | 68.97 | 77.82 | 154.3M | 1912G |

A compact machine-readable summary is provided in `results/metrics_summary.csv`.

## Checkpoint compatibility

The cleaned model class is named `FuseMambaVD` and the public timm model name is `fusemamba_vd_middle`. For compatibility with earlier experiments, the state-dict prefixes `model_1`, `model_2`, and `balance_layers` are preserved, and the old timm model name `videomamba_slowfast` remains available as an alias.

## Citation

```bibtex
@inproceedings{fusemambavd,
  title={FuseMamba-VD: Dual Branch VideoMamba with Gated Class Token Fusion for Violence Detection},
  year={2026}
}
```

## Acknowledgements

This implementation builds on VideoMamba and the PyTorch/timm training recipe for video classification.
