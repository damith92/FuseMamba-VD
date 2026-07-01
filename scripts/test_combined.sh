#!/usr/bin/env bash
set -euo pipefail

DATA_DIR=${DATA_DIR:-data/combined_cropped}
VIDEO_PREFIX=${VIDEO_PREFIX:-$DATA_DIR}
CHECKPOINT=${CHECKPOINT:-pretrained/fusemamba_vd_combined.pth}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/eval_combined}
GPUS=${GPUS:-1}
BATCH_SIZE=${BATCH_SIZE:-16}

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Checkpoint not found: $CHECKPOINT" >&2
  echo "Download the released combined-dataset checkpoint with: bash scripts/download_weights.sh" >&2
  exit 1
fi

torchrun --standalone --nproc_per_node="$GPUS" run_class_finetuning.py \
  --model fusemamba_vd_middle \
  --data_set Kinetics_sparse \
  --data_path "$DATA_DIR" \
  --prefix "$VIDEO_PREFIX" \
  --split ' ' \
  --nb_classes 2 \
  --num_frames 64 \
  --sampling_rate 1 \
  --tubelet_size 1 \
  --input_size 224 \
  --short_side_size 224 \
  --batch_size "$BATCH_SIZE" \
  --fc_drop_rate 0.5 \
  --test_num_segment 4 \
  --test_num_crop 3 \
  --num_workers 10 \
  --finetune "$CHECKPOINT" \
  --output_dir "$OUTPUT_DIR" \
  --no_auto_resume \
  --eval
