#!/usr/bin/env bash
set -euo pipefail

DATA_DIR=${DATA_DIR:-data/combined_cropped}
VIDEO_PREFIX=${VIDEO_PREFIX:-$DATA_DIR}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/fusemamba_vd_combined}
GPUS=${GPUS:-1}
BATCH_SIZE=${BATCH_SIZE:-16}
NUM_SAMPLE=${NUM_SAMPLE:-1}
EFFECTIVE_LR=${EFFECTIVE_LR:-1.5e-5}
BASE_LR=$(python - <<PY
lr=float("$EFFECTIVE_LR")
bs=int("$BATCH_SIZE")
gpus=int("$GPUS")
num_sample=int("$NUM_SAMPLE")
print(lr * 256.0 / max(1, bs * gpus * num_sample))
PY
)
FINETUNE=${FINETUNE:-}
FINETUNE_ARGS=()
if [[ -n "$FINETUNE" ]]; then
  FINETUNE_ARGS=(--finetune "$FINETUNE")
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
  --num_sample "$NUM_SAMPLE" \
  --epochs 55 \
  --warmup_epochs 5 \
  --lr "$BASE_LR" \
  --min_lr 1e-8 \
  --warmup_lr 1e-8 \
  --weight_decay 0.05 \
  --opt adamw \
  --opt_betas 0.9 0.999 \
  --fc_drop_rate 0.5 \
  --drop_path 0.8 \
  --mixup 0.0 \
  --cutmix 0.0 \
  --smoothing 0.0 \
  --color_jitter 0.4 \
  --aa rand-m7-n4-mstd0.5-inc1 \
  --test_num_segment 4 \
  --test_num_crop 3 \
  --num_workers 10 \
  --output_dir "$OUTPUT_DIR" \
  --log_dir "$OUTPUT_DIR/tensorboard" \
  --save_ckpt \
  --test_best \
  "${FINETUNE_ARGS[@]}"
