#!/usr/bin/env bash
set -euo pipefail

# Default pretrained checkpoints released for FuseMamba-VD.
# Override COMBINED_URL/DVD_URL if you mirror the weights elsewhere.
COMBINED_URL=${COMBINED_URL:-"https://drive.google.com/file/d/1PfTNAoJs9vyYoYxGybPCTmXitp2U-kaT/view?usp=sharing"}
DVD_URL=${DVD_URL:-"https://drive.google.com/file/d/1iyoT7J_1THiP9eGHlQn7aSh-PRF4n44h/view?usp=sharing"}
OUTPUT_DIR=${OUTPUT_DIR:-pretrained}

python tools/download_pretrained.py \
  --combined-url "$COMBINED_URL" \
  --dvd-url "$DVD_URL" \
  --output-dir "$OUTPUT_DIR" \
  "$@"
