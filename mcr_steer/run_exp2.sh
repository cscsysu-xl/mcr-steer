#!/bin/bash
set -euo pipefail

# Exp2: SQuAD benchmark
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-REPLACE_WITH_MODEL_NAME_OR_PATH}"
GPU_ID="${GPU_ID:-}"

if [ -n "$GPU_ID" ]; then
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
fi

cd "$PROJECT_DIR"
mkdir -p outputs

LOG_FILE="outputs/exp2_log_$(date +%Y%m%d_%H%M%S).txt"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Exp2 started" | tee -a "$LOG_FILE"

python -m mcr_steer \
  --model "$MODEL_NAME_OR_PATH" \
  --dataset squad \
  --max_samples 99999 \
  --phases 1,2,3 \
  --run_baselines \
  --dtype bfloat16 \
  --output_dir ./outputs \
  --experiment_name exp2_squad 2>&1 | tee -a "$LOG_FILE"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Exp2 completed" | tee -a "$LOG_FILE"
