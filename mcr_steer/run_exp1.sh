#!/bin/bash
set -euo pipefail

# Exp1: synthetic dataset benchmark
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-REPLACE_WITH_MODEL_NAME_OR_PATH}"
GPU_ID="${GPU_ID:-}"

if [ -n "$GPU_ID" ]; then
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
fi

cd "$PROJECT_DIR"
mkdir -p outputs

LOG_FILE="outputs/exp1_log_$(date +%Y%m%d_%H%M%S).txt"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Exp1 started" | tee -a "$LOG_FILE"

python -m mcr_steer \
  --model "$MODEL_NAME_OR_PATH" \
  --dataset synthetic \
  --samples_per_type 30 \
  --phases 1,2,3 \
  --run_baselines \
  --run_ablations \
  --injection_strength 1.5 \
  --dtype bfloat16 \
  --output_dir ./outputs \
  --experiment_name exp1_synthetic 2>&1 | tee -a "$LOG_FILE"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Exp1 completed" | tee -a "$LOG_FILE"
