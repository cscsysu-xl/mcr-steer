#!/bin/bash
set -euo pipefail

# Ablation benchmark
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-REPLACE_WITH_MODEL_NAME_OR_PATH}"
GPU_ID="${GPU_ID:-}"

if [ -n "$GPU_ID" ]; then
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
fi

cd "$PROJECT_DIR"
mkdir -p outputs

LOG_FILE="outputs/ablation_log_$(date +%Y%m%d_%H%M%S).txt"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Ablation started" | tee -a "$LOG_FILE"

for mode in no_logit_bias no_fact_vector random_layer random_direction; do
  python -m mcr_steer \
    --model "$MODEL_NAME_OR_PATH" \
    --dataset nq_swap \
    --max_samples 200 \
    --phases 1,2,3 \
    --ablation_mode "$mode" \
    --dtype bfloat16 \
    --output_dir ./outputs \
    --experiment_name "ablation_${mode}" 2>&1 | tee -a "$LOG_FILE"
done

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Ablation completed" | tee -a "$LOG_FILE"
