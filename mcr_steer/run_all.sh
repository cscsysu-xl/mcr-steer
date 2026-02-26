#!/bin/bash
set -euo pipefail

# Launch selected experiments in background.
# Set MODEL_NAME_OR_PATH before running.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-REPLACE_WITH_MODEL_NAME_OR_PATH}"

cd "$PROJECT_DIR"
mkdir -p outputs

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting all experiments..."

MODEL_NAME_OR_PATH="$MODEL_NAME_OR_PATH" PROJECT_DIR="$PROJECT_DIR" bash "$SCRIPT_DIR/run_exp1.sh" > outputs/exp1_nohup.log 2>&1 &
echo "  Exp1 PID=$! log=outputs/exp1_nohup.log"

MODEL_NAME_OR_PATH="$MODEL_NAME_OR_PATH" PROJECT_DIR="$PROJECT_DIR" bash "$SCRIPT_DIR/run_exp2.sh" > outputs/exp2_nohup.log 2>&1 &
echo "  Exp2 PID=$! log=outputs/exp2_nohup.log"

MODEL_NAME_OR_PATH="$MODEL_NAME_OR_PATH" PROJECT_DIR="$PROJECT_DIR" bash "$SCRIPT_DIR/run_exp3.sh" > outputs/exp3_nohup.log 2>&1 &
echo "  Exp3 PID=$! log=outputs/exp3_nohup.log"

MODEL_NAME_OR_PATH="$MODEL_NAME_OR_PATH" PROJECT_DIR="$PROJECT_DIR" bash "$SCRIPT_DIR/run_exp4.sh" > outputs/exp4_nohup.log 2>&1 &
echo "  Exp4 PID=$! log=outputs/exp4_nohup.log"

echo "Use tail -f outputs/exp*_nohup.log to monitor progress."
