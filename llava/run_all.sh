#!/bin/bash
# ============================================================================
# HAP-LLaVA evaluation driver (LLaVA-1.5-7B + HAP in-LLM cross-attention
# visual-token pruning, aligned to 64 retained visual tokens).
#
# Usage:
#   bash run_all.sh            # run all 6 benchmarks
#   bash run_all.sh sqa       # run a single benchmark (sqa|gqa|pope|textvqa|mme|mmvet)
#
# Key switches:
#   HAP_PRUNING=1   enable HAP pruning (default)
#   HAP_PRUNING=0   baseline (no pruning) — used to reproduce the Original row
#   PRUNE_MIN_TOKENS=64   final visual-token retention floor (default 64)
#   CUDA_VISIBLE_DEVICES, MODEL_PATH, *_IMAGES ... see below
# ============================================================================
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
# Python interpreter with torch + transformers 4.37 (llava conda env).
export PYTHON="${PYTHON:-python}"
command -v "$PYTHON" >/dev/null 2>&1 || { echo "PYTHON not found: $PYTHON"; exit 1; }

LOG_DIR="$SCRIPT_DIR/logs"
RESULTS_DIR="$SCRIPT_DIR/results"
mkdir -p "$LOG_DIR" "$RESULTS_DIR"

# ── device & model ──
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MODEL_PATH="${MODEL_PATH:-/data1/hiden-20363/OpenGVLab/LLaVA-v1.5-7B}"
export MODEL_BASE="${MODEL_BASE:-}"

# ── HAP pruning (64-token alignment) ──
export HAP_PRUNING="${HAP_PRUNING:-1}"           # 1 = HAP on, 0 = baseline
export PRUNE_MIN_TOKENS="${PRUNE_MIN_TOKENS:-64}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-}"       # leave empty for eval-module default

# ── generation ──
export TEMPERATURE="${TEMPERATURE:-0}"

# ── tag for result files / result dirs ──
export TAG="${TAG:-hap}"

# ── data paths (question files are vendored under playground/; image folders
#    stay external — override these envs if your data lives elsewhere) ──
export GQA_QUESTIONS="$SCRIPT_DIR/playground/data/eval/gqa/llava_gqa_testdev_balanced.jsonl"
export GQA_IMAGES="${GQA_IMAGES:-/path/to/gqa/images}"
export GQA_GT="${GQA_GT:-/path/to/gqa/testdev_balanced_questions.json}"

export SQA_QUESTIONS="$SCRIPT_DIR/playground/data/eval/scienceqa/llava_test_CQM-A.json"
export SQA_IMAGES="${SQA_IMAGES:-/path/to/scienceqa/test}"

export POPE_QUESTIONS="$SCRIPT_DIR/playground/data/eval/pope/llava_pope_test.jsonl"
export POPE_IMAGES="${POPE_IMAGES:-/data1/hiden-20363/playground/data/coco/val/val2014}"

export TEXT_QUESTIONS="$SCRIPT_DIR/playground/data/eval/textvqa/llava_textvqa_val_v051_ocr.jsonl"
export TEXT_IMAGES="${TEXT_IMAGES:-/data1/hiden-20363/playground/data/textvqa/train_images}"
export TEXT_ANNOT="$SCRIPT_DIR/playground/data/eval/textvqa/TextVQA_0.5.1_val.json"

export MME_QUESTIONS="$SCRIPT_DIR/playground/data/eval/MME/llava_mme.jsonl"
export MME_IMAGES="${MME_IMAGES:-/path/to/MME_Benchmark}"

export MMVET_QUESTIONS="$SCRIPT_DIR/playground/data/eval/mm-vet/llava-mm-vet.jsonl"
export MMVET_IMAGES="${MMVET_IMAGES:-/data1/hiden-20363/playground/data/mmvet/mm-vet/images}"
export MMVET_META="${MMVET_META:-/data1/hiden-20363/playground/data/mmvet/mm-vet}"

RUN="${1:-all}"
case "$RUN" in
  sqa)     bash scripts/v1_5/eval/sqa.sh     2>&1 | tee "$LOG_DIR/sqa.log" ;;
  gqa)     bash scripts/v1_5/eval/gqa.sh     2>&1 | tee "$LOG_DIR/gqa.log" ;;
  pope)    bash scripts/v1_5/eval/pope.sh    2>&1 | tee "$LOG_DIR/pope.log" ;;
  textvqa) bash scripts/v1_5/eval/textvqa.sh 2>&1 | tee "$LOG_DIR/textvqa.log" ;;
  mme)     bash scripts/v1_5/eval/mme.sh     2>&1 | tee "$LOG_DIR/mme.log" ;;
  mmvet)   bash scripts/v1_5/eval/mmvet.sh   2>&1 | tee "$LOG_DIR/mmvet.log" ;;
  all)
    bash scripts/v1_5/eval/sqa.sh     2>&1 | tee "$LOG_DIR/sqa.log"
    bash scripts/v1_5/eval/gqa.sh     2>&1 | tee "$LOG_DIR/gqa.log"
    bash scripts/v1_5/eval/pope.sh    2>&1 | tee "$LOG_DIR/pope.log"
    bash scripts/v1_5/eval/textvqa.sh 2>&1 | tee "$LOG_DIR/textvqa.log"
    bash scripts/v1_5/eval/mme.sh     2>&1 | tee "$LOG_DIR/mme.log"
    bash scripts/v1_5/eval/mmvet.sh   2>&1 | tee "$LOG_DIR/mmvet.log"
    ;;
  *) echo "unknown benchmark: $RUN"; exit 1 ;;
esac

echo ""
echo "==============================================="
echo "All requested benchmarks finished. Results:"
echo "==============================================="
python "$SCRIPT_DIR/collect_results.py"
