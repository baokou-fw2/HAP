#!/bin/bash
# GQA — testdev-balanced (full) protocol (LLaVA-1.5 official)
REPO_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_DIR"
TAG="${TAG:-hap}"
ANSWERS="$REPO_DIR/playground/data/eval/gqa/answers/${TAG}.jsonl"
PRED="$REPO_DIR/playground/data/eval/gqa/answers/${TAG}_predictions.json"

"$PYTHON" -m llava.eval.model_vqa_loader \
    --model-path "$MODEL_PATH" \
    --model-base "$MODEL_BASE" \
    --question-file "${GQA_QUESTIONS}" \
    --image-folder "${GQA_IMAGES}" \
    --answers-file "$ANSWERS" \
    --num-chunks "${NUM_CHUNKS:-1}" \
    --chunk-idx "${CHUNK_IDX:-0}" \
    --temperature "$TEMPERATURE" \
    --conv-mode vicuna_v1

"$PYTHON" scripts/convert_gqa_for_eval.py \
    --src "$ANSWERS" \
    --dst "$PRED"

"$PYTHON" playground/data/eval/gqa/eval/eval.py \
    --questions "${GQA_GT}" \
    --predictions "$PRED" \
    --output_path "$REPO_DIR/playground/data/eval/gqa/answers/${TAG}_exps.xlsx"
