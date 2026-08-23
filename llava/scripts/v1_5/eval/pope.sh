#!/bin/bash
# POPE — coco val2014, yes/no (LLaVA-1.5 official)
REPO_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_DIR"
TAG="${TAG:-hap}"
ANSWERS="$REPO_DIR/playground/data/eval/pope/answers/${TAG}.jsonl"

"$PYTHON" -m llava.eval.model_vqa_loader \
    --model-path "$MODEL_PATH" \
    --model-base "$MODEL_BASE" \
    --question-file "${POPE_QUESTIONS}" \
    --image-folder "${POPE_IMAGES}" \
    --answers-file "$ANSWERS" \
    --temperature "$TEMPERATURE" \
    --conv-mode vicuna_v1

"$PYTHON" llava/eval/eval_pope.py \
    --annotation-dir "$REPO_DIR/playground/data/eval/pope/annoations" \
    --question-file "${POPE_QUESTIONS}" \
    --result-file "$ANSWERS"
