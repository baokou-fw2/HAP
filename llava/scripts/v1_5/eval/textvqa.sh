#!/bin/bash
# TextVQA — val, OCR-prompted (LLaVA-1.5 official)
REPO_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_DIR"
TAG="${TAG:-hap}"
ANSWERS="$REPO_DIR/playground/data/eval/textvqa/answers/${TAG}.jsonl"

"$PYTHON" -m llava.eval.model_vqa_loader \
    --model-path "$MODEL_PATH" \
    --model-base "$MODEL_BASE" \
    --question-file "${TEXT_QUESTIONS}" \
    --image-folder "${TEXT_IMAGES}" \
    --answers-file "$ANSWERS" \
    --temperature "$TEMPERATURE" \
    --conv-mode vicuna_v1

"$PYTHON" -m llava.eval.eval_textvqa \
    --annotation-file "${TEXT_ANNOT}" \
    --result-file "$ANSWERS"
