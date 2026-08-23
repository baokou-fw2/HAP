#!/bin/bash
# ScienceQA — single-pred-prompt protocol (LLaVA-1.5 official)
REPO_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_DIR"
TAG="${TAG:-hap}"
ANSWERS="$REPO_DIR/playground/data/eval/scienceqa/answers/${TAG}.jsonl"

"$PYTHON" -m llava.eval.model_vqa_science \
    --model-path "$MODEL_PATH" \
    --model-base "$MODEL_BASE" \
    --question-file "${SQA_QUESTIONS}" \
    --image-folder "${SQA_IMAGES}" \
    --answers-file "$ANSWERS" \
    --single-pred-prompt \
    --temperature "$TEMPERATURE" \
    --conv-mode vicuna_v1

"$PYTHON" llava/eval/eval_science_qa.py \
    --base-dir "$REPO_DIR/playground/data/eval/scienceqa" \
    --result-file "$ANSWERS" \
    --output-file "$REPO_DIR/playground/data/eval/scienceqa/answers/${TAG}_output.jsonl" \
    --output-result "$REPO_DIR/playground/data/eval/scienceqa/answers/${TAG}_result.json"
