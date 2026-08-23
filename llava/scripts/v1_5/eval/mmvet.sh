#!/bin/bash
# MM-Vet — generate + convert + official GPT-4 grading evaluator.
# Scoring requires OPENAI_API_KEY (or --openai-api-key) and an available
# gpt model on the configured endpoint (override GPT_MODEL if needed).
REPO_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_DIR"
TAG="${TAG:-hap}"
ANSWERS="$REPO_DIR/playground/data/eval/mm-vet/answers/${TAG}.jsonl"
RESULT="$REPO_DIR/playground/data/eval/mm-vet/results/${TAG}.json"

"$PYTHON" -m llava.eval.model_vqa \
    --model-path "$MODEL_PATH" \
    --model-base "$MODEL_BASE" \
    --question-file "${MMVET_QUESTIONS}" \
    --image-folder "${MMVET_IMAGES}" \
    --answers-file "$ANSWERS" \
    --temperature "$TEMPERATURE" \
    --conv-mode vicuna_v1

mkdir -p "$REPO_DIR/playground/data/eval/mm-vet/results"
"$PYTHON" scripts/convert_mmvet_for_eval.py \
    --src "$ANSWERS" \
    --dst "$RESULT"

"$PYTHON" eval_data/mm-vet/mm-vet_evaluator.py \
    --mmvet_path "${MMVET_META}" \
    --result_file "$RESULT" \
    --result_path "$REPO_DIR/playground/data/eval/mm-vet/results" \
    --gpt_model "${GPT_MODEL:-qwen3.6-27b}" \
    --num_run "${MMVET_NUM_RUN:-1}"
