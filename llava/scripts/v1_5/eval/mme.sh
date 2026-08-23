#!/bin/bash
# MME — perception + cognition (official MME evaluator)
REPO_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_DIR"
TAG="${TAG:-hap}"
MME_DIR="$REPO_DIR/playground/data/eval/MME"

"$PYTHON" -m llava.eval.model_vqa_loader \
    --model-path "$MODEL_PATH" \
    --model-base "$MODEL_BASE" \
    --question-file "${MME_QUESTIONS}" \
    --image-folder "${MME_IMAGES}" \
    --answers-file "$MME_DIR/answers/${TAG}.jsonl" \
    --temperature "$TEMPERATURE" \
    --conv-mode vicuna_v1

cd "$MME_DIR"
"$PYTHON" convert_answer_to_mme.py --experiment "$TAG"
"$PYTHON" eval_tool/calculation.py --results_dir "$MME_DIR/answers/$TAG"
