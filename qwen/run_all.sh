#!/bin/bash
# ============================================================================
# HAP Qwen2.5-VL-7B evaluation driver (VLMEvalKit)
#
# Usage:
#   bash run_all.sh baseline            # original (HAP disabled): POPE + RealWorldQA
#   bash run_all.sh hap_default         # HAP stock formula, all 5 benchmarks
#   bash run_all.sh hap_custom          # HAP with env overrides, all 5 benchmarks
#
# HAP hyper-parameters (export before running, see plan.md §5):
#   HAP_POSITIONS       prune layers, default [9,18,25]
#   HAP_BUDGETS         per-prune budget override; empty => paper formula int(N/(g+1)^2)
#   HAP_ATTN_WEIGHTS    "raw" | "softmax"
#   HAP_HEAD_TEMP       HAP_head temperature (0.25)
#   HAP_GROUP           PAQ bucket size (9)
#   HAP_VERBOSE         1 => per-sample prune ratios
#   HAP_DISABLE         1 => bypass HAP (acts as the original model)
# ============================================================================
set -u

CONDA_ENV="${CONDA_ENV:-vlm-r2}"   # transformers 4.57 + flash_attn 2.8.3 (paper-faithful env)
GPU="${GPU:-3}"
VK_DIR="${VK_DIR:-/path/to/VLMEvalKit}"
MODEL="${MODEL:-Qwen2.5-VL-7B-Instruct-HAP}"
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_ROOT="${OUT_ROOT:-$BASE_DIR/outputs}"

DATASETS=("MME" "POPE" "AI2D_TEST" "RealWorldQA")

source activate "$CONDA_ENV" 2>/dev/null || conda activate "$CONDA_ENV"
cd "$VK_DIR" || { echo "FAIL: cannot cd $VK_DIR"; exit 1; }

# eager attention on large images peaks high; reduce allocator fragmentation
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

run_one() {
    local data="$1" outdir="$2"
    # --judge exact_matching avoids the GPT-4 judge (no OpenAI API on this box); all 5
    # benchmarks here (MME/POPE/AI2D/SEED2+/RWQA) are exact-match / rule scored.
    CUDA_VISIBLE_DEVICES="$GPU" python run.py --data "$data" --model "$MODEL" --verbose \
        --judge exact_matching --work-dir "$outdir"
}

case "${1:-hap_default}" in
    baseline)
        OUT="$OUT_ROOT/baseline"
        export HAP_DISABLE=1
        echo "== Baseline (HAP disabled) =="
        run_one "RealWorldQA" "$OUT"
        run_one "POPE" "$OUT"
        ;;
    hap_default)
        OUT="$OUT_ROOT/hap_default"
        unset HAP_DISABLE
        export HAP_POSITIONS="${HAP_POSITIONS:-}"
        export HAP_BUDGETS="${HAP_BUDGETS:-}"
        echo "== HAP default (paper formula) =="
        for d in "${DATASETS[@]}"; do run_one "$d" "$OUT"; done
        ;;
    hap_custom)
        OUT="$OUT_ROOT/hap_custom"
        unset HAP_DISABLE
        echo "== HAP custom =="
        echo "  POSITIONS=${HAP_POSITIONS:-default} BUDGETS=${HAP_BUDGETS:-paper-formula} ATTN=${HAP_ATTN_WEIGHTS:-raw}"
        for d in "${DATASETS[@]}"; do run_one "$d" "$OUT"; done
        ;;
    *)
        echo "Usage: $0 {baseline|hap_default|hap_custom}"; exit 1;;
esac

echo "All tasks completed."
