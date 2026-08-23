#!/bin/bash
# Run baseline (no pruning, tag=orig) THEN HAP (64 tokens, tag=hap) for the
# remaining benchmarks, cheapest first. Per-run logs are saved as
# logs/<bench>_<tag>.log so collect_results can aggregate both rows.
set -u
cd "$(dirname "$0")"
mkdir -p logs
for b in mme mmvet textvqa pope gqa; do
  echo "===== BASELINE $b ====="
  HAP_PRUNING=0 TAG=orig bash run_all.sh "$b" || echo "!!! $b baseline failed (exit $?)"
  [ -f "logs/$b.log" ] && cp "logs/$b.log" "logs/${b}_orig.log"
  echo "===== HAP $b ====="
  HAP_PRUNING=1 PRUNE_MIN_TOKENS="${PRUNE_MIN_TOKENS:-64}" TAG=hap bash run_all.sh "$b" || echo "!!! $b hap failed (exit $?)"
  [ -f "logs/$b.log" ] && cp "logs/$b.log" "logs/${b}_hap.log"
done
echo "===== ALL DONE ====="
