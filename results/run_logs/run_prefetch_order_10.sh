#!/bin/bash
# #7 screening on the first 10 prompts (resumable to 100/200 by raising --max-cells / dropping it).
#   deferred top-8                 results/final_gpu8defer_top8_nn_c128_t64_v1
#   deferred top-8 + guard         results/final_gpu8guard_top8_nn_c128_t64_v1
#   deferred top-8 + guard, 0.95   results/final_gpu8guard_top8_t095_nn_c128_t64_v1
set -euo pipefail
cd "$(dirname "$0")/.."
N=${N:-10}
COMMON="--manifest data/prompts/robust_eval_200_v1.jsonl --history data/routing/diverse_scaling/history_200.pt \
  --cache-sizes 128 --predictors nn --tokens 64 --measured-pairs 1 --warmup-pairs-per-config 1 \
  --pin-experts --prefetch-topk 8 --defer-prefetch"
unset MOE_PROFILE_EXPERTS MOE_PROFILE_TRANSFERS MOE_PROFILE_PREDICTIONS
run() {
  local out=$1; shift
  local need=$(( N - $(find "$out" -name summary.json 2>/dev/null | wc -l) ))
  (( need > 0 )) && MOE_SCHEDULER=gpu8 PYTHONPATH=src .venv/bin/python -u experiments/benchmark_persistent.py \
    $COMMON --max-cells $need --output-dir "$out" "$@"
  return 0
}
run results/final_gpu8defer_top8_nn_c128_t64_v1
run results/final_gpu8guard_top8_nn_c128_t64_v1 --prefetch-guard
run results/final_gpu8guard_top8_t095_nn_c128_t64_v1 --prefetch-guard --threshold 0.95
echo "PREFETCH ORDER RUNS DONE"
