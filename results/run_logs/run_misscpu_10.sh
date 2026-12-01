#!/bin/bash
# #8 screening on the first 10 prompts: uncached decode experts on the CPU (bf16).
#   control: gpu8 + one index upload per layer   results/final_gpu8idx_nn_c128_t64_v1
#   misscpu, GPU share of misses 0.34/0.2/0.5     results/final_misscpu_s<share>_nn_c128_t64_v1
set -euo pipefail
cd "$(dirname "$0")/.."
N=${N:-10}
COMMON="--manifest data/prompts/robust_eval_200_v1.jsonl --history data/routing/diverse_scaling/history_200.pt \
  --cache-sizes 128 --predictors nn --tokens 64 --measured-pairs 1 --warmup-pairs-per-config 1 --pin-experts"
unset MOE_PROFILE_EXPERTS MOE_PROFILE_TRANSFERS MOE_PROFILE_PREDICTIONS
run() {
  local sched=$1 out=$2; shift 2
  local need=$(( N - $(find "$out" -name summary.json 2>/dev/null | wc -l) ))
  (( need > 0 )) && MOE_SCHEDULER=$sched PYTHONPATH=src .venv/bin/python -u experiments/benchmark_persistent.py \
    $COMMON --max-cells $need --output-dir "$out" "$@"
  return 0
}
run gpu8 results/final_gpu8idx_nn_c128_t64_v1
for s in 0.34 0.2 0.5; do
  MOE_MISS_GPU_SHARE=$s run misscpu results/final_misscpu_s${s}_nn_c128_t64_v1
done
echo "MISSCPU RUNS DONE"
