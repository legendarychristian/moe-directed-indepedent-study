#!/bin/bash
# 100-prompt confirmation of #8a and #8b (fresh dirs: the 10-prompt screens were run on an
# earlier commit, and benchmark_persistent.py refuses to mix commits in one output dir).
set -euo pipefail
cd "$(dirname "$0")/.."
COMMON="--manifest data/prompts/robust_eval_200_v1.jsonl --history data/routing/diverse_scaling/history_200.pt \
  --cache-sizes 128 --predictors nn --tokens 64 --measured-pairs 1 --warmup-pairs-per-config 1 --pin-experts --max-cells 100"
unset MOE_PROFILE_EXPERTS MOE_PROFILE_TRANSFERS MOE_PROFILE_PREDICTIONS
MOE_SCHEDULER=gpu8 PYTHONPATH=src .venv/bin/python -u experiments/benchmark_persistent.py $COMMON \
  --output-dir results/final_gpu8idx_nn_c128_t64_v2
MOE_SCHEDULER=misscpu MOE_MISS_GPU_SHARE=0.34 PYTHONPATH=src .venv/bin/python -u experiments/benchmark_persistent.py $COMMON \
  --output-dir results/final_misscpu_s0.34_nn_c128_t64_v2
echo "CONFIRM 100 DONE"
