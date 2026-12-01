#!/bin/bash
# gpu8 (all 8 experts on GPU) + expert-grouped executor: primary timing run, then profiled run.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
COMMON="--manifest data/prompts/robust_eval_200_v1.jsonl --history data/routing/diverse_scaling/history_200.pt \
  --cache-sizes 128 --predictors nn --tokens 64 --measured-pairs 1 --warmup-pairs-per-config 1"

unset MOE_PROFILE_EXPERTS MOE_PROFILE_TRANSFERS MOE_PROFILE_PREDICTIONS
MOE_SCHEDULER=gpu8 PYTHONPATH=src $PY -u experiments/benchmark_persistent.py $COMMON \
  --output-dir results/final_gpu8_nn_c128_t64_v1

export MOE_PROFILE_EXPERTS=1 MOE_PROFILE_TRANSFERS=1 MOE_PROFILE_PREDICTIONS=1
MOE_SCHEDULER=gpu8 PYTHONPATH=src $PY -u experiments/benchmark_profiled.py $COMMON \
  --reference-dir results/final_gpu8_nn_c128_t64_v1 \
  --output-dir results/final_gpu8_nn_c128_t64_profiled_v1
echo "GPU8 EVAL DONE"
