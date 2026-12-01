#!/bin/bash
# After run_speed_matrix_100.sh: swap in expert pinning (no staging copies), verify
# MRS decisions are unchanged, then time gpu8 + (4) + pinned with top-8 prefetch
# (its prefetch-OFF rows are "gpu8 + (4) + pinned, no prefetch") on the first 100 prompts.
set -euo pipefail
cd "$(dirname "$0")/.."
DEV=/tmp/claude-0/-workspace/f16169f9-fb16-4abc-8324-871a76c669a3/scratchpad/dev_pin
PY=.venv/bin/python

while [ -n "${WAIT_PID:-}" ] && [ -e "/proc/$WAIT_PID" ]; do sleep 30; done
grep -q "SPEED MATRIX DONE" results/run_speed_matrix_100.log || { echo "speed matrix did not finish; aborting"; exit 1; }

for f in model.py cache.py inference.py predictor.py profiling.py runtime.py; do cp "$DEV/src/moe_hybrid/$f" src/moe_hybrid/$f; done
for f in benchmark_persistent.py benchmark_profiled.py; do cp "$DEV/experiments/$f" experiments/$f; done
cp "$DEV/tests_verify_mrs_unchanged.py" tests/verify_mrs_unchanged.py
echo "Pinning code swapped in"
unset MOE_PROFILE_EXPERTS MOE_PROFILE_TRANSFERS MOE_PROFILE_PREDICTIONS

MOE_SCHEDULER=gpu8 PYTHONPATH=src $PY -u tests/verify_mrs_unchanged.py --pin-experts \
  --reference-dir results/final_gpu8_nn_c128_t64_v1 --prompts 3

MOE_SCHEDULER=gpu8 PYTHONPATH=src $PY -u experiments/benchmark_persistent.py \
  --manifest data/prompts/robust_eval_200_v1.jsonl --history data/routing/diverse_scaling/history_200.pt \
  --cache-sizes 128 --predictors nn --tokens 64 --measured-pairs 1 --warmup-pairs-per-config 1 \
  --prefetch-topk 8 --pin-experts --max-cells 100 --output-dir results/final_gpu8pin_top8_nn_c128_t64_v1
echo "PIN RUN DONE"
