#!/bin/bash
# Prefetch accuracy on the current gpu8 + pinned system (top-8 expert-map prefetch), 20 prompts, profiled.
cd "$(dirname "$0")/../.."
MOE_SCHEDULER=gpu8 MOE_PROFILE_EXPERTS=1 MOE_PROFILE_TRANSFERS=1 MOE_PROFILE_PREDICTIONS=1 PYTHONPATH=src \
  .venv/bin/python -u experiments/benchmark_profiled.py \
  --manifest data/prompts/robust_eval_200_v1.jsonl --history data/routing/diverse_scaling/history_200.pt \
  --cache-sizes 128 --predictors nn --tokens 64 --measured-pairs 1 --warmup-pairs-per-config 1 \
  --pin-experts --prefetch-topk 8 --max-cells 20 \
  --reference-dir results/final_gpu8pin_top8_nn_c128_t64_v1 \
  --output-dir results/final_gpu8pin_top8_nn_c128_t64_profiled_v1
