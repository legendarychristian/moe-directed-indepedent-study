#!/bin/bash
# Timing-only (unprofiled) matrix on the first 100 prompts of robust_eval_200_v1.
# Every run uses the full 200-prompt manifest with --max-cells, so each output dir
# can later be resumed to 200 by rerunning the same command without --max-cells.
#
#   gpu6, grouped executor            results/final_gpu6grp_nn_c128_t64_v1
#   gpu8, grouped executor            results/final_gpu8_nn_c128_t64_v1          (resumed)
#   --- swap in (4): one D2H per layer, vectorized MRS, GPU predictor; top-k prefetch ---
#   gpu8 + (4), top-8 prefetch        results/final_gpu8opt_top8_nn_c128_t64_v1
#   gpu8 + (4), top-1 prefetch        results/final_gpu8opt_top1_nn_c128_t64_v1
set -euo pipefail
cd "$(dirname "$0")/.."
DEV=/tmp/claude-0/-workspace/f16169f9-fb16-4abc-8324-871a76c669a3/scratchpad/dev
BACKUP=/tmp/claude-0/-workspace/f16169f9-fb16-4abc-8324-871a76c669a3/scratchpad/pre_opt_backup
PY=.venv/bin/python
N=100
COMMON="--manifest data/prompts/robust_eval_200_v1.jsonl --history data/routing/diverse_scaling/history_200.pt \
  --cache-sizes 128 --predictors nn --tokens 64 --measured-pairs 1 --warmup-pairs-per-config 1"
unset MOE_PROFILE_EXPERTS MOE_PROFILE_TRANSFERS MOE_PROFILE_PREDICTIONS

done_count() {  # completed cases in an output dir
  find "$1" -name summary.json 2>/dev/null | wc -l
}
timing_run() {  # $1 scheduler, $2 output dir, extra args...
  local sched=$1 out=$2; shift 2
  local need=$(( N - $(done_count "$out") ))
  if (( need > 0 )); then
    MOE_SCHEDULER=$sched PYTHONPATH=src $PY -u experiments/benchmark_persistent.py $COMMON \
      --max-cells $need --output-dir "$out" "$@"
  fi
}

# Pre-(4) code: grouped executor only.
timing_run gpu8 results/final_gpu8_nn_c128_t64_v1
timing_run gpu6 results/final_gpu6grp_nn_c128_t64_v1

# Swap in (4) + top-k prefetch (originals backed up).
mkdir -p "$BACKUP/src/moe_hybrid" "$BACKUP/experiments"
for f in cache.py inference.py predictor.py profiling.py runtime.py; do
  cp src/moe_hybrid/$f "$BACKUP/src/moe_hybrid/$f"; cp "$DEV/src/moe_hybrid/$f" src/moe_hybrid/$f
done
for f in benchmark_persistent.py benchmark_profiled.py; do
  cp experiments/$f "$BACKUP/experiments/$f"; cp "$DEV/experiments/$f" experiments/$f
done
cp "$DEV/tests_verify_mrs_unchanged.py" tests/verify_mrs_unchanged.py
echo "Optimized code swapped in (backup in $BACKUP)"

# Gate: with prefetch OFF, cache decisions must match the pre-(4) gpu8 run exactly.
MOE_SCHEDULER=gpu8 PYTHONPATH=src $PY -u tests/verify_mrs_unchanged.py \
  --reference-dir results/final_gpu8_nn_c128_t64_v1 --prompts 3

timing_run gpu8 results/final_gpu8opt_top8_nn_c128_t64_v1 --prefetch-topk 8
timing_run gpu8 results/final_gpu8opt_top1_nn_c128_t64_v1 --prefetch-topk 1
echo "SPEED MATRIX DONE"
