# Hybrid MoE offloading: MRS expert cache + expert-map prefetch

Runs `allenai/OLMoE-1B-7B-0924-Instruct` (16 layers × 64 experts, top-8 routing, bf16) with only
**128 of its 1,024 experts on the GPU**. The rest stay in CPU RAM. On each layer, an uncached expert is
either copied to the GPU or, in the final configuration, computed on the CPU. Pieces:

- **MRS cache** (`src/moe_hybrid/cache.py`): one shared 128-slot GPU cache. Eviction uses an
  exponentially averaged router-probability score per (layer, expert), alpha 0.5.
- **Expert-map predictor** (`src/moe_hybrid/predictor.py`): a nearest-neighbour lookup over the routing
  maps of 200 history prompts. It predicts the next layer's experts for prefetch, gated at similarity 0.98.
- **Scheduler** (`src/moe_hybrid/scheduler.py`, `MOE_SCHEDULER`):
  - `gpu6`: ranks 6–7 of each token's experts run on the CPU (the original design).
  - `gpu8`: all 8 run on the GPU.
  - `misscpu`: as gpu8, except that in decode most uncached experts run on the CPU in bf16. The top
    `MOE_MISS_GPU_SHARE` (default 0.34) of them by MRS score are still copied to the GPU and cached.

It is evaluated against an LRU baseline (16 per-layer LRU caches × 8 slots, same 128-expert budget) in the
companion repo [`baseline-moe-system`](https://github.com/legendarychristian/baseline-moe-system).

## Results

First 100 prompts of `data/prompts/robust_eval_200_v1.jsonl`, 64 generated tokens, cold cache per prompt,
RTX 3090 (PCIe 4). Mean per prompt, prefetch off:

| | TTFT | Decode | Total | vs baseline |
|---|---|---|---|---|
| LRU baseline | 0.47 s | 15.9 tok/s | 4.44 s | — |
| #1 original study system (gpu6, per-token loop) | 3.35 s | 6.5 tok/s | 13.53 s | 0.33× |
| #6 gpu8 + host fixes + pinned experts | 0.46 s | 18.8 tok/s | 3.81 s | 1.17× |
| #8a #6 + one index upload per layer | 0.40 s | 21.6 tok/s | 3.33 s | 1.33× |
| **#8b misscpu** | **0.40 s** | **29.3 tok/s** | **2.55 s** | **1.74×** |
| *No offloading (all experts on GPU), for reference* | 0.03 s | 102 tok/s | 0.65 s | — |

#8b's teacher-forced top-1 agreement with gpu8 is 99.1%. Every disagreement is at an exact bf16 tie.
**[`docs/findings.md`](docs/findings.md) is the short write-up with charts** (regenerate them with `docs/make_figures.py`). **[`docs/optimization_log.md`](docs/optimization_log.md) is the full record**: every iteration (#1–#8), the
axis each one targets, all result tables, diagnostics, the quality check, and ideas tried, rejected
and not yet tried.

## Layout

```
src/moe_hybrid/          runtime: model loading, cache, predictor, executor, scheduler, router hooks, profiling
experiments/
  benchmark_persistent.py   timing runs (the results above); resumable, one output dir per configuration
  benchmark_profiled.py     instrumented runs (I/O, memory, prediction accuracy); used for #1's breakdown
  collect_expert_maps.py    builds the predictor's history file from a prompt manifest
tests/
  verify_mrs_unchanged.py   replays prompts and checks tokens + cache counters against a stored run
  quality_misscpu.py        teacher-forced logit comparison: gpu8 vs misscpu (bf16 and fp32 CPU math)
data/prompts/            robust_eval_200_v1.jsonl (evaluation), history_train_diverse_200_v1.jsonl (history)
data/routing/diverse_scaling/history_200.pt   predictor history (200 prompts × 64 steps × 16 layers × 64)
results/                 every run in the optimization log; results/run_logs/ holds the original run scripts and logs
docs/findings.md, docs/make_figures.py, docs/figures/   write-up, chart script, generated charts + summary CSVs
docs/optimization_log.md
```

## Setup

Python 3.12. Tested with torch 2.15.0+cu132, transformers 5.23.0 and numpy 2.5.5 on an RTX 3090
(24 GB) with 62 GB of RAM. The CPU path in `misscpu` is fastest on a CPU with AVX-512 bf16.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# The code loads the model with local_files_only=True, so download it once:
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('allenai/OLMoE-1B-7B-0924-Instruct')"
```

All commands below run from the repo root with `PYTHONPATH=src`.

## Replicate

**1. Correctness checks (a few minutes each).** These replay the first prompts and require identical generated
tokens and identical hits, misses, evictions and loads to the stored 100-prompt runs:

```bash
MOE_SCHEDULER=gpu8    PYTHONPATH=src .venv/bin/python tests/verify_mrs_unchanged.py --pin-experts --prompts 3 \
  --reference-dir results/final_gpu8idx_nn_c128_t64_v2          # #8a
MOE_SCHEDULER=misscpu PYTHONPATH=src .venv/bin/python tests/verify_mrs_unchanged.py --pin-experts --prompts 3 \
  --reference-dir results/final_misscpu_s0.34_nn_c128_t64_v2    # #8b
MOE_SCHEDULER=misscpu PYTHONPATH=src .venv/bin/python tests/quality_misscpu.py --prompts 10 \
  --reference-dir results/final_gpu8pin_top8_nn_c128_t64_v1     # 99.1% top-1 agreement, flips only at ties
```

**2. Timing runs (about 15 minutes each for 100 prompts).** Each run measures prefetch off and on. Use a new
`--output-dir`: the benchmark refuses to add to a directory written by a different git commit.

```bash
COMMON="--manifest data/prompts/robust_eval_200_v1.jsonl --history data/routing/diverse_scaling/history_200.pt \
  --cache-sizes 128 --predictors nn --tokens 64 --measured-pairs 1 --warmup-pairs-per-config 1 --pin-experts --max-cells 100"
MOE_SCHEDULER=gpu8 PYTHONPATH=src .venv/bin/python -u experiments/benchmark_persistent.py $COMMON \
  --output-dir results/repro_gpu8                                   # #8a
MOE_SCHEDULER=misscpu MOE_MISS_GPU_SHARE=0.34 PYTHONPATH=src .venv/bin/python -u experiments/benchmark_persistent.py $COMMON \
  --output-dir results/repro_misscpu                                # #8b
```

Other options:
- `--prefetch-topk N`: prefetch the top N experts of each accepted prediction (default 1).
- `--defer-prefetch`, `--prefetch-guard`, `--threshold`: the #7 variants.
- Drop `--max-cells` to run all 200 prompts.
- Absolute timings depend on the PCIe link and CPU memory bandwidth (26.8 GB/s and ~56 GB/s here).

**3. Baseline and comparison table.** In `baseline-moe-system` (see its README, Part 4):
- `eval_vs_study.py` produces the LRU baseline in the same CSV schema.
- `speed_table.py --prompts 100 --baseline … --run "LABEL=DIR@off" …` prints the table above. The full
  command for every row is at the end of `docs/optimization_log.md`.

**4. Regenerating the predictor history (optional; runtime not measured).** The shipped `history_200.pt` is exactly this output:

```bash
PYTHONPATH=src .venv/bin/python experiments/collect_expert_maps.py \
  --manifest data/prompts/history_train_diverse_200_v1.jsonl --new-tokens 64 \
  --output data/routing/diverse_scaling/history_200.pt
```

## Environment variables

| Variable | Meaning |
|---|---|
| `MOE_SCHEDULER` | `gpu6`, `gpu8` or `misscpu` (also `fixed`, `gpu4`) |
| `MOE_MISS_GPU_SHARE` | misscpu only: share of a decode step's misses still copied to the GPU (default 0.34) |
| `MOE_PROFILE_EXPERTS`, `MOE_PROFILE_TRANSFERS`, `MOE_PROFILE_PREDICTIONS` | instrumentation for `benchmark_profiled.py` (adds ~2.7 s per prompt; do not use for timing) |
