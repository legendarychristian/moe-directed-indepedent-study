# Optimization log: hybrid MoE (MRS + expert-map prefetch) vs LRU baseline

Live dashboard (claude.ai, private until shared): https://claude.ai/artifact/UsjP2WrSASH6otAwb9ZUM2
Its data comes from `baseline-moe-system/export_dashboard_data.py`, which reads the run directories below.

Running record of each change to the study system, the axis it improves, whether
it changes cache decisions, and its measured effect. Update the results table
from the run directories with `baseline-moe-system/speed_table.py` (command at the end).

## Fixed setup (all rows)

| | |
|---|---|
| Model | allenai/OLMoE-1B-7B-0924-Instruct, bf16 (16 layers × 64 experts, top-8 routing) |
| Hardware | NVIDIA RTX 3090 (24 GB), PCIe 4 |
| Workload | first 100 prompts of `data/prompts/robust_eval_200_v1.jsonl`, 64 generated tokens, cold cache per prompt, 1 warmup per configuration |
| GPU expert budget | 128 experts (study: one shared MRS cache, alpha 0.5; baseline: 16 per-layer LRU caches × 8 slots) |
| Predictor | nearest-neighbour expert maps, `data/routing/diverse_scaling/history_200.pt`, threshold 0.98 |
| Timing | unprofiled `benchmark_persistent.py` (CUDA sync + timestamp per token). Profiling flags add ~2.7 s/prompt, so profiled runs are only used for I/O and memory breakdowns |

## Axes of improvement

| Axis | Question it answers | Main metric |
|---|---|---|
| **A. Placement** | Where does expert math run (CPU vs GPU)? | total time, TTFT |
| **B. Executor overhead** | How much Python/kernel-launch work per (token, expert)? | TTFT (prefill-heavy) |
| **C. Host control overhead** | Syncs and Python work in router hook / MRS update / predictor | decode tok/s, prefetch cost |
| **D. Transfer path** | How expert bytes get from CPU RAM to GPU (staging vs pinned) | `staging_ms`, total time |
| **E. Prefetch coverage** | How many expert loads are predicted and hidden | useful prefetches, ON vs OFF time |
| **F. Cache efficiency** *(the research axis)* | How many loads does the eviction policy cause? | hit rate, expert loads, bytes moved |
| **G. Overlap** *(planned)* | Do transfers run behind compute? | exposed load wait |

Efficiency changes (B, C, D) are required to leave **F untouched**: with prefetch off, hits,
misses, evictions and generated tokens must equal the previous run exactly
(`tests/verify_mrs_unchanged.py`).

## Iterations

| # | Change | Axis | Changes cache decisions? | Code | Timing run (results/…) |
|---|---|---|---|---|---|
| 0 | **Baseline**: per-layer LRU, all experts on GPU, grouped by expert, no prefetch | — | — | `baseline-moe-system/eval_vs_study.py` | `baseline-moe-system/results/vs_study_c128_t64` (200 prompts) |
| 1 | **Original study system**: gpu6 (ranks 6–7 on CPU), per-token loop, top-1 prefetch | — | — | original `executor.py` | `final_gpu6_nn_c128_t64_v1` (200) |
| 2 | **Grouped executor**: one cache lookup + one matmul per (expert, device) per layer | B | Same policy; prefill now groups tokens, so accesses within one forward happen in a different order. Hit rate is still counted per (token, rank) access | `executor.py`, `cache.demand(accesses=)` | `final_gpu6grp_nn_c128_t64_v1` |
| 3 | **gpu8**: all 8 experts on GPU (no CPU math, no activation round trips) | A | Yes (more GPU accesses); intended | `scheduler.py` | `final_gpu8_nn_c128_t64_v1` |
| 4 | **Host overhead (4)**: one D2H per layer instead of two, vectorized float64 MRS update, predictor search on GPU | C | **No**: MRS priorities bit-identical, 0/3000 victim changes, 0/3600 top-1 prediction changes (CPU test); GPU gate in `run_speed_matrix_100.sh` | `runtime.py`, `cache.py`, `predictor.py` | `final_gpu8opt_top1_nn_c128_t64_v1` (OFF rows) |
| 5 | **Top-8 prefetch**: prefetch the 8 highest experts of the nearest-neighbour map | E | Yes (prefetch ON only); intended | `predictor.predict_topk`, `--prefetch-topk 8` | `final_gpu8opt_top8_nn_c128_t64_v1` |
| 6 | **Pinned experts**: pin CPU expert weights once, copy directly, no staging buffers | D | **No** (gated by `tests/verify_mrs_unchanged.py --pin-experts`) | `model.py`, `cache.py`, `--pin-experts` | `final_gpu8pin_top8_nn_c128_t64_v1` |
| 7 | *Planned*: issue all of a layer's loads up front, overlap with compute | G | Slightly (in-flight experts must be protected from eviction): run as a separate ablation | `executor.py` | — |

## Results (end-to-end, mean per prompt)

First 100 prompts, all runs complete (`baseline-moe-system/results/speed_table_100.txt`).

| | TTFT | Decode | Total per prompt | Speedup vs #1 | vs baseline |
|---|---|---|---|---|---|
| #0 Baseline LRU | 0.47 s | 15.9 tok/s | 4.44 s | 3.05× | — |
| #1 gpu6, old loop, no prefetch | 3.35 s | 6.5 tok/s | 13.53 s | 1.00× | 0.33× as fast |
| #1 gpu6, old loop, top-1 prefetch | 3.31 s | 5.8 tok/s | 14.37 s | 0.94× | 0.31× as fast |
| #2 gpu6, grouped, no prefetch | 2.02 s | 6.3 tok/s | 12.10 s | 1.12× | 0.37× as fast |
| #2 gpu6, grouped, top-1 prefetch | 2.01 s | 5.4 tok/s | 13.80 s | 0.98× | 0.32× as fast |
| #3 gpu8, grouped, no prefetch | 0.88 s | 9.8 tok/s | 7.35 s | 1.84× | 0.60× as fast |
| #3 gpu8, grouped, top-1 prefetch | 0.88 s | 7.9 tok/s | 8.83 s | 1.53× | 0.50× as fast |
| #4 gpu8 + (4), no prefetch | 0.88 s | 9.9 tok/s | 7.28 s | 1.86× | 0.61× as fast |
| #4 gpu8 + (4), top-1 prefetch | 0.88 s | 9.6 tok/s | 7.46 s | 1.81× | 0.60× as fast |
| #5 gpu8 + (4), top-8 prefetch | 0.87 s | 9.3 tok/s | 7.66 s | 1.77× | 0.58× as fast |
| **#6 gpu8 + (4) + pinned, no prefetch** | **0.46 s** | **18.8 tok/s** | **3.81 s** | **3.56×** | **1.17× as fast** |
| #6 gpu8 + (4) + pinned, top-8 prefetch | 0.46 s | 17.4 tok/s | 4.08 s | 3.31× | 1.09× as fast |

Findings:
- **#2 executor (axis B):** TTFT 3.35 → 2.02 s; decode unchanged (one token per step, nothing to group).
- **#3 gpu8 (axis A):** the largest single step before pinning, 12.10 → 7.35 s.
- **#4 host fixes (axis C):** prefetch cost on gpu8 fell from +1.48 s to +0.18 s with identical prefetch decisions (GPU predictor search). No-prefetch time barely moved (7.35 → 7.28 s).
- **#5 top-8 prefetch (axis E):** 94% of prefetched experts are used (579/613 per prompt), but total transfers rise 5,945 → 6,437 because prefetches evict experts needed later; net +0.37 s. Only 119/756 predictions pass the 0.98 gate.
- **#6 pinned experts (axis D):** staging 3.19 s → 0; 7.28 → 3.81 s with identical cache decisions. The study is now faster than the LRU baseline (3.81 vs 4.44 s), because MRS needs 12% fewer expert loads (5,945 vs 6,742; hit rate 0.485 vs 0.415).
- **Cache efficiency (axis F) is unchanged by #2–#6 efficiency work** (gates passed for #4 and #6: identical hits, misses, evictions and tokens).

## Diagnostics behind each step

- **Why #2 and #3 (from the profiled gpu6 run, 200 prompts, mean per prompt):** 16.2 s total = CPU expert math 6.5 s + staging copies 2.7 s + exposed load wait 2.2 s + predictor lookup 1.3 s (prefetch on) + rest (per-token loop, hooks, attention).
- **Why #4/#5 (prefetch):** top-1 prefetch made ~70 useful prefetches per prompt (~35 ms of transfers hidden) for 1.3 s of CPU lookup; 0.98 gate passes 16% of predictions, 64% of accepted top-1 predictions correct. On gpu8, prefetch ON is 18–25% slower than OFF.
- **Why #6 (gpu8 timing run, first 50 prompts):** 7.38 s total, of which **staging 3.26 s (44%)**; 5,953 expert loads vs the baseline's 6,744 (MRS needs 12% fewer loads, hit rate 0.484 vs ~0.41). The gap to the baseline (2.9 s) is about the staging time.
- **Cache efficiency (profiled, 200 prompts, gpu6 vs baseline):** study moves 61 GB/prompt vs 85 GB (−28%), hit rate 0.446 vs 0.413; GPU peak allocated equal (2.41 GiB).

## Runs: done / running / to do

| Run | Status |
|---|---|
| Baseline (200 prompts, profiled schema) | done |
| #1 gpu6 old loop: timing + profiled (200) | done |
| #3 gpu8 grouped: timing (100) | done |
| #2 gpu6 grouped: timing (100) | done |
| #4/#5: GPU gate (passed), top-8 and top-1 timing (100) | done |
| #6 pinned: GPU gate (passed), top-8 timing (100) | done |
| Profiled runs (I/O + memory) for #2–#6 | to do, after timing: `benchmark_profiled.py --reference-dir <timing dir>` |
| Resume any run to 200 prompts | optional: same command without `--max-cells` |

## Regenerate the results table

```bash
cd baseline-moe-system
S=../moe-directed-indepedent-study/results
python3 speed_table.py --prompts 100 --baseline results/vs_study_c128_t64/profile_runs.csv \
  --run "#1 gpu6, old loop=$S/final_gpu6_nn_c128_t64_v1" \
  --run "#2 gpu6, grouped=$S/final_gpu6grp_nn_c128_t64_v1" \
  --run "#3 gpu8, grouped=$S/final_gpu8_nn_c128_t64_v1" \
  --run "#4 gpu8 + (4), no prefetch=$S/final_gpu8opt_top1_nn_c128_t64_v1@off" \
  --run "#4 gpu8 + (4), top-1 prefetch=$S/final_gpu8opt_top1_nn_c128_t64_v1@on" \
  --run "#5 gpu8 + (4), top-8 prefetch=$S/final_gpu8opt_top8_nn_c128_t64_v1@on" \
  --run "#6 gpu8 + (4) + pinned, no prefetch=$S/final_gpu8pin_top8_nn_c128_t64_v1@off" \
  --run "#6 gpu8 + (4) + pinned, top-8 prefetch=$S/final_gpu8pin_top8_nn_c128_t64_v1@on"
```

Refresh the dashboard's numbers after a run finishes:

```bash
cd baseline-moe-system && python3 export_dashboard_data.py --prompts 100   # writes results/dashboard/*.json
```

Then upload `results/dashboard/speed.json` to the dashboard (replacing the "Speed per configuration" file).

