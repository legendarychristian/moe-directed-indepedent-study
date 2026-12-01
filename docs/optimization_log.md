# Optimization log: hybrid MoE (MRS + expert-map prefetch) vs LRU baseline

Live dashboard (claude.ai, private until shared): https://claude.ai/artifact/UsjP2WrSASH6otAwb9ZUM2
Its data comes from `baseline-moe-system/export_dashboard_data.py`, which reads the run directories below.

Running record of each change to the study system, the axis it improves, whether
it changes cache decisions, and its measured effect. Update the results table
from the run directories with `baseline-moe-system/speed_table.py` (command at the end).

**Summary:** the study system went from 3.0× slower than the LRU baseline (13.53 s vs 4.44 s per prompt, #1)
to 1.74× faster (2.55 s, #8b), on the same 100 prompts and the same 128-expert GPU budget.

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
| 7 | **Prefetch ordering + guard**: enqueue prefetches after the layer's demand loads (`--defer-prefetch`); skip a prefetch whose victim has a higher MRS score (`--prefetch-guard`); no host sync on eviction when pinned | E, G | Deferral and the sync removal: **no** (gate passed). Guard: yes (prefetch ON only) | `cache.py`, `executor.py` | `final_gpu8defer_top8_…`, `final_gpu8guard_top8_…`, `final_gpu8guard_top8_t095_…` (10 prompts) |
| 8a | **One index upload per layer**: the executor built a CUDA index tensor per expert group with a blocking copy (host waited for the GPU between experts); now one non-blocking upload per layer | B | **No** (gate passed, 3 prompts) | `executor.py` | `final_gpu8idx_nn_c128_t64_v1` (10 prompts) |
| 8b | **misscpu**: in decode, uncached experts run on the CPU in bf16 (0.22 ms vs 0.47 ms to copy); the top share of misses by MRS score is still loaded and cached. `MOE_SCHEDULER=misscpu`, `MOE_MISS_GPU_SHARE` | A, D | Yes, intended. Tokens can differ (CPU bf16 numerics) | `scheduler.py`, `executor.py` | `final_misscpu_s{0.5,0.34,0.2}_nn_c128_t64_v1` (10 prompts) |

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
| #8a #6 + index fix, no prefetch | 0.40 s | 21.6 tok/s | 3.33 s | 4.07× | 1.33× as fast |
| #8a #6 + index fix, top-1 prefetch | 0.40 s | 20.7 tok/s | 3.44 s | 3.93× | 1.29× as fast |
| **#8b misscpu (34% of misses to GPU), no prefetch** | **0.40 s** | **29.3 tok/s** | **2.55 s** | **5.30×** | **1.74× as fast** |
| #8b misscpu (34% of misses to GPU), top-1 prefetch | 0.40 s | 27.2 tok/s | 2.72 s | 4.97× | 1.63× as fast |

Findings:
- **#2 executor (axis B):** TTFT 3.35 → 2.02 s; decode unchanged (one token per step, nothing to group).
- **#3 gpu8 (axis A):** the largest single step before pinning, 12.10 → 7.35 s.
- **#4 host fixes (axis C):** prefetch cost on gpu8 fell from +1.48 s to +0.18 s with identical prefetch decisions (GPU predictor search). No-prefetch time barely moved (7.35 → 7.28 s).
- **#5 top-8 prefetch (axis E):** 94% of prefetched experts are used (579/613 per prompt), but total transfers rise 5,945 → 6,437 because prefetches evict experts needed later; net +0.37 s. Only 119/756 predictions pass the 0.98 gate.
- **#6 pinned experts (axis D):** staging 3.19 s → 0; 7.28 → 3.81 s with identical cache decisions. The study is now faster than the LRU baseline (3.81 vs 4.44 s), because MRS needs 12% fewer expert loads (5,945 vs 6,742; hit rate 0.485 vs 0.415).
- **#8a index upload (axis B):** 3.81 → 3.33 s, identical tokens on 100/100 prompts and identical cache decisions.
- **#8b misscpu (axes A, D):** 3.33 → 2.55 s; GPU loads 5,945 → 3,211 per prompt, 2,788 expert runs on the CPU.
  Free-running tokens identical to #6 on 43/100 prompts; teacher-forced top-1 agreement 99.1%, all flips at bf16 ties (see #8 quality check).
- **Cache efficiency (axis F) is unchanged by #2–#6 efficiency work** (gates passed for #4 and #6: identical hits, misses, evictions and tokens).

## #7 screening (first 10 prompts, mean per prompt; baseline 4.45 s on these prompts)

Correction to the earlier plan: copies were already on a separate CUDA stream. The issue
was ordering: one FIFO copy stream, with layer L+1 prefetches enqueued before layer L's demand loads.

| Pinned gpu8, top-8 | Total OFF | Total ON | Prefetches | Useful | Total loads ON | Guard skips |
|---|---|---|---|---|---|---|
| #6 prefetch issued before demand loads | 3.83 s | 4.07 s | 614 | 580 | 6,457 | — |
| #7 deferred | 3.77 s | 4.05 s | 612 | 578 | 6,447 | — |
| #7 deferred + guard | 3.78 s | 3.89 s | 57 | 55 | 5,996 | 541 |
| #7 deferred + guard, threshold 0.95 | 3.86 s | 3.94 s | 154 | 147 | 6,064 | 1,586 |

OFF rows are identical work, so their 3.77–3.86 s spread is run-to-run noise (about ±0.05 s).

Findings:
- **Prefetch still does not pay off.** Deferral changed nothing (4.05 vs 4.07 s). The guard
  removes the extra loads (5,996 vs 5,978 with prefetch off) but also blocks 90% of prefetches.
  A predicted expert almost always has a lower MRS score than everything already cached.
- **Why there is no room to overlap:** decode is PCIe-bound. Copies take about 73% of the time,
  and the non-copy time per layer per token is about 1 ms, roughly 2 expert copies.
  Eight prefetches (3.8 ms) cannot hide in that window and delay the next layer's demand loads.
  The most prefetch could save at this budget is about 55–150 useful prefetches × 0.47 ms ≈ 0.03–0.07 s.
- **Remaining levers are bytes, not scheduling:** fewer loads (axis F: the cache policy) or smaller transfers.

## #8 screening (first 10 prompts, prefetch off unless noted; baseline 4.45 s)

| | TTFT | Decode | Total | vs baseline | GPU loads | CPU expert runs | Tokens identical to #6 |
|---|---|---|---|---|---|---|---|
| #6 pinned | 0.46 s | 18.7 tok/s | 3.83 s | 1.16× | 5,978 | 0 | 10/10 |
| #8a gpu8 + index fix | 0.40 s | 21.5 tok/s | 3.32 s | 1.34× | 5,978 | 0 | 10/10 |
| #8b misscpu, GPU share 0.5 | 0.40 s | 26.7 tok/s | 2.77 s | 1.61× | 3,640 | 2,325 | 6/10 |
| **#8b misscpu, GPU share 0.34** | **0.40 s** | **30.3 tok/s** | **2.48 s** | **1.80×** | 3,218 | 2,801 | 5/10 |
| #8b misscpu, GPU share 0.2 | 0.40 s | 29.7 tok/s | 2.53 s | 1.76× | 2,257 | 3,820 | 5/10 |

Prefetch ON is 0.14–0.20 s slower in every #8 configuration. Under misscpu, prefetch can change tokens
(it changes which experts run on the CPU), so the benchmark records that instead of failing.
With share 0.34, tokens first diverge from #6 at positions 15–43 in 5 of 10 prompts; output quality
was then checked (below). Hit rate is not comparable across these rows: CPU-run misses are not cache accesses.

**Quality check** (`tests/quality_misscpu.py`, 10 prompts × 64 positions, teacher-forced on #6's tokens, so every
mode sees identical inputs and any difference is purely numerical):

| Mode | Top-1 agreement with gpu8 | Mean KL (nats) | Logit gap (gpu8 top-1 vs top-2) where the top token changed |
|---|---|---|---|
| gpu8 (control) | 640/640 = 100% | 0 | — |
| misscpu, bf16 CPU math (#8b) | 634/640 = 99.1% | 9.1e-4 | 0, 0, 0, 0, 0, 0.0625 |
| misscpu, fp32 CPU math (diagnostic) | 629/640 = 98.3% | 1.4e-3 | 0 ×7, 0.0625, 0.125, 0.125, 0.25 |

Every bf16 flip is an exact tie in gpu8's bf16 logits (gap 0) or one bf16 step (0.0625); 4.4% of all positions
are that close. fp32 CPU math is not closer, so the flips come from any change in arithmetic order, not from
bf16 on the CPU. For comparison, the baseline (HF's native MoE) agrees with the study's tokens on 98.6% of positions.
The free-running divergence (5/10 prompts) is these tie flips followed by divergent continuations.

## Diagnostics behind each step

- **Why #2 and #3 (from the profiled gpu6 run, 200 prompts, mean per prompt):** 16.2 s total = CPU expert math 6.5 s + staging copies 2.7 s + exposed load wait 2.2 s + predictor lookup 1.3 s (prefetch on) + rest (per-token loop, hooks, attention).
- **Why #4/#5 (prefetch):** top-1 prefetch made ~70 useful prefetches per prompt (~35 ms of transfers hidden) for 1.3 s of CPU lookup; 0.98 gate passes 16% of predictions, 64% of accepted top-1 predictions correct. On gpu8, prefetch ON is 18–25% slower than OFF.
- **Why #6 (gpu8 timing run, first 50 prompts):** 7.38 s total, of which **staging 3.26 s (44%)**; 5,953 expert loads vs the baseline's 6,744 (MRS needs 12% fewer loads, hit rate 0.484 vs ~0.41). The gap to the baseline (2.9 s) is about the staging time.
- **Prefetch accuracy on the current system (profiled gpu8 + pinned, top-8 prefetch, first 20 prompts, `final_gpu8pin_top8_nn_c128_t64_profiled_v1`, script `results/run_logs/run_prefetch_profiled_20.sh`):** 15.9% of 756 predictions per prompt pass the 0.98 gate. Confident predictions: top-1 exact 63.1% (chance 1.6%), 84.8% of the 8 predicted experts are in the token's routed 8 (chance 12.5%); all predictions: 49.2% / 76.2%. Lookup 118 ms per prompt. On the 100-prompt timing runs, top-8 prefetch adds 613 copies and avoids 122 demand copies (+492 net, +8%); top-1 adds 67 and avoids 63. See `docs/findings.md`.
- **Cache efficiency (profiled, 200 prompts, gpu6 vs baseline):** study moves 61 GB/prompt vs 85 GB (−28%), hit rate 0.446 vs 0.413; GPU peak allocated equal (2.41 GiB).

## Where the remaining time goes (after #8b)

No-offload floor, measured the same way (all 1,024 experts resident on the GPU, HF native, first 10 prompts):
**0.65 s per prompt** (TTFT 0.03 s, 102 tok/s). #8b is 2.55 s, so offloading still costs about 1.9 s per prompt:

| | #8b | No offload | Gap |
|---|---|---|---|
| TTFT | 0.40 s | 0.03 s | ~0.37 s, mostly ~800 expert copies during prefill |
| Decode per token | 34 ms | 10 ms | ~24 ms: ~11 ms expert copies + CPU experts (in parallel), ~13 ms estimated host overhead (about 3 host↔GPU syncs per layer) |

The 11 ms / 13 ms split is an estimate from the counters, not a profile.

## Ideas: tried, rejected, and not yet tried

| Idea | Status | Outcome or reasoning |
|---|---|---|
| Grouped executor (#2) | done | TTFT 3.35 → 2.02 s |
| All 8 experts on GPU, gpu8 (#3) | done | 12.10 → 7.35 s |
| Host-overhead fixes (#4) | done | Prefetch cost on gpu8 +1.48 → +0.18 s |
| Top-8 prefetch (#5) | done | 94% of prefetches used, but they evict needed experts: loads 5,945 → 6,437, net slower |
| Top-4 prefetch | not run | Copies were serialized with demand loads, so the best case was a tie with no prefetch; superseded by #7 |
| Pinned experts (#6) | done | Removed 3.2 s of staging copies; first configuration faster than the baseline |
| Prefetch after demand loads + MRS eviction guard (#7) | done, no gain | Decode is PCIe-bound with ~1 ms per layer to overlap; guard blocks 90% of prefetches |
| Lower prefetch threshold 0.95 (#7) | done, no gain | More prefetches, still no net gain |
| One index upload per layer (#8a) | done | 3.81 → 3.33 s, identical decisions |
| Uncached decode experts on CPU, misscpu (#8b) | done | 3.33 → 2.55 s; GPU share 0.34 best of 0.2 / 0.34 / 0.5 |
| CPU expert math in fp32 instead of bf16 | rejected | Slower (0.8 ms vs 0.22 ms per expert) and no closer to gpu8 (98.3% vs 99.1% top-1) |
| Merge the 3 per-layer syncs into 1 | not tried | Est. 0.1–0.3 s/prompt; does not change cache decisions, so it is gateable |
| misscpu during prefill for experts with few tokens | not tried | Est. TTFT 0.40 → ~0.2 s |
| Per-layer adaptive GPU/CPU split of misses | not tried | Est. 0.05–0.1 s |
| MRS policy tuning (alpha, top-16 cutoff) | not tried | Research axis F; each 1% fewer loads ≈ 0.03 s before #8b, less after |
| fp8/int8 copies of CPU experts | rejected | Halves copy time but approximates the model and adds a new component |
| CUDA graphs / torch.compile | rejected | Would attack the 10 ms/token floor, but changes how the model runs (new structure) |
| Larger GPU expert budget | out of scope | Changes the experiment; a 3090 could hold all 1,024 experts (12 GiB), so 128 simulates a smaller GPU |
| Profiled runs (I/O + memory) for #2–#8 | not run | Only the original gpu6 system (#1) and the baseline have profiled I/O and memory numbers |

## Code version for each row

| Rows | How to reproduce |
|---|---|
| #8a, #8b | Current `HEAD` (see README) |
| #7 | `HEAD` with `--defer-prefetch` / `--prefetch-guard` (includes the #8a index fix, so timings run ~0.5 s lower than recorded) |
| #4, #5, #6 | Commit `28d3187` (`--prefetch-topk`, `--pin-experts`) |
| #1–#3 | Recorded results only: they ran on uncommitted intermediate code. #1 is the original per-token loop (based on `22e8b16`) |

The run scripts and logs are kept in `results/run_logs/` as a record. Some of them swap in code from a
session scratchpad, so they do not run as-is; the README's commands are the replicable versions.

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
  --run "#6 gpu8 + (4) + pinned, top-8 prefetch=$S/final_gpu8pin_top8_nn_c128_t64_v1@on" \
  --run "#8a #6 + index fix, no prefetch=$S/final_gpu8idx_nn_c128_t64_v2@off" \
  --run "#8b misscpu 34%, no prefetch=$S/final_misscpu_s0.34_nn_c128_t64_v2@off" \
  --reference "#1 gpu6, old loop, no prefetch"
```

Refresh the dashboard's numbers after a run finishes:

```bash
cd baseline-moe-system && python3 export_dashboard_data.py --prompts 100   # writes results/dashboard/*.json
```

Then upload `results/dashboard/speed.json` (and `iterations.json` if it changed) to the dashboard.

