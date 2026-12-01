# Running a mixture-of-experts model with most of its experts off the GPU

OLMoE-1B-7B Instruct · 128 of 1,024 experts on the GPU · RTX 3090

The model has 1,024 "expert" blocks, but only 128 fit in the GPU budget we set. The rest live in CPU memory and
have to be fetched when the model needs them. We compared our system (a smarter cache plus a predictor) against a
simple baseline from Activity 2, then tuned it over eight rounds.

**Result: 1.74× faster than the baseline**, after starting out 3× slower. Same model, same 100 prompts, same GPU
memory.

Expert-map prediction turned out to be accurate, but prefetching with it made every version slower. On a single
consumer GPU there is no spare memory or link time for early copies to use
([details](#expert-map-prefetching-accurate-predictions-but-not-a-win)).

| | Our system (final) | Baseline |
|---|---|---|
| Time per prompt | **2.55 s** | 4.44 s |
| Generation speed | **29.3 tok/s** | 15.9 tok/s |
| Data copied to the GPU per prompt | **40 GB** | 85 GB |
| Cache hit rate | **48%** | 42% |
| GPU expert budget | 128 slots (1.5 GiB) | 128 slots (1.5 GiB) |

Means over the first 100 prompts of the evaluation set, 64 generated tokens each, cache emptied before every prompt.
Every figure and number below is produced by [`make_figures.py`](make_figures.py) from the run CSVs
(see [Reproduce](#reproduce)).

## What the two systems do differently

**Baseline (Activity 2).** Each of the 16 layers keeps its own 8 most recently used experts on the GPU. Anything else
is copied over when needed. No prediction.

**Our system.** Two parts:
- **An MRS cache.** MRS stands for most-relevant score. It is one shared pool of 128 GPU slots across all layers. When
  it needs room, it evicts the expert the model has been relying on least, judged by a running average of the
  router's scores (details [below](#how-the-mrs-cache-decides-what-to-keep)).
- **An expert-map predictor.** It looks up similar past prompts to guess the next layer's experts and fetch them
  early.

Every expert is 12 MiB. Copying one across PCIe takes about 0.47 ms, and a single token touches 8 experts in each of
16 layers. Most of this project is about that copy.

## Inference speed: from 3× slower to 1.74× faster

![Seconds per prompt for each version](figures/speed.png)

| Version | First token | Generation | Per prompt | vs baseline |
|---|---|---|---|---|
| Baseline (Activity 2) | 0.47 s | 15.9 tok/s | 4.44 s | 1.00× |
| Our system, as first built (#1) | 3.35 s | 6.5 tok/s | 13.53 s | 0.33× |
| After pinned memory (#6) | 0.46 s | 18.8 tok/s | 3.81 s | 1.17× |
| **Final (#8b)** | **0.40 s** | **29.3 tok/s** | **2.55 s** | **1.74×** |
| Everything on the GPU, no offloading (reference) | 0.03 s | 102 tok/s | 0.65 s | — |

## How we got there

The first version had the better cache but was much slower. Profiling showed why: of its 13.5 s per prompt, about
6.4 s went to doing expert math on the CPU in 32-bit floats, and another 2.6 s to copying weights through an extra
buffer. Every big gain after that came from removing one of these costs. Three changes did most of the work.

- **#2 Batch the work per expert (13.5 → 12.1 s).** The original code looped over every token and expert one at a
  time. Grouping tokens by expert cut the time to first token from 3.4 s to 2.0 s.
- **#3 Run all experts on the GPU (12.1 → 7.4 s). Big step.** The original design always sent 2 of each token's 8
  experts to the CPU. Copying those experts to the GPU turned out to be cheaper than computing them on the CPU in
  32-bit floats. This also let the cache see every request, raising its hit rate.
- **#6 Copy straight from pinned memory (7.3 → 3.8 s). Big step.** Each copy first went into a temporary buffer,
  which was 44% of the run time. Locking the expert weights in place in CPU memory ("pinning") lets the GPU pull
  them directly. First version to beat the baseline (1.17×).
- **#8a Remove a hidden wait (3.8 → 3.3 s).** A small index tensor was sent to the GPU once per expert in a way that
  made the CPU wait for the GPU each time. We now send it once per layer, with no waiting. Same output, same cache
  decisions.
- **#8b Let the CPU handle most cache misses (3.3 → 2.55 s). Big step.** When generating one token at a time, the
  CPU can compute a missing expert in 0.22 ms in 16-bit floats, about twice as fast as copying it (0.47 ms). So
  most misses now run on the CPU, while the top third by cache score are still copied so the cache keeps learning.
  This roughly halves the data sent over PCIe.

### What didn't help

- **Expert-map prefetching.** Slower in every version we tested, by 2 to 20%. It gets its own section below,
  because the predictions themselves are good.
- **Fetching 8 predicted experts instead of 1 (#5).** More prefetching meant more wasted copies: 7.66 s against
  7.46 s for fetching one.
- **Reordering prefetches (#7).** Queuing prefetches behind the copies needed now, and skipping prefetches that
  would evict a more useful expert. Results stayed within run-to-run noise (10-prompt screen).
- **Python overhead fixes (#4).** Fewer syncs and vectorized bookkeeping. Under 1% on its own, but it made
  prefetching cheap enough to test fairly.

## Expert-map prefetching: accurate predictions, but not a win

Part of this project was testing whether expert maps are a good prefetching strategy. The short answer: the maps
predict experts well, but using those predictions to copy experts early does not make inference faster under our
setup.

**How it works.** While generating each token, after layer L's router has picked its experts, the predictor
compares the routing so far with the stored "expert maps" of 200 past prompts (which experts each one used at every
layer and step). It takes the most similar one and reads off which experts it used at layer L+1. If the match is
close enough (similarity ≥ 0.98), those experts are copied to the GPU before layer L+1 asks for them.

### The predictions are accurate

![Prediction accuracy](figures/prefetch_accuracy.png)

Measured on the current system (all experts on the GPU, pinned memory, 8 experts predicted per step, first 20
prompts, `results/final_gpu8pin_top8_nn_c128_t64_profiled_v1`):

- When the predictor is confident, its top expert is the layer's actual top expert **63%** of the time. A random
  guess would be right 1.6% of the time (1 in 64).
- **85%** of the 8 experts it predicts are among the 8 the token actually uses. Random would be 12.5%.
- Including the steps where it is not confident, the numbers are still 49% and 76%.
- **94%** of prefetched experts are used before they are evicted (99.6% when fetching only the top one).

So routing really is predictable from similar past prompts.

### Why it still doesn't pay off

![Prefetch copies vs copies avoided](figures/prefetch_copies.png)

1. **It is rarely confident.** Only 16% of predictions (about 120 of 756 per prompt) clear the 0.98 bar. Lowering
   the bar to 0.95 (#7) let more through but did not improve speed.
2. **Each prefetch evicts something.** The 128 slots are always full, so a prefetched expert pushes out one the cache
   chose to keep. With top-8 prefetch, 613 extra copies per prompt avoided only 122 on-demand copies; the rest of
   the time, the evicted expert had to be copied back later. Total copies went up 8%. When we tried skipping a
   prefetch if the expert it would evict had a higher cache score (#7), 90% of prefetches were skipped: the cache
   usually already holds something more valuable than the predicted expert.
3. **There is no idle time to hide copies in.** Fetching early only helps if the copy can happen while the GPU does
   other work. During generation the PCIe link is busy about 73% of the time, and each layer leaves only about 1 ms
   (about two expert copies) of other work. A prefetch delays the copies the current layer needs.
4. **The ceiling is tiny.** Top-1 prefetch avoided 63 on-demand copies per prompt, worth about 0.03 s at 0.47 ms
   each. The prediction lookups alone cost 0.12 s per prompt. Every version ran 0.1 to 1.5 s slower with
   prefetch on:

![Prefetch on vs off for each version](figures/prefetch.png)

### Verdict: a good predictor, but the wrong fit for a personal machine

Expert maps predict routing well: 85% of predicted experts are used, against 12.5% for a random guess. But
prefetching only pays when there is slack to use those predictions in: free GPU memory, idle time on the link, or
enough compute to overlap copies with. A single consumer GPU serving one user at a time has none of these, so on
personal machines the strategy costs more than it saves.

Each part of that comes from the setting, not from the predictor:

- **No spare GPU memory.** With 128 slots always full, every prefetch evicts something the cache wanted to keep.
- **No idle link time.** Generating one token for one prompt leaves about 1 ms of other work per layer, and the PCIe
  link is already busy about 73% of the time.
- **No compute to hide behind.** With one prompt at a time, each layer does very little math, so there's nothing for
  an early copy to overlap with.

The lookup itself (0.12 s per prompt) adds cost, but it isn't the main problem: even a free predictor could save at
most about 0.03 s per prompt here, because there is nowhere to hide the copies.

**Limits of this claim.** We only measured the personal-machine case. We did not test a larger setup, so whether
expert-map prefetching works there is not something these results show. Scale also cuts both ways. Bigger memory,
faster links and larger batches give prefetching the slack it needs. But with many prompts in a batch, nearly all
64 experts in a layer get used every step, which makes predicting the right ones less valuable. A direct test would
rerun prefetch on and off with a larger GPU budget (256 or 512 slots), so prefetches no longer evict anything. If
prefetching starts to help as slack appears, the setting is the limit. We left this as future work.

Other uses of the predictions on a personal machine are also untested. For example, they could protect predicted
experts from eviction, or choose which misses go to the CPU in #8b, instead of triggering copies.

## Cache hit rate: the smarter cache finds more experts already on the GPU

![Cache hit rate](figures/hit_rate.png)

This is the core research comparison. Given exactly the same requests (all 8 experts per token on the GPU), our
cache already has the expert 48.5% of the time, compared with 41.6% for the baseline. That means 12% fewer copies
(5,945 vs 6,742 per prompt).

#1 sends 2 of every 8 experts straight to the CPU, so they never reach the cache. In #8b, experts computed on the CPU
are counted as misses to keep the rate comparable.

### How the MRS cache decides what to keep

Every expert, on the GPU or not, carries a score. Each time a layer runs, the router gives each of its 64 experts a
probability. The cache takes the 16 highest and blends them into those experts' scores, giving the newest reading
and the old score equal weight (alpha = 0.5). The other 48 experts' scores halve. When a slot is needed, the expert
with the lowest score in any layer is evicted.

This differs from the baseline's LRU in two ways:
- **It ranks by how much the router wants an expert, not only by how recently it ran.** An expert used once in a
  passing moment scores lower than one the router keeps choosing with high probability.
- **The 128 slots are shared across layers.** A layer whose routing jumps around can hold more than 8 experts,
  and a layer that keeps reusing the same few can hold fewer. The baseline fixes every layer at 8.

The same score also drives the final version: in #8b, the misses with the highest MRS scores are the third that
still get copied to the GPU, so the cache keeps learning while the rest run on the CPU.

## I/O overhead: less than half the data crosses PCIe

![GB copied to the GPU and experts computed on the CPU, per prompt](figures/io.png)

Each copy moves 12 MiB over a link that delivers about 27 GB/s. A better cache cuts the number of copies. Moving
misses to the CPU cuts them further: the final version computes about 2,800 experts per prompt on the CPU instead
of copying them.

## Memory usage: same GPU budget throughout

![Peak GPU and CPU memory](figures/memory.png)

Both systems hold 128 experts on the GPU (1.5 GiB), and every iteration kept that budget. Their peak GPU memory,
measured with profiling on, is the same (2.41 GiB).

Memory was profiled only for these two runs. The later changes don't add GPU memory: pinning locks the CPU copy of
the experts that already exists, and the CPU path uses those same weights.

## Output quality: moving work to the CPU barely changes the output

We fed the same text through the final version and the all-GPU version and compared their next-word predictions at
640 positions (`tests/quality_misscpu.py`, results in `results/quality_misscpu_10.json`). They picked the same word
99.1% of the time. Every disagreement was a tie, where the top two candidates had identical or near-identical
scores, so rounding decides. The baseline and our system agree with each other at a similar rate (98.6%).

## What's left: offloading still costs about 1.9 s per prompt

With every expert on the GPU, the same prompts take 0.65 s. The remaining gap is about half copying experts and half
the CPU and GPU waiting on each other (about three syncs per layer, an estimate). Closing it further would take a
structural change like CUDA graphs, which we kept out of scope.

## Reproduce

```bash
.venv/bin/pip install pandas matplotlib
.venv/bin/python docs/make_figures.py
```

The script reads the per-prompt `runs.csv` files in `results/` and the baseline's
`../baseline-moe-system/results/vs_study_c128_t64/profile_runs.csv` (pass `--baseline-csv` if it lives elsewhere).
It writes the PNGs to `docs/figures/` and the numbers behind them to `docs/figures/summary.csv` and
`docs/figures/memory.csv`. The prediction-accuracy numbers come from a profiled run (about 3 minutes), re-run with
`results/run_logs/run_prefetch_profiled_20.sh` (use a new `--output-dir`, since the benchmark ties a directory to
one git commit). The only hard-coded number is the no-offload reference (0.65 s), which was measured once
and has no run directory.

Setup for every run: OLMoE-1B-7B-0924-Instruct in bf16 (16 layers × 64 experts, top-8 routing), RTX 3090 on PCIe 4,
first 100 prompts of `data/prompts/robust_eval_200_v1.jsonl`, 64 tokens each, greedy decoding, cache emptied per
prompt. The full iteration record is [`optimization_log.md`](optimization_log.md).
