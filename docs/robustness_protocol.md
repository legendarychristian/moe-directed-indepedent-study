# Long-decoding robustness benchmark protocol (2026-11-30)

## Research purpose
Test whether the small 8-prompt / 8-token evaluation masked a prefetching benefit or penalty.
No changes to inference, cache, predictors, alpha, or similarity threshold.

## Main evaluation
- 200 distinct manually authored explanatory prompts across 10 domains (20 per domain).
- 64 new tokens per prompt, fixed greedy decoding, **one** warmup pair and **three** measured OFF/ON pairs, per cache-size/predictor configuration.
- 3 cache capacities: 4, 16, 32; 2 selector methods: nearest neighbor and historical mean, each paired with OFF; 1200 cases total.
- Predetermined prompt order and randomized condition order per prompt; full output is resumable.
- Original 8-prompt six-step `step7b_history.pt` is frozen; 0.98 gate and MRS alpha 0.5 frozen.
- Primary metric: per-prompt percent change in median end-to-end latency, summarized by prompt-level mean, median and bootstrap interval; secondary: TPOT, decode tokens/sec, TTFT, hits, all expert transfers.
- Each method's OFF is its own baseline; do not count the same prompts twice or consider repeated runs independent samples.
- 200 prompts are manually authored and are not representative random samples of production traffic.

## Decode length sensitivity
- Preselected stratified subset of 40 of the 200 prompts (four per domain), rerun at 128 tokens.
- Comparisons should use those exact 40 prompts at 64 and 128 tokens to isolate decode length.
- The original history includes only 6 decode/prefill maps per prompt, so 64- and 128-token tests intentionally evaluate use beyond that history regime.
- Do not adapt gate or history to evaluation outcomes.

## Important checks
- First pilot `--max-cells 1` on each manifest/token length to verify outputs are exactly 64 or 128 tokens, no OOM, correct ON/OFF token IDs, and valid CSV/JSON.
- If early EOS occurs, stop and revise protocol before full run; do not quietly mix 8-token and long-decode workloads.
- Keep profiling flags disabled for primary latency; profiling costs are measured separately from earlier verified tests.
- Preserve host, Python/PyTorch/Transformers, model checkpoint/revision, Git commit, history digest, manifest digest, clock/power settings. Be mindful of VM multi-day availability.
- Each of the 1200 main cases and 240 length-sensitivity cases loads a fresh model, then runs 1 warmup pair + 3 measured pairs. This is a *large* computation; monitor rental and checkpoint outside the VM.

## Commands
```bash
# Pilot: one condition (8 generations)
PYTHONPATH=src python3 experiments/run_robustness_matrix.py --max-cells 1
# Resume entire 200x64 test
PYTHONPATH=src python3 experiments/run_robustness_matrix.py

# Pilot and full 40x128 test
PYTHONPATH=src python3 experiments/run_robustness_matrix.py \
  --manifest data/prompts/robust_eval_40x128_v1.jsonl --expected-prompts 40 \
  --tokens 128 --output-dir results/robust_40_t128_v1 --max-cells 1
PYTHONPATH=src python3 experiments/run_robustness_matrix.py \
  --manifest data/prompts/robust_eval_40x128_v1.jsonl --expected-prompts 40 \
  --tokens 128 --output-dir results/robust_40_t128_v1
```

## Limitations and interpretation
Larger prompt counts reduce sampling uncertainty across this chosen prompt pool but do not correct task-family sampling bias, resource contention on shared VM hosts, or approximation of HybriMoE by a fixed one-GPU/seven-CPU execution policy. 64/128 generated-token counts extend *decode*, but current per-run hit-rate counters include prefill and decode, so cache-hit numbers should not be presented as decode-only unless separately segmented.
