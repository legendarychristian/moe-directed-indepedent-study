# Step 11H — Frozen benchmark protocol

**Goal:** Evaluate the existing hybrid OLMoE runtime with no prefetch, historical-mean gated prefetch, and nearest-neighbor gated prefetch under three GPU expert-cache capacities (4, 16, 32).

- Eight preselected prompts in `data/prompts/final_eval_v1.jsonl`, with no changes after evaluating.
- Existing `experiments/benchmark_hybrid.py` runs OFF and ON paired, alternating order within each pair, with 2 warmup pairs and 5 measured pairs.
- The new wrapper counterbalances cache-size/predictor condition order separately per prompt, with seed 42. There are 48 paired cases total. A no-prefetch control is included in **both** NN and mean runs; these must not be double-counted as independent prompts.
- Freeze model `allenai/OLMoE-1B-7B-0924-Instruct`, `step7b_history.pt`, threshold 0.98, MRS α=0.5, max_new_tokens=8, Git commit, software, and hardware. Use the same VM throughout.
- All three `MOE_PROFILE_*` flags are disabled for primary latency. Detailed CPU/GPU, transfers and lookup costs have already been instrumented; use their diagnostic runner only for selected representative follow-up configurations.
- An exact string overlap check is performed against `step7b_collect_history.py` and `data/prompts/train_v1.jsonl` when available. **An old tensor without prompt provenance cannot independently prove that a prompt was held out.** Confirm against the original eight collection prompts before publishing.
- Primary outputs: TTFT, TPOT, decode throughput, latency, GPU expert-cache hits/misses, speculative and total expert-weight transfers, paired ON−OFF differences and identical token IDs.
- Mean is a **historical-mean candidate** under the same NN-derived confidence gate; it is not an independently gated mean-only algorithm.
- Report effects per held-out **prompt** and capacity, not 40 correlated repeated runs as 40 independent prompts. No test-set tuning. Report both improvement and regressions.

## Run

From repository root after extracting the bundle:

```bash
PYTHONPATH=src python3 experiments/run_final_matrix.py
```

The runner stores case logs and paired results under `results/step11h_final_v1/`, and supports safe resumption with the same command. It automatically runs `experiments/summarize_final_matrix.py` on completion.

Standalone aggregation:

```bash
python3 experiments/summarize_final_matrix.py --results-dir results/step11h_final_v1
```

## Completion

Review `summary_by_config.csv`, `per_prompt_results.csv`, `all_measured_runs.csv`, and `overview.json`. Then Step 11I evaluates predictor accuracy on prompt-held-out router traces, Step 11J tests data scaling if justified, and Step 11K/L produces the final analysis and cleaned research report. Do not change runtime architecture before reporting results.
