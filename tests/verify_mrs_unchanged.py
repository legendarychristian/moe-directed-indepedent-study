"""Check that efficiency changes did not change any cache decision.

Re-runs a few prompts with prefetch OFF (pure MRS cache) and compares the cache
counters and generated tokens to an earlier run directory (written by
benchmark_persistent.py or benchmark_profiled.py) made with the same scheduler.
Any difference means MRS behaviour changed, not just its speed.

  MOE_SCHEDULER=gpu8 PYTHONPATH=src python3 tests/verify_mrs_unchanged.py \
      --reference-dir results/final_gpu8_nn_c128_t64_v1 --prompts 3

Prefetch ON rows are printed for information only: with top-1 prefetch they
should match closely (the similarity search moved from CPU to GPU, so a
confidence sitting exactly at the threshold can flip), but they are not gated.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from moe_hybrid.inference import HybridMoE

GATED = ("hits", "misses", "demand_loads", "evictions", "gpu_exec", "cpu_exec")
INFO = ("prefetch_loads", "useful_prefetches", "predictions", "skipped")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-dir", required=True)
    p.add_argument("--manifest", default="data/prompts/robust_eval_200_v1.jsonl")
    p.add_argument("--history", default="data/routing/diverse_scaling/history_200.pt")
    p.add_argument("--cache-size", type=int, default=128)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--prompts", type=int, default=3)
    p.add_argument("--pin-experts", action="store_true")
    a = p.parse_args()

    prompts = [json.loads(l) for l in Path(a.manifest).read_text().splitlines() if l.strip()][:a.prompts]
    reference = {}
    for prompt in prompts:
        runs = Path(a.reference_dir) / prompt["id"] / f"cache{a.cache_size}" / "nn" / "runs.csv"
        with runs.open(newline="") as f:
            for r in csv.DictReader(f):
                reference[(prompt["id"], r["prefetch"])] = r

    engine = HybridMoE(model_id="allenai/OLMoE-1B-7B-0924-Instruct", capacity=a.cache_size,
                       predictor_method="nn", history_path=a.history, pin_experts=a.pin_experts)
    engine.generate(prompts[0]["prompt"], max_new_tokens=a.tokens)  # warmup
    failures = 0
    for prompt in prompts:
        for prefetch in (False, True):
            ref = reference[(prompt["id"], "on" if prefetch else "off")]
            stats = engine.generate(prompt["prompt"], max_new_tokens=a.tokens, prefetch=prefetch)
            same_tokens = stats["new_token_ids"] == json.loads(ref["new_token_ids"])
            diffs = {k: (int(ref[k]), stats[k]) for k in GATED + INFO if int(ref[k]) != stats[k]}
            gated = not prefetch and (not same_tokens or any(k in GATED for k in diffs))
            failures += gated
            status = "FAIL" if gated else ("ok" if not diffs and same_tokens else "info")
            print(f"[{status}] {prompt['id']} prefetch={prefetch}: tokens identical={same_tokens} "
                  f"elapsed {float(ref['elapsed_s']):.2f}s -> {stats['elapsed_s']:.2f}s "
                  f"differences (old, new): {diffs or 'none'}", flush=True)
    engine.close()
    print("MRS decisions unchanged" if not failures else f"{failures} prefetch-OFF runs differ")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
