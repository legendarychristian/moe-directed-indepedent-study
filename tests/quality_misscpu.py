"""Teacher-forced quality check for the misscpu scheduler.

Replays reference tokens (a gpu8 run's output) one decode step at a time through
the same engine under several executor modes, and compares next-token logits:

  gpu8         all experts on the GPU (should reproduce the reference exactly)
  misscpu      uncached decode experts on the CPU, bf16 (the #8b configuration)
  misscpu_fp32 same split, CPU math in fp32 (diagnostic: is bf16 CPU math the cause?)

Every mode sees identical inputs at every step, so a disagreement is purely numerical.

  MOE_SCHEDULER=misscpu PYTHONPATH=src python tests/quality_misscpu.py \
      --reference-dir results/final_gpu8pin_top8_nn_c128_t64_v1 --prompts 10
"""
import argparse
import csv
import json
import os
import statistics
from pathlib import Path

assert os.environ.get("MOE_SCHEDULER") == "misscpu", "run with MOE_SCHEDULER=misscpu"

import torch

import moe_hybrid.executor as executor
from moe_hybrid.inference import HybridMoE

MODES = {"gpu8": ("gpu8", False), "misscpu": ("misscpu", True), "misscpu_fp32": ("misscpu", False)}


def forced_logits(engine, prompt, ref_tokens):
    """Next-token logits (fp32, CPU) at each of the len(ref_tokens) positions."""
    engine.cache.reset()
    engine.observed.clear()
    engine.prefetch_enabled = False
    engine.stats = {"predictions": 0, "skipped": 0, "gpu_exec": 0, "cpu_exec": 0}
    ids = engine.tokenizer(prompt, return_tensors="pt")["input_ids"].cuda()
    out_logits = []
    with torch.inference_mode():
        out = engine.model(input_ids=ids, use_cache=True)
        past = out.past_key_values
        out_logits.append(out.logits[0, -1].float().cpu())
        for tok in ref_tokens[:-1]:
            out = engine.model(input_ids=torch.tensor([[tok]], device="cuda"),
                               past_key_values=past, use_cache=True)
            past = out.past_key_values
            out_logits.append(out.logits[0, -1].float().cpu())
    return torch.stack(out_logits), dict(engine.stats)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reference-dir", required=True)
    p.add_argument("--manifest", default="data/prompts/robust_eval_200_v1.jsonl")
    p.add_argument("--history", default="data/routing/diverse_scaling/history_200.pt")
    p.add_argument("--prompts", type=int, default=10)
    p.add_argument("--cache-size", type=int, default=128)
    p.add_argument("--out", help="write per-position results as JSON")
    a = p.parse_args()

    prompts = [json.loads(l) for l in Path(a.manifest).read_text().splitlines() if l.strip()][:a.prompts]
    engine = HybridMoE(capacity=a.cache_size, history_path=a.history, pin_experts=True)

    all_margins = []
    agg = {m: {"agree": 0, "n": 0, "kl": [], "maxdiff": [], "flips": []} for m in MODES}
    for row in prompts:
        runs = Path(a.reference_dir) / row["id"] / f"cache{a.cache_size}" / "nn" / "runs.csv"
        with runs.open(newline="") as f:
            ref = json.loads(next(r for r in csv.DictReader(f) if r["prefetch"] == "off")["new_token_ids"])
        logits = {}
        for mode, (sched, bf16) in MODES.items():
            executor.MODE, executor.CPU_BF16 = sched, bf16
            logits[mode], stats = forced_logits(engine, row["prompt"], ref)
            logits[mode + "_cpu_exec"] = stats["cpu_exec"]
        base = logits["gpu8"]
        top2 = base.topk(2, dim=-1)
        margin = (top2.values[:, 0] - top2.values[:, 1])  # gpu8 logit gap, top-1 vs top-2
        all_margins += margin.tolist()
        for mode in MODES:
            lg = logits[mode]
            pred = lg.argmax(-1)
            ref_t = torch.tensor(ref)
            agree = (pred == ref_t)
            kl = torch.nn.functional.kl_div(lg.log_softmax(-1), base.log_softmax(-1),
                                            log_target=True, reduction="none").sum(-1)
            s = agg[mode]
            s["agree"] += int(agree.sum()); s["n"] += len(ref)
            s["kl"] += kl.tolist(); s["maxdiff"].append(float((lg - base).abs().max()))
            for pos in (~agree).nonzero().flatten().tolist():
                s["flips"].append({"prompt": row["id"], "pos": pos, "ref": ref[pos], "got": int(pred[pos]),
                                   "gpu8_margin": round(float(margin[pos]), 4)})
        print(f"{row['id']}: " + "  ".join(
            f"{m}={int((logits[m].argmax(-1) == torch.tensor(ref)).sum())}/{len(ref)}" for m in MODES)
            + f"  (cpu expert runs: misscpu={logits['misscpu_cpu_exec']})", flush=True)

    print()
    for mode, s in agg.items():
        flips = s["flips"]
        print(f"{mode:<13} top-1 agreement {s['agree']}/{s['n']} = {s['agree'] / s['n']:.4f}  "
              f"mean KL {statistics.mean(s['kl']):.2e}  max KL {max(s['kl']):.2e}  "
              f"max |dlogit| {max(s['maxdiff']):.3f}")
        if flips:
            print(f"   flips: gpu8 top1-top2 logit margin at flipped positions: "
                  f"{sorted(f['gpu8_margin'] for f in flips)}")
            worst = max(f['gpu8_margin'] for f in flips)
            share = sum(m <= worst for m in all_margins) / len(all_margins)
            print(f"   {share:.1%} of all positions have a gpu8 margin <= the largest flipped margin ({worst})")
    if a.out:
        Path(a.out).write_text(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
