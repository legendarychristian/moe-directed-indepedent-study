"""Step 11J: controlled 8/16/24-prompt historical map scaling ablation.

Run from repository root:
    PYTHONPATH=src python3 experiments/evaluate_history_scaling.py

Uses the existing Step 11I evaluator without changing its prediction logic.
"""
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import torch


def normalized(s):
    return " ".join(s.casefold().split())


def main():
    train_path = Path("data/routing/train_v1.pt")
    eval_path = Path("data/routing/final_eval_v1.pt")
    runner = Path("experiments/evaluate_prediction_accuracy.py")
    out_dir = Path("results/step11j_scaling")
    for path in (train_path, eval_path, runner):
        if not path.exists():
            raise FileNotFoundError(f"Missing required input: {path}")

    train = torch.load(train_path, map_location="cpu", weights_only=True)
    evaluation = torch.load(eval_path, map_location="cpu", weights_only=True)
    maps = train["expert_maps"]
    assert tuple(maps.shape) == (24, 8, 16, 64), tuple(maps.shape)
    prompts = train["prompts"]
    assert len(prompts) == 24
    assert len(evaluation["prompts"]) == 8
    assert len({normalized(p) for p in prompts}) == 24
    assert {normalized(p) for p in prompts}.isdisjoint(
        {normalized(p) for p in evaluation["prompts"]}
    ), "Training/evaluation prompt overlap"

    # Fixed randomized order; the 8-prompt subset is contained in 16, then 24.
    indices = list(range(24))
    random.Random(42).shuffle(indices)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for n in (8, 16, 24):
        subset_indices = indices[:n]
        subset = dict(train)
        subset["expert_maps"] = maps[subset_indices]
        subset["prompts"] = [prompts[i] for i in subset_indices]
        if "generated_token_ids" in subset:
            subset["generated_token_ids"] = [train["generated_token_ids"][i] for i in subset_indices]
        subset["subset_seed"] = 42
        subset["subset_indices"] = subset_indices
        subset_path = out_dir / f"history_{n}.pt"
        torch.save(subset, subset_path)
        result_dir = out_dir / f"history_{n}"
        subprocess.run([
            sys.executable, str(runner),
            "--eval", str(eval_path),
            "--history", str(subset_path),
            "--threshold", "0.98",
            "--out", str(result_dir),
        ], check=True)
        summary = json.loads((result_dir / "summary.json").read_text())
        assert summary["history_eval_prompt_disjoint_verified"]
        nn = summary["methods"]["nn"]
        mean = summary["methods"]["mean"]
        assert nn["evaluations"] == mean["evaluations"] == 672
        rows.append({
            "history_prompts": n,
            "history_maps": n * 8,
            "nn_top1_pct": round(nn["exact_top1_accuracy"] * 100, 3),
            "mean_top1_pct": round(mean["exact_top1_accuracy"] * 100, 3),
            "nn_gated_pct": round(nn["gated_top1_accuracy"] * 100, 3) if nn["gated_top1_accuracy"] is not None else None,
            "mean_gated_pct": round(mean["gated_top1_accuracy"] * 100, 3) if mean["gated_top1_accuracy"] is not None else None,
            "nn_gate_coverage_pct": round(nn["gated_coverage"] * 100, 3),
            "mean_gate_coverage_pct": round(mean["gated_coverage"] * 100, 3),
            "nn_lookup_ms": round(nn["mean_lookup_ms"], 5),
            "mean_lookup_ms": round(mean["mean_lookup_ms"], 5),
        })

    (out_dir / "summary.json").write_text(json.dumps({
        "seed": 42,
        "threshold": 0.98,
        "train_path": str(train_path),
        "eval_path": str(eval_path),
        "prompt_permutation": indices,
        "note": "Nested subsets of a single 24-prompt training set; single fixed seed, 8 held-out evaluation prompts. Prediction-level events within prompts correlated. Offline accuracy only, not latency or inference speedup.",
        "results": rows,
    }, indent=2) + "\n")
    with (out_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("\nFINAL HISTORY-SIZE COMPARISON")
    print("Prompts | Maps | NN top-1 | Mean top-1 | NN gated | NN gate coverage")
    for r in rows:
        gated = "N/A" if r["nn_gated_pct"] is None else f"{r['nn_gated_pct']:.2f}%"
        print(f"{r['history_prompts']:>7} | {r['history_maps']:>4} | {r['nn_top1_pct']:>7.2f}% | {r['mean_top1_pct']:>9.2f}% | {gated:>8} | {r['nn_gate_coverage_pct']:>6.2f}%")
    print(f"Saved: {out_dir / 'summary.json'} and {out_dir / 'summary.csv'}")
    print("Step 11J offline history-scaling evaluation PASSED")


if __name__ == "__main__":
    main()
