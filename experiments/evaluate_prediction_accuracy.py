"""Step 11I: Evaluate the deployed one-layer-ahead predictor on frozen routing maps.

Run from repository root:
  PYTHONPATH=src python3 experiments/evaluate_prediction_accuracy.py \
      --eval data/routing/final_eval_v1.pt \
      --history step7b_history.pt \
      --out results/step11i_accuracy

No model loading and no alteration of historical maps or thresholds.
"""
import argparse
import csv
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from moe_hybrid.predictor import ExpertMapPredictor


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm_prompt(prompt):
    return " ".join(str(prompt).casefold().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, default=Path("data/routing/final_eval_v1.pt"))
    ap.add_argument("--history", type=Path, default=Path("step7b_history.pt"))
    ap.add_argument("--out", type=Path, default=Path("results/step11i_accuracy"))
    ap.add_argument("--threshold", type=float, default=0.98)
    args = ap.parse_args()
    assert 0 <= args.threshold <= 1

    evaluation = torch.load(args.eval, map_location="cpu", weights_only=True)
    historical = torch.load(args.history, map_location="cpu", weights_only=True)
    maps = evaluation["expert_maps"].float()
    prompts = evaluation["prompts"]
    assert maps.ndim == 4 and maps.shape[-2:] == (16, 64), maps.shape
    assert len(prompts) == maps.shape[0]
    assert maps.shape[1] >= 2, "Need prefill and at least one decode step"
    assert torch.isfinite(maps).all()
    assert torch.allclose(maps.sum(-1), torch.ones_like(maps.sum(-1)), atol=1e-4)
    assert evaluation.get("model_id") == historical.get("model_id", evaluation.get("model_id")), "Model mismatch"

    history_prompts = historical.get("prompts")
    if history_prompts is None:
        print("WARNING: history file has no prompt metadata; cannot verify prompt-disjoint split.")
        split_verified = False
    else:
        overlap = {norm_prompt(p) for p in prompts} & {norm_prompt(p) for p in history_prompts}
        assert not overlap, f"Evaluation/history prompt leakage: {overlap}"
        split_verified = True
        print("Evaluation prompts disjoint from historical prompts: PASS")

    predictor = ExpertMapPredictor(args.history)
    rows = []
    # Step 0 is prefill; live prefetch starts with single-token decode forwards.
    # For each decode map, predict target layers 4..15 using only preceding layers.
    for prompt_idx, prompt in enumerate(prompts):
        for decode_step in range(1, maps.shape[1]):
            token_map = maps[prompt_idx, decode_step]
            for target_layer in range(4, 16):
                observed = {layer: token_map[layer] for layer in range(target_layer)}
                actual = int(token_map[target_layer].argmax())
                for method in ("nn", "mean"):
                    t0 = time.perf_counter_ns()
                    predicted, similarity = predictor.predict(observed, target_layer, method=method)
                    lookup_ms = (time.perf_counter_ns() - t0) / 1e6
                    predicted = int(predicted)
                    similarity = float(similarity)
                    accepted = similarity >= args.threshold
                    rows.append({
                        "prompt_id": prompt_idx,
                        "decode_step": decode_step,
                        "target_layer": target_layer,
                        "method": method,
                        "actual_top1": actual,
                        "predicted_top1": predicted,
                        "correct": int(predicted == actual),
                        "cosine_similarity": similarity,
                        "accepted_by_gate": int(accepted),
                        "lookup_ms": lookup_ms,
                    })

    summary = {
        "eval_path": str(args.eval),
        "history_path": str(args.history),
        "eval_sha256": sha256(args.eval),
        "history_sha256": sha256(args.history),
        "history_eval_prompt_disjoint_verified": split_verified,
        "threshold": args.threshold,
        "n_prompts": len(prompts),
        "decode_steps_per_prompt": maps.shape[1] - 1,
        "target_layers": list(range(4, 16)),
        "note": "Each prompt is the independent unit; per-layer predictions within a prompt are correlated. First prefill map excluded to match live prefetch.",
        "methods": {},
    }
    for method in ("nn", "mean"):
        subset = [r for r in rows if r["method"] == method]
        gated = [r for r in subset if r["accepted_by_gate"]]
        by_prompt = []
        for pid in range(len(prompts)):
            group = [r for r in subset if r["prompt_id"] == pid]
            accepted = [r for r in group if r["accepted_by_gate"]]
            by_prompt.append({
                "prompt_id": pid,
                "prompt": prompts[pid],
                "accuracy": sum(r["correct"] for r in group) / len(group),
                "gated_count": len(accepted),
                "gated_accuracy": sum(r["correct"] for r in accepted) / len(accepted) if accepted else None,
            })
        summary["methods"][method] = {
            "evaluations": len(subset),
            "exact_top1_accuracy": sum(r["correct"] for r in subset) / len(subset),
            "gated_predictions": len(gated),
            "gated_coverage": len(gated) / len(subset),
            "gated_top1_accuracy": sum(r["correct"] for r in gated) / len(gated) if gated else None,
            "mean_lookup_ms": statistics.mean(r["lookup_ms"] for r in subset),
            "mean_prompt_accuracy": statistics.mean(p["accuracy"] for p in by_prompt),
            "per_prompt": by_prompt,
        }

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Evaluated {len(prompts)} prompts and {len(rows) // 2} one-layer-ahead targets per method")
    for method, s in summary["methods"].items():
        gated_accuracy = "N/A" if s["gated_top1_accuracy"] is None else f"{s['gated_top1_accuracy']:.2%}"
        print(f"{method:>4}: top1={s['exact_top1_accuracy']:.2%}, "
              f"gated={gated_accuracy} ({s['gated_predictions']}/{s['evaluations']}), "
              f"lookup={s['mean_lookup_ms']:.4f} ms")
    print("Saved:", args.out / "summary.json", "and", args.out / "predictions.csv")
    print("Step 11I offline prediction evaluation PASSED")


if __name__ == "__main__":
    main()
