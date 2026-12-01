"""Aggregate Step 11H's completed, frozen unprofiled evaluation matrix.

Reads benchmark_hybrid.py per-case runs.csv + summary.json; never combines
independent decode/layer events as if they were independent prompts.
"""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def median_numeric(rows, key):
    values = []
    for row in rows:
        v = row.get(key)
        if v is None or v == "":
            continue
        try:
            num = float(v)
        except (ValueError, TypeError):
            continue
        if math.isfinite(num):
            values.append(num)
    return statistics.median(values) if values else None


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results/step11h_final_v1")
    args = p.parse_args()
    out = Path(args.results_dir)
    plan = json.loads((out / "matrix_plan.json").read_text())
    per_prompt = []
    all_runs = []
    ids_by_prompt = defaultdict(list)
    for cell in plan["cells"]:
        case_dir = out / cell["case"]
        if not (case_dir / "summary.json").exists():
            continue
        summary = json.loads((case_dir / "summary.json").read_text())
        ids_by_prompt[cell["id"]].append(summary["reference_new_token_ids"])
        with (case_dir / "runs.csv").open(newline="") as f:
            raw = list(csv.DictReader(f))
        measured = [r for r in raw if r["phase"] == "measured"]
        off_rows = [r for r in measured if r["prefetch"] == "off"]
        on_rows = [r for r in measured if r["prefetch"] == "on"]
        if len(off_rows) != plan["measured_pairs"] or len(on_rows) != plan["measured_pairs"]:
            raise RuntimeError(f"Incorrect measured pair count: {cell['case']}")
        if not summary.get("all_output_ids_identical"):
            raise RuntimeError(f"Token mismatch: {cell['case']}")
        s_off, s_on = summary["median_off_s"], summary["median_on_s"]
        row = {
            "prompt_id": cell["id"],
            "prompt": cell["prompt"],
            "cache_size": cell["cache_size"],
            "predictor": cell["predictor"],
            "off_latency_s": s_off,
            "on_latency_s": s_on,
            "latency_change_pct": 100 * (s_on / s_off - 1),
            "paired_delta_median_s": statistics.median(summary["paired_differences_on_minus_off_s"]),
            "on_faster_pairs": sum(d < 0 for d in summary["paired_differences_on_minus_off_s"]),
            "measured_pairs": len(summary["paired_differences_on_minus_off_s"]),
        }
        for key in ("ttft_ms", "tpot_ms", "decode_tokens_per_s", "hit_rate", "hits", "misses", "demand_loads", "prefetch_loads", "useful_prefetches", "wasted_prefetches", "total_transfers", "elapsed_s"):
            row["off_" + key] = median_numeric(off_rows, key)
            row["on_" + key] = median_numeric(on_rows, key)
        per_prompt.append(row)
        for rr in measured:
            all_runs.append({"prompt_id": cell["id"], "cache_size": cell["cache_size"], "predictor": cell["predictor"], **rr})

    for prompt, sets in ids_by_prompt.items():
        if any(s != sets[0] for s in sets):
            raise RuntimeError(f"Generated tokens disagree across predictor/cache runs for {prompt}")

    summary_rows = []
    for cap in plan["cache_sizes"]:
        for predictor in plan["predictors"]:
            rows = [r for r in per_prompt if r["cache_size"] == cap and r["predictor"] == predictor]
            if not rows:
                continue
            result = {
                "cache_size": cap,
                "predictor": predictor,
                "n_prompts": len(rows),
                "prompt_median_latency_change_pct": statistics.median(r["latency_change_pct"] for r in rows),
                "prompt_mean_latency_change_pct": statistics.mean(r["latency_change_pct"] for r in rows),
                "prompts_faster": sum(r["latency_change_pct"] < 0 for r in rows),
                "paired_runs_faster": sum(r["on_faster_pairs"] for r in rows),
                "total_paired_runs": sum(r["measured_pairs"] for r in rows),
                "median_off_latency_s": statistics.median(r["off_latency_s"] for r in rows),
                "median_on_latency_s": statistics.median(r["on_latency_s"] for r in rows),
            }
            for key in ("ttft_ms", "tpot_ms", "decode_tokens_per_s", "hit_rate", "total_transfers"):
                for mode in ("off", "on"):
                    vals = [r[f"{mode}_{key}"] for r in rows if r.get(f"{mode}_{key}") is not None]
                    result[f"median_{mode}_{key}"] = statistics.median(vals) if vals else None
            summary_rows.append(result)

    write_csv(out / "per_prompt_results.csv", per_prompt)
    write_csv(out / "summary_by_config.csv", summary_rows)
    write_csv(out / "all_measured_runs.csv", all_runs)
    overview = {
        "completed_cases": len(per_prompt),
        "expected_cases": len(plan["cells"]),
        "summary_by_config": summary_rows,
        "interpretation_note": "Primary unit is prompt. Each predictor's OFF rows are its own paired no-prefetch baseline; do not double-count baseline runs as independent prompts. Mean predictor retains the same NN similarity gate. No profilers enabled.",
    }
    (out / "overview.json").write_text(json.dumps(overview, indent=2) + "\n")
    print("\nFinal evaluation summary (median prompt-level latency change; negative is faster):")
    print(f"{'Cache':>5} {'Method':>6} {'Prompts':>7} {'Median Δ%':>10} {'Faster':>8} {'Paired wins':>12}")
    for r in summary_rows:
        print(f"{r['cache_size']:>5} {r['predictor']:>6} {r['n_prompts']:>7} {r['prompt_median_latency_change_pct']:>+10.2f} {str(r['prompts_faster'])+'/'+str(r['n_prompts']):>8} {str(r['paired_runs_faster'])+'/'+str(r['total_paired_runs']):>12}")
    print(f"\nSaved {out / 'overview.json'}, summary_by_config.csv, per_prompt_results.csv, all_measured_runs.csv")


if __name__ == "__main__":
    main()
