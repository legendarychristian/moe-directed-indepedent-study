"""Persistent, profiled MoE robustness benchmark (not primary latency).

Loads HybridMoE once per (cache size, predictor) configuration, warms once,
then measures paired OFF/ON runs for each prompt. Writes the same case files
consumed by summarize_final_matrix.py and summarize_robustness.py.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def prompts_from_manifest(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    assert rows and all(isinstance(r.get("id"), str) and
                        isinstance(r.get("prompt"), str) and r["prompt"].strip() for r in rows)
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({r["prompt"] for r in rows}) == len(rows)
    return rows


def write_case(case_dir, engine, prompt, args, cap, method, history_sha, env):
    import torch
    case_dir.mkdir(parents=True, exist_ok=True)
    rows, timings, deltas = [], {False: [], True: []}, []
    token_ids = None
    for i in range(args.measured_pairs):
        # Vary order between prompts without relying on Python's randomized hash.
        offset = hashlib.sha256(prompt.encode()).digest()[0] % 2
        order = (False, True) if (i + offset) % 2 == 0 else (True, False)
        pair = {}
        for enabled in order:
            print(f"  Profiling {case_dir.name}: prefetch={enabled}", flush=True)
            stats = dict(engine.generate(prompt, max_new_tokens=args.tokens, prefetch=enabled))
            required = ("weight_h2d_bytes", "weight_copy_ms", "exposed_load_wait_ms", "cpu_expert_math_ms", "gpu_expert_ms", "prediction_lookup_ms", "gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes", "cpu_rss_peak_sampled_bytes", "activation_d2h_call_ms", "activation_to_gpu_call_ms")
            if any(k not in stats or stats[k] is None for k in required):
                raise RuntimeError("Missing profiling metrics; inspect instrumentation")
            nonzero = ["weight_h2d_bytes", "weight_copy_ms", "gpu_expert_ms", "gpu_peak_allocated_bytes", "cpu_rss_peak_sampled_bytes"]
            if os.environ["MOE_SCHEDULER"] != "gpu8":  # gpu8 runs no expert on the CPU
                nonzero.append("cpu_expert_math_ms")
            if not all(stats[k] > 0 for k in nonzero):
                raise RuntimeError("Expected nonzero profiling metrics")
            if stats["weight_h2d_bytes"] != 12 * 1024**2 * (stats["demand_loads"] + stats["prefetch_loads"]):
                raise RuntimeError("Unexpected expert transfer size")
            ids = stats.pop("new_token_ids")
            if len(ids) != args.tokens:
                raise RuntimeError(f"Generated {len(ids)} instead of {args.tokens} tokens")
            if token_ids is None:
                token_ids = ids
            if token_ids != ids:
                raise RuntimeError("Prefetch changed generated tokens")
            row = {
                "round": i + 1, "phase": "measured", "prefetch": "on" if enabled else "off",
                "new_tokens": len(ids), "new_token_ids": json.dumps(ids),
                "total_transfers": stats["demand_loads"] + stats["prefetch_loads"],
                "hit_rate": stats["hits"] / max(1, stats["hits"] + stats["misses"]),
                "generated_tokens_per_s": len(ids) / stats["elapsed_s"], **stats,
            }
            rows.append(row)
            timings[enabled].append(stats["elapsed_s"])
            pair[enabled] = stats["elapsed_s"]
        deltas.append(pair[True] - pair[False])
    reference = Path(args.reference_dir) / case_dir.relative_to(Path(args.output_dir)) / "summary.json"
    previous = json.loads(reference.read_text())
    if previous["reference_new_token_ids"] != token_ids:
        raise RuntimeError(f"Profiled generation differs from primary run: {reference}")
    off, on = (statistics.median(timings[k]) for k in (False, True))
    summary = {
        "git_commit": git_commit(), "history_sha256": history_sha,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "prompt": prompt, "model": args.model, "cache_size": cap,
            "predictor": method, "history": args.history,
            "threshold": args.threshold, "alpha": args.alpha,
            "prefetch_topk": args.prefetch_topk, "pin_experts": args.pin_experts,
            "tokens": args.tokens, "warmup_pairs": 0,
            "measured_pairs": args.measured_pairs, "seed": args.seed,
            "output_dir": str(case_dir),
        },
        "environment": env,
        "reference_new_token_ids": token_ids,
        "all_output_ids_identical": True,
        "median_off_s": off,
        "median_on_s": on,
        "median_difference_on_minus_off_s": on - off,
        "percent_difference": 100 * (on / off - 1),
        "paired_differences_on_minus_off_s": deltas,
    }
    # Save summary last so interrupted cases are not mistaken for complete ones.
    with (case_dir / "runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (case_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/prompts/robust_eval_200_v1.jsonl")
    p.add_argument("--history", default="data/routing/diverse_scaling/history_200.pt")
    p.add_argument("--output-dir", default="results/final_gpu6_nn_c128_t64_profiled_v1")
    p.add_argument("--reference-dir", default="results/final_gpu6_nn_c128_t64_v1")
    p.add_argument("--model", default="allenai/OLMoE-1B-7B-0924-Instruct")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--measured-pairs", type=int, default=3)
    p.add_argument("--warmup-pairs-per-config", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threshold", type=float, default=0.98)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--prefetch-topk", type=int, default=1, choices=range(1, 9),
                   help="experts prefetched per accepted prediction (default 1, the original design)")
    p.add_argument("--pin-experts", action="store_true",
                   help="pin CPU expert weights once and copy them directly (no staging buffers)")
    p.add_argument("--max-cells", type=int, default=0, help="0 = all remaining; otherwise first N pending cases")
    p.add_argument("--cache-sizes", type=int, nargs="+", default=[4, 16, 32])
    p.add_argument("--predictors", nargs="+", choices=["nn", "mean"], default=["nn", "mean"])
    a = p.parse_args()
    if a.tokens < 1 or a.measured_pairs < 1 or a.warmup_pairs_per_config < 0 or a.max_cells < 0:
        p.error("Invalid token / pair / max-cell count")
    if not all(c > 0 for c in a.cache_sizes) or not (0 <= a.threshold <= 1 and 0 <= a.alpha <= 1):
        p.error("Invalid cache size / threshold / alpha")
    if len(set(a.cache_sizes)) != len(a.cache_sizes) or len(set(a.predictors)) != len(a.predictors):
        p.error("Duplicate cache size / predictor")

    for key in ("MOE_PROFILE_EXPERTS", "MOE_PROFILE_TRANSFERS", "MOE_PROFILE_PREDICTIONS"):
        if os.environ.get(key) != "1":
            p.error(f"Set {key}=1 before profiling")
    if os.environ.get("MOE_SCHEDULER") not in ("gpu6", "gpu8"):
        p.error("Expected MOE_SCHEDULER=gpu6 or gpu8")

    import torch
    import transformers
    from moe_hybrid.inference import HybridMoE

    prompts = prompts_from_manifest(a.manifest)
    history = torch.load(a.history, map_location="cpu", weights_only=True)
    recorded = history.get("prompts")
    if not recorded:
        p.error("History file needs 'prompts' metadata for leakage check")
    overlap = set(r["prompt"].strip().casefold() for r in prompts) & set(s.strip().casefold() for s in recorded)
    if overlap:
        p.error(f"Exact evaluation/train overlap: {len(overlap)} prompts")

    history_sha = file_sha(a.history)
    manifest_sha = file_sha(a.manifest)
    configs = [(c, m) for c in a.cache_sizes for m in a.predictors]
    random.Random(a.seed).shuffle(configs)
    plan = [{"id": r["id"], "prompt": r["prompt"], "cache_size": c,
             "predictor": m, "case": f"{r['id']}/cache{c}/{m}"}
            for c, m in configs for r in prompts]

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "protocol": "persistent-moe-profiled-v1",
        "scheduler": os.environ["MOE_SCHEDULER"],
        "reference_dir": a.reference_dir,
        "profile_flags": {k: os.environ[k] for k in ("MOE_PROFILE_EXPERTS", "MOE_PROFILE_TRANSFERS", "MOE_PROFILE_PREDICTIONS")},
        "source_sha256": {str(p): file_sha(p) for p in sorted(Path("src/moe_hybrid").glob("*.py"))},
        "prompt_manifest": a.manifest, "prompt_manifest_sha256": manifest_sha,
        "history_file": a.history, "history_sha256": history_sha,
        "git_commit": git_commit(), "tokens": a.tokens,
        "warmup_pairs": 0, "warmup_pairs_per_configuration": a.warmup_pairs_per_config,
        "measured_pairs": a.measured_pairs, "threshold": a.threshold,
        "alpha": a.alpha, "seed": a.seed,
        "expected_prompts": len(prompts), "cache_sizes": a.cache_sizes,
        "predictors": a.predictors, "model": a.model, "cells": plan,
    }
    if a.prefetch_topk != 1:  # absent = 1, so plans written before this option still match
        record["prefetch_topk"] = a.prefetch_topk
    if a.pin_experts:  # absent = False, same compatibility rule
        record["pin_experts"] = True
    if out.resolve() == Path(a.reference_dir).resolve():
        p.error("Profiling output must differ from primary output")
    original_plan = json.loads((Path(a.reference_dir) / "matrix_plan.json").read_text())
    for k in ("prompt_manifest_sha256", "history_sha256", "tokens", "measured_pairs", "warmup_pairs_per_configuration", "threshold", "alpha", "seed", "model", "cells", "prefetch_topk", "pin_experts"):
        if original_plan.get(k) != record.get(k):
            raise RuntimeError(f"Profile protocol differs from primary run: {k}")
    plan_path = out / "matrix_plan.json"
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        for k in ("protocol", "scheduler", "profile_flags", "source_sha256", "reference_dir", "prompt_manifest_sha256", "history_sha256", "git_commit",
                  "tokens", "measured_pairs", "warmup_pairs_per_configuration",
                  "threshold", "alpha", "seed", "model", "cells", "prefetch_topk", "pin_experts"):
            if old.get(k) != record.get(k):
                raise RuntimeError(f"Output dir contains incompatible results ({k}); use another --output-dir")
    else:
        plan_path.write_text(json.dumps(record, indent=2) + "\n")

    env = {"python": platform.python_version(), "pytorch": torch.__version__,
           "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0)}
    done = 0
    for cell in plan:
        d = out / cell["case"]
        if (d / "summary.json").exists() and (d / "runs.csv").exists():
            done += 1
    print(f"{len(prompts)} prompts × {len(configs)} configurations; already complete: {done}/{len(plan)}", flush=True)
    new_cases = 0
    for cap, method in configs:
        cells = [c for c in plan if c["cache_size"] == cap and c["predictor"] == method]
        pending = [c for c in cells if not ((out / c["case"] / "summary.json").exists() and
                                             (out / c["case"] / "runs.csv").exists())]
        if not pending:
            continue
        if a.max_cells and new_cases >= a.max_cells:
            break
        torch.manual_seed(a.seed)
        print(f"Loading model ONCE for cache={cap}, predictor={method} ...", flush=True)
        engine = HybridMoE(model_id=a.model, capacity=cap, predictor_method=method,
                           history_path=a.history, threshold=a.threshold, alpha=a.alpha,
                           prefetch_topk=a.prefetch_topk, pin_experts=a.pin_experts)
        try:
            # One unrecorded warmup per loaded configuration, not per prompt.
            for _ in range(a.warmup_pairs_per_config):
                for enabled in (False, True):
                    print(f"  Warmup prefetch={enabled}", flush=True)
                    engine.generate(pending[0]["prompt"], max_new_tokens=a.tokens, prefetch=enabled)
            for cell in pending:
                if a.max_cells and new_cases >= a.max_cells:
                    break
                case_dir = out / cell["case"]
                s = write_case(case_dir, engine, cell["prompt"], a, cap, method, history_sha, env)
                new_cases += 1
                print(f"[{done + new_cases}/{len(plan)}] {cell['case']}: "
                      f"OFF={s['median_off_s']:.3f}s ON={s['median_on_s']:.3f}s "
                      f"delta={s['percent_difference']:+.2f}%", flush=True)
        finally:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()

    complete = sum((out / c["case"] / "summary.json").exists() and
                   (out / c["case"] / "runs.csv").exists() for c in plan)
    print(f"Completed {complete}/{len(plan)} cases under {out}", flush=True)
    if complete == len(plan):
        # Combine all detailed rows; do not run primary-latency summarizers on profiled data.
        rows = []
        for cell in plan:
            with (out / cell["case"] / "runs.csv").open(newline="") as f:
                rows.extend({"prompt_id": cell["id"], "cache_size": cell["cache_size"], "predictor": cell["predictor"], **row} for row in csv.DictReader(f))
        with (out / "profile_runs.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {len(rows)} profiled generations to {out / 'profile_runs.csv'}", flush=True)
    else:
        print("Partial run; repeat the same command to resume.", flush=True)


if __name__ == "__main__":
    main()
