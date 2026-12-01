"""Run a larger, preregistered MoE robustness matrix using the existing benchmark.

No model/cache/predictor implementation is changed. Runs are resumable and
condition order is shuffled deterministically within each evaluation prompt.

From repository root:
  PYTHONPATH=src python3 experiments/run_final_matrix.py
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


CAPACITIES = (4, 16, 32)
PREDICTORS = ("nn", "mean")
PROFILE_FLAGS = ("MOE_PROFILE_EXPERTS", "MOE_PROFILE_TRANSFERS", "MOE_PROFILE_PREDICTIONS")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_prompts(path):
    prompts = []
    ids = set()
    texts = set()
    for line_no, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        prompt_id, prompt = obj["id"], obj["prompt"]
        if not isinstance(prompt_id, str) or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Invalid prompt at line {line_no}")
        if prompt_id in ids or prompt in texts:
            raise ValueError(f"Duplicate prompt ID or text at line {line_no}")
        ids.add(prompt_id)
        texts.add(prompt)
        prompts.append({"id": prompt_id, "prompt": prompt})
    if not prompts:
        raise ValueError("Manifest contains no prompts")
    return prompts


def get_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def check_history_overlap(prompts, history_path):
    """Check exact core questions against history metadata and older manifests."""
    import torch

    suffix = " Give a detailed explanation of about 200 words, with at least one concrete example."
    def core(text):
        text = text[:-len(suffix)] if text.endswith(suffix) else text
        return " ".join(text.casefold().split())

    intended = {core(p["prompt"]): p["id"] for p in prompts}
    checked = []
    sources = [
        Path("data/prompts/train_v1.jsonl"),
        Path("data/prompts/final_eval_v1.jsonl"),
        Path("step7b_collect_history.py"),
    ]
    for path in sources:
        if not path.is_file():
            continue
        raw = path.read_text()
        if path.suffix == ".jsonl":
            known = {
                core(obj["prompt"] if isinstance(obj, dict) else obj)
                for line in raw.splitlines() if line.strip()
                for obj in (json.loads(line),)
            }
            duplicates = [intended[k] for k in intended.keys() & known]
        else:
            duplicates = [p["id"] for p in prompts if core(p["prompt"]) in raw.casefold()]
        if duplicates:
            raise RuntimeError(f"Eval/history prompt overlap in {path}: {duplicates}")
        checked.append(str(path))

    data = torch.load(history_path, map_location="cpu", weights_only=True)
    known = data.get("prompts", [])
    if known:
        duplicates = [intended[k] for k in intended.keys() & {core(p) for p in known}]
        if duplicates:
            raise RuntimeError(f"Eval prompt overlap in {history_path}: {duplicates}")
        checked.append(f"{history_path}:prompts")
    else:
        print("WARNING: Historical tensor lacks prompt provenance; verify exact disjointness independently", flush=True)
    return checked


def make_plan(prompts, args):
    rng = random.Random(args.seed)
    conditions = [(cap, method) for cap in CAPACITIES for method in PREDICTORS]
    plan = []
    for p in prompts:
        # Vary the condition order per prompt to reduce systematic run-order drift.
        shuffled = conditions.copy()
        rng.shuffle(shuffled)
        for cap, method in shuffled:
            plan.append({**p, "cache_size": cap, "predictor": method,
                         "case": f"{p['id']}/cache{cap}/{method}"})
    return plan


def validate_result(summary, cell, history_sha):
    cfg = summary.get("configuration", {})
    for key in ("cache_size", "predictor", "prompt"):
        if cfg.get(key) != cell[key]:
            raise RuntimeError(f"Result mismatch at {cell['case']}: {key}: {cfg.get(key)!r} != {cell[key]!r}")
    if summary.get("history_sha256") != history_sha:
        raise RuntimeError(f"Historical-map checksum changed in {cell['case']}")
    if summary.get("all_output_ids_identical") is not True:
        raise RuntimeError(f"Prefetch changed generated tokens in {cell['case']}")
    if len(summary.get("paired_differences_on_minus_off_s", [])) < 1:
        raise RuntimeError(f"No paired measurements for {cell['case']}")
    ids = summary["reference_new_token_ids"]
    expected = summary.get("configuration", {}).get("tokens")
    if expected is not None and len(ids) != expected:
        raise RuntimeError(f"Generation ended early in {cell['case']}: got {len(ids)} of {expected}. Fix prompt protocol before full run.")
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="data/prompts/robust_eval_200_v1.jsonl")
    ap.add_argument("--expected-prompts", type=int, default=200)
    ap.add_argument("--history", default="step7b_history.pt")
    ap.add_argument("--output-dir", default="results/robust_200_t64_v1")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--warmup-pairs", type=int, default=1)
    ap.add_argument("--measured-pairs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=0.98)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--max-cells", type=int, default=0, help="0 = all cells; positive = first N pending cells for smoke testing")
    args = ap.parse_args()

    benchmark = Path("experiments/benchmark_hybrid.py")
    if not benchmark.is_file():
        ap.error("Run from repo root; experiments/benchmark_hybrid.py is missing")
    if args.tokens < 1 or args.measured_pairs < 1 or args.warmup_pairs < 0:
        ap.error("Invalid token or pair count")
    if not (0.0 <= args.threshold <= 1.0 and 0.0 <= args.alpha <= 1.0):
        ap.error("Threshold/alpha must be within [0, 1]")
    prompts = load_prompts(args.manifest)
    if len(prompts) != args.expected_prompts:
        ap.error(f"Expected {args.expected_prompts} prompts, found {len(prompts)}")
    checked_sources = check_history_overlap(prompts, args.history)
    history_sha = sha256_file(args.history)
    benchmark_sha = sha256_file(benchmark)
    plan = make_plan(prompts, args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    record = {
        "protocol": "long-decode-robustness-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "prompt_manifest": str(args.manifest),
        "prompt_manifest_sha256": sha256_file(args.manifest),
        "history_file": str(args.history),
        "history_sha256": history_sha,
        "benchmark_sha256": benchmark_sha,
        "git_commit": get_commit(),
        "tokens": args.tokens,
        "warmup_pairs": args.warmup_pairs,
        "measured_pairs": args.measured_pairs,
        "threshold": args.threshold,
        "alpha": args.alpha,
        "seed": args.seed,
        "expected_prompts": args.expected_prompts,
        "cache_sizes": list(CAPACITIES),
        "predictors": list(PREDICTORS),
        "history_prompt_sources_checked_by_exact_string": checked_sources,
        "history_overlap_check_limit": "Exact string match only; verify full provenance of old 8-prompt tensor separately.",
        "cells": plan,
    }
    plan_path = out / "matrix_plan.json"
    if plan_path.exists():
        prior = json.loads(plan_path.read_text())
        stable_keys = ("protocol", "prompt_manifest_sha256", "history_sha256", "benchmark_sha256",
                       "git_commit", "tokens", "warmup_pairs", "measured_pairs", "threshold", "alpha", "seed", "expected_prompts", "cells")
        differences = [key for key in stable_keys if prior.get(key) != record.get(key)]
        if differences:
            raise RuntimeError(f"Output directory contains incompatible results: {differences}. Use a NEW output directory.")
    else:
        plan_path.write_text(json.dumps(record, indent=2) + "\n")

    print(f"Frozen matrix: {len(prompts)} prompts × 3 cache sizes × 2 predictor methods = {len(plan)} paired cases", flush=True)
    print(f"History SHA256: {history_sha}", flush=True)
    if checked_sources:
        print("Literal prompt-overlap check passed for: " + ", ".join(checked_sources), flush=True)
    else:
        print("WARNING: historical prompt list unavailable; cannot independently prove disjointness", flush=True)

    env = dict(os.environ)
    for flag in PROFILE_FLAGS:
        env.pop(flag, None)
    env["PYTHONPATH"] = "src" + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    reference_ids_by_prompt = {}
    completed = 0
    newly_run = 0
    for n, cell in enumerate(plan, 1):
        case_dir = out / cell["case"]
        summary_path = case_dir / "summary.json"
        if summary_path.exists() and (case_dir / "runs.csv").exists():
            summary = json.loads(summary_path.read_text())
            status = "resume"
        else:
            if args.max_cells > 0 and newly_run >= args.max_cells:
                break
            case_dir.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable, str(benchmark),
                "--prompt", cell["prompt"],
                "--cache-size", str(cell["cache_size"]),
                "--predictor", cell["predictor"],
                "--history", args.history,
                "--threshold", str(args.threshold),
                "--alpha", str(args.alpha),
                "--tokens", str(args.tokens),
                "--warmup-pairs", str(args.warmup_pairs),
                "--measured-pairs", str(args.measured_pairs),
                "--seed", str(args.seed),
                "--output-dir", str(case_dir),
            ]
            print(f"[{n:02}/{len(plan)}] Running {cell['id']} / cache {cell['cache_size']} / {cell['predictor']}", flush=True)
            with (case_dir / "run.log").open("w") as logfile:
                result = subprocess.run(command, env=env, stdout=logfile, stderr=subprocess.STDOUT)
            if result.returncode != 0:
                tail = "\n".join((case_dir / "run.log").read_text(errors="replace").splitlines()[-35:])
                raise RuntimeError(f"Benchmark failed: {cell['case']} (exit {result.returncode})\n{tail}")
            if not summary_path.exists():
                raise RuntimeError(f"Benchmark did not save {summary_path}")
            summary = json.loads(summary_path.read_text())
            status = "new"
            newly_run += 1
        token_ids = validate_result(summary, cell, history_sha)
        old = reference_ids_by_prompt.setdefault(cell["id"], token_ids)
        if token_ids != old:
            raise RuntimeError(f"Token IDs disagree across cache/predictor conditions for {cell['id']}")
        completed += 1
        print(f"[{n:02}/{len(plan)}] {status}: OFF {summary['median_off_s']:.3f}s / ON {summary['median_on_s']:.3f}s / {summary['percent_difference']:+.2f}%", flush=True)

    print(f"Completed/verified {completed}/{len(plan)} cases. Results under: {out}", flush=True)
    if completed == len(plan):
        print("Running final aggregation...", flush=True)
        subprocess.run([sys.executable, "experiments/summarize_final_matrix.py", "--results-dir", str(out)], check=True)
        subprocess.run([sys.executable, "experiments/summarize_robustness.py", "--results-dir", str(out)], check=True)
    else:
        print("Partial evaluation; rerun the SAME command to resume (completed cases will be skipped).", flush=True)


if __name__ == "__main__":
    main()
