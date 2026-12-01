"""Step 11F: create a separate benchmark runner with all current diagnostic metrics.

Run from repo root: python3 step11f_add_benchmark_diagnostics.py
Keeps experiments/benchmark_hybrid.py unchanged.
"""
from pathlib import Path
import ast

source_path = Path('experiments/benchmark_hybrid.py')
output_path = Path('experiments/benchmark_diagnostics.py')
assert source_path.is_file(), f'Missing {source_path}; run from repository root'
assert not output_path.exists(), f'{output_path} already exists; no changes applied'
source = source_path.read_text()


def replace_once(old, new):
    global source
    count = source.count(old)
    assert count == 1, f'Expected one occurrence; found {count}: {old[:80]!r}'
    source = source.replace(old, new, 1)


replace_once('import argparse\n', 'import argparse\nimport os\nimport math\n')

helper = '''def collect_profile_metrics(engine):
    """Return scalar diagnostic fields from the most recent generate() call.

    Disabled profilers produce None, not misleading zeros. Sums are *not*
    additive components of end-to-end latency; CPU and GPU can overlap.
    """
    cache = engine.cache
    stats = engine.stats
    profile_cpu = os.getenv("MOE_PROFILE_EXPERTS") == "1"
    profile_h2d = os.getenv("MOE_PROFILE_TRANSFERS") == "1"
    profile_pred = os.getenv("MOE_PROFILE_PREDICTIONS") == "1"
    mib = 1024 ** 2

    scored = stats.get("predictions_scored", 0)
    accepted = stats.get("accepted_predictions", 0)
    prefix_bytes = sum(x.numel() * x.element_size() for x in engine.predictor.prefixes.values())
    map_bytes = engine.predictor.history.numel() * engine.predictor.history.element_size()

    copy_events = cache.copy_events if profile_h2d else []
    wait_events = cache.load_wait_events if profile_h2d else []
    gpu_events = stats.get("gpu_expert_events", []) if profile_cpu else []

    return {
        "cpu_expert_compute_ms_sum": stats.get("cpu_expert_math_ms", 0.0) if profile_cpu else None,
        "gpu_expert_math_cuda_ms_sum": sum(a.elapsed_time(b) for a, b in gpu_events) if profile_cpu else None,
        "activation_h2d_call_ms_sum": stats.get("activation_to_gpu_call_ms", 0.0) if profile_cpu else None,
        "weight_h2d_mib": cache.weight_h2d_bytes / mib,
        "demand_weight_h2d_mib": cache.demand_h2d_bytes / mib,
        "prefetch_weight_h2d_mib": cache.prefetch_h2d_bytes / mib,
        "pinned_staging_ms_sum": cache.staging_ms,
        "cuda_weight_copy_ms_sum": sum(a.elapsed_time(b) for a, b, _ in copy_events) if profile_h2d else None,
        "host_enqueue_ms_sum": cache.host_enqueue_ms if profile_h2d else None,
        "gpu_demand_load_wait_ms_sum": sum(a.elapsed_time(b) for a, b, src in wait_events if src == "demand") if profile_h2d else None,
        "gpu_prefetch_load_wait_ms_sum": sum(a.elapsed_time(b) for a, b, src in wait_events if src == "prefetch") if profile_h2d else None,
        "host_eviction_wait_ms_sum": cache.eviction_wait_ms if profile_h2d else None,
        "unconsumed_prefetches_at_end": sum(e["source"] == "prefetch" for e in cache.entries.values()),
        "predictions_scored": scored if profile_pred else None,
        "prediction_top1_accuracy": stats.get("top1_correct", 0) / scored if profile_pred and scored else None,
        "confidence_gated_predictions": accepted if profile_pred else None,
        "confidence_gated_top1_accuracy": stats.get("accepted_correct", 0) / accepted if profile_pred and accepted else None,
        "prediction_lookup_ms_sum": stats.get("prediction_lookup_ms", 0.0) if profile_pred else None,
        "prediction_lookup_ms_mean": stats.get("prediction_lookup_ms", 0.0) / scored if profile_pred and scored else None,
        "predictor_tensor_mib": (prefix_bytes + map_bytes) / mib,
    }


'''
replace_once('def main():\n', helper + 'def main():\n')
replace_once('''                row = {
''', '''                # Store token intervals as machine-readable JSON within CSV.
                if "token_intervals_ms" in m:
                    m["token_intervals_ms"] = json.dumps(m["token_intervals_ms"])
                row = {
''')
replace_once('''                    **m,
''', '''                    **m,
                    **collect_profile_metrics(engine),
''')
replace_once('''    summary = {
''', '''    measured_rows = [r for r in rows if r["phase"] == "measured"]
    metric_fields = [
        "ttft_ms", "tpot_ms", "decode_tokens_per_s", "elapsed_s",
        "hit_rate", "weight_h2d_mib", "cpu_expert_compute_ms_sum",
        "gpu_expert_math_cuda_ms_sum", "activation_h2d_call_ms_sum",
        "pinned_staging_ms_sum", "cuda_weight_copy_ms_sum",
        "gpu_demand_load_wait_ms_sum", "gpu_prefetch_load_wait_ms_sum",
        "host_enqueue_ms_sum", "host_eviction_wait_ms_sum",
        "prediction_top1_accuracy", "confidence_gated_top1_accuracy",
        "prediction_lookup_ms_sum", "prediction_lookup_ms_mean",
        "predictor_tensor_mib", "unconsumed_prefetches_at_end",
        "hits", "misses", "demand_loads", "prefetch_loads",
        "useful_prefetches", "wasted_prefetches",
    ]
    median_by_mode = {}
    for mode in ("off", "on"):
        mode_rows = [r for r in measured_rows if r["prefetch"] == mode]
        median_by_mode[mode] = {}
        for field in metric_fields:
            vals = [r.get(field) for r in mode_rows]
            vals = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
            median_by_mode[mode][field] = statistics.median(vals) if vals else None

    summary = {
        "metric_medians_by_mode": median_by_mode,
        "profiling_flags": {
            "experts": os.getenv("MOE_PROFILE_EXPERTS") == "1",
            "transfers": os.getenv("MOE_PROFILE_TRANSFERS") == "1",
            "predictions": os.getenv("MOE_PROFILE_PREDICTIONS") == "1",
        },
        "measurement_note": "CUDA events, host call times, and wall times can overlap; do not sum as exclusive latency. Profiler instrumentation changes timing.",
''')
replace_once('''    print("Step 10H benchmark runner PASSED")
''', '''    print("Step 11F diagnostic benchmark PASSED")
''')
ast.parse(source)
output_path.write_text(source)
print(f'Created {output_path} (original benchmark preserved)')
print('Step 11F diagnostic runner syntax PASSED')
