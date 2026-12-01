"""One-time Step 11B patch. Run from your repository root.

Creates src/moe_hybrid/timing.py and tests/smoke_timing.py; inserts
per-token time collection into the existing HybridMoE.generate method.
Keeps the expert scheduler, cache, and predictor unchanged.
"""
from pathlib import Path

module = Path('src/moe_hybrid/inference.py')
assert module.is_file(), 'Run this from the repository root.'
src = module.read_text()
assert 'from .timing import TokenTimer' not in src, 'Timing already integrated; patch not applied twice.'

def change(old, new):
    global src
    n = src.count(old)
    assert n == 1, f'Expected 1 occurrence, got {n}: {old[:100]!r}'
    src = src.replace(old, new, 1)

change(
    'from .runtime import make_router_hook\n',
    'from .runtime import make_router_hook\nfrom .timing import TokenTimer\n',
)
change(
    '        torch.cuda.synchronize()\n        start = time.perf_counter()\n',
    '        torch.cuda.synchronize()\n        start = time.perf_counter()\n        token_timer = TokenTimer(start)\n',
)
change(
    '                pad_token_id=self.tokenizer.eos_token_id,\n',
    '                pad_token_id=self.tokenizer.eos_token_id,\n'
    '                stopping_criteria=[token_timer],\n',
)
change(
    '        elapsed = time.perf_counter() - start\n',
    '''        elapsed = time.perf_counter() - start

        # TokenTimer runs after each newly generated token is appended.
        new_token_ids = result[
            0, inputs["input_ids"].shape[1]:
        ].tolist()
        timestamps = token_timer.timestamps
        assert len(timestamps) == len(new_token_ids), (
            "Token timestamp count does not match generated tokens"
        )
        intervals_ms = [
            (b - a) * 1000.0
            for a, b in zip(timestamps, timestamps[1:])
        ]
        ttft_ms = ((timestamps[0] - start) * 1000.0) if timestamps else None
        tpot_ms = (
            sum(intervals_ms) / len(intervals_ms)
            if intervals_ms else None
        )
        decode_tps = (
            1000.0 / tpot_ms
            if tpot_ms is not None and tpot_ms > 0 else None
        )
''',
)
change(
    '''            "new_token_ids": result[
                0, inputs["input_ids"].shape[1]:
            ].tolist(),
''',
    '''            "new_token_ids": new_token_ids,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "decode_tokens_per_s": decode_tps,
            "token_intervals_ms": intervals_ms,
            "timing_method": "synchronized_stopping_criteria",
''',
)

# Validate before modifying the existing module.
compile(src, str(module), 'exec')

timing_text = '''"""Per-token wall-clock timing for Hugging Face greedy generation.

Only for batch size 1. Synchronizes GPU before each timestamp, which adds
measurement overhead. Interpret as instrumented latency, not pure GPU kernel time.
"""
import time
import torch
from transformers import StoppingCriteria


class TokenTimer(StoppingCriteria):
    def __init__(self, start_time):
        self.start_time = start_time
        self.timestamps = []

    def __call__(self, input_ids, scores, **kwargs):
        assert input_ids.shape[0] == 1, "TokenTimer supports batch size 1"
        if input_ids.is_cuda:
            torch.cuda.synchronize(device=input_ids.device)
        self.timestamps.append(time.perf_counter())
        # Record timing without changing the generation stopping policy.
        return torch.zeros(
            input_ids.shape[0], dtype=torch.bool, device=input_ids.device
        )
'''

smoke_text = '''"""Step 11B: confirm token timing does not alter inference behavior."""
import math
from moe_hybrid.inference import HybridMoE

EXPECTED = [187, 187, 48, 8705, 246, 1487, 403, 4269]
engine = HybridMoE(capacity=32, predictor_method="nn")

try:
    for enabled in (False, True):
        r = engine.generate(
            "What causes ocean tides on Earth?",
            max_new_tokens=8,
            prefetch=enabled,
        )
        assert r["new_token_ids"] == EXPECTED
        expected_counts = (62, 178, 15) if enabled else (50, 190, 0)
        assert (r["hits"], r["misses"], r["prefetch_loads"]) == expected_counts

        intervals = r["token_intervals_ms"]
        assert len(intervals) == len(EXPECTED) - 1
        assert all(math.isfinite(v) and v > 0 for v in intervals)
        assert 0 < r["ttft_ms"] <= r["elapsed_s"] * 1000
        assert math.isclose(
            r["tpot_ms"], sum(intervals) / len(intervals), rel_tol=1e-6
        )
        assert math.isclose(
            r["decode_tokens_per_s"], 1000.0 / r["tpot_ms"],
            rel_tol=1e-6,
        )
        print(
            f"Prefetch {'ON' if enabled else 'OFF'}: "
            f"TTFT={r['ttft_ms']:.2f}ms, "
            f"TPOT={r['tpot_ms']:.2f}ms, "
            f"decode={r['decode_tokens_per_s']:.3f} tokens/s, "
            f"hits={r['hits']}, misses={r['misses']}"
        )
    print("Step 11B per-token timing PASSED")
finally:
    engine.close()
'''

compile(timing_text, 'src/moe_hybrid/timing.py', 'exec')
compile(smoke_text, 'tests/smoke_timing.py', 'exec')
timing_file = Path('src/moe_hybrid/timing.py')
test_file = Path('tests/smoke_timing.py')
assert not timing_file.exists(), f'{timing_file} exists. No changes applied.'
assert not test_file.exists(), f'{test_file} exists. No changes applied.'

# The original refactoring files remain in Git history / your local working tree.
timing_file.write_text(timing_text)
test_file.parent.mkdir(parents=True, exist_ok=True)
test_file.write_text(smoke_text)
module.write_text(src)
print('Updated src/moe_hybrid/inference.py')
print('Created src/moe_hybrid/timing.py')
print('Created tests/smoke_timing.py')
print('Step 11B timing patch syntax PASSED')
