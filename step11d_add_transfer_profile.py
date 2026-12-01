"""Step 11D: optional weight-transfer and load-wait profiling.

Apply from the hybrid-MoE repository root:
    python3 step11d_add_transfer_profile.py

Then run:
    MOE_PROFILE_TRANSFERS=1 PYTHONPATH=src python3 tests/profile_transfer_cost.py

Fails closed if the cache layout does not match the known Step 10B implementation.
"""
from pathlib import Path
import ast

path = Path('src/moe_hybrid/cache.py')
source = path.read_text()

if 'MOE_PROFILE_TRANSFERS' in source:
    raise SystemExit('Step 11D profiling already installed; no files changed.')

replacements = [
    (
        'import time\nimport torch\n',
        'import os\nimport time\nimport torch\n\n'
        'PROFILE_TRANSFERS = os.getenv("MOE_PROFILE_TRANSFERS", "0") == "1"\n',
    ),
    (
        '        self.staging_ms = 0.0\n',
        '        self.staging_ms = 0.0\n'
        '        self.weight_h2d_bytes = 0\n'
        '        self.demand_h2d_bytes = 0\n'
        '        self.prefetch_h2d_bytes = 0\n'
        '        self.eviction_wait_ms = 0.0\n'
        '        self.host_enqueue_ms = 0.0\n'
        '        self.copy_events = []\n'
        '        self.load_wait_events = []\n',
    ),
    (
        '            old["ready"].synchronize()\n',
        '            evict_start = time.perf_counter() if PROFILE_TRANSFERS else None\n'
        '            old["ready"].synchronize()\n'
        '            if PROFILE_TRANSFERS:\n'
        '                self.eviction_wait_ms += (time.perf_counter() - evict_start) * 1000\n',
    ),
    (
        '        with torch.cuda.stream(self.copy_stream):\n'
        '            gate_gpu = gate_pin.to("cuda", non_blocking=True)\n'
        '            down_gpu = down_pin.to("cuda", non_blocking=True)\n'
        '            ready = torch.cuda.Event()\n'
        '            ready.record(self.copy_stream)\n',
        '        # Track actual expert weight H2D bytes (regardless of whether profiling is enabled).\n'
        '        bytes_this_load = (\n'
        '            gate_pin.numel() * gate_pin.element_size()\n'
        '            + down_pin.numel() * down_pin.element_size()\n'
        '        )\n'
        '        self.weight_h2d_bytes += bytes_this_load\n'
        '        if source == "prefetch":\n'
        '            self.prefetch_h2d_bytes += bytes_this_load\n'
        '        else:\n'
        '            self.demand_h2d_bytes += bytes_this_load\n'
        '\n'
        '        enqueue_start = time.perf_counter() if PROFILE_TRANSFERS else None\n'
        '        with torch.cuda.stream(self.copy_stream):\n'
        '            if PROFILE_TRANSFERS:\n'
        '                copy_start = torch.cuda.Event(enable_timing=True)\n'
        '                copy_end = torch.cuda.Event(enable_timing=True)\n'
        '                copy_start.record()\n'
        '            gate_gpu = gate_pin.to("cuda", non_blocking=True)\n'
        '            down_gpu = down_pin.to("cuda", non_blocking=True)\n'
        '            if PROFILE_TRANSFERS:\n'
        '                copy_end.record()\n'
        '            ready = torch.cuda.Event()\n'
        '            ready.record(self.copy_stream)\n'
        '        if PROFILE_TRANSFERS:\n'
        '            self.host_enqueue_ms += (time.perf_counter() - enqueue_start) * 1000\n'
        '            self.copy_events.append((copy_start, copy_end, source))\n',
    ),
    (
        '        stream = torch.cuda.current_stream()\n'
        '        stream.wait_event(entry["ready"])\n'
        '        for weight in entry["weights"]:\n',
        '        stream = torch.cuda.current_stream()\n'
        '        prior_source = entry["source"]\n'
        '        if PROFILE_TRANSFERS and prior_source != "used":\n'
        '            wait_start = torch.cuda.Event(enable_timing=True)\n'
        '            wait_end = torch.cuda.Event(enable_timing=True)\n'
        '            wait_start.record(stream)\n'
        '        stream.wait_event(entry["ready"])\n'
        '        if PROFILE_TRANSFERS and prior_source != "used":\n'
        '            wait_end.record(stream)\n'
        '            self.load_wait_events.append((wait_start, wait_end, prior_source))\n'
        '        for weight in entry["weights"]:\n',
    ),
]

for old, new in replacements:
    count = source.count(old)
    if count != 1:
        raise SystemExit(f'Unexpected cache structure ({count} matches) for:\n{old[:150]!r}. No files changed.')
    source = source.replace(old, new, 1)

ast.parse(source)

smoke = '''"""Step 11D: profile transfer volumes, CUDA copies and load stalls."""
import os

assert os.getenv("MOE_PROFILE_TRANSFERS") == "1", "Run with MOE_PROFILE_TRANSFERS=1"

import torch
from moe_hybrid.inference import HybridMoE

PROMPT = "What causes ocean tides on Earth?"
EXPECTED = [187, 187, 48, 8705, 246, 1487, 403, 4269]
MIB = 1024 ** 2
engine = HybridMoE(capacity=32, predictor_method="nn")

try:
    for enabled in (False, True):
        result = engine.generate(PROMPT, max_new_tokens=8, prefetch=enabled)
        torch.cuda.synchronize()  # Every recorded CUDA event must have completed.
        cache = engine.cache
        copy_events = cache.copy_events
        wait_events = cache.load_wait_events
        copy_ms = sum(a.elapsed_time(b) for a, b, _ in copy_events)
        demand_wait_ms = sum(
            a.elapsed_time(b) for a, b, src in wait_events if src == "demand"
        )
        prefetch_wait_ms = sum(
            a.elapsed_time(b) for a, b, src in wait_events if src == "prefetch"
        )
        pending = sum(1 for e in cache.entries.values() if e["source"] == "prefetch")

        assert result["new_token_ids"] == EXPECTED
        assert (result["hits"], result["misses"], result["prefetch_loads"]) == (
            (62, 178, 15) if enabled else (50, 190, 0)
        )
        assert len(copy_events) == result["demand_loads"] + result["prefetch_loads"]
        assert cache.weight_h2d_bytes == cache.demand_h2d_bytes + cache.prefetch_h2d_bytes
        assert cache.weight_h2d_bytes // MIB == 12 * len(copy_events)
        assert cache.prefetch_h2d_bytes // MIB == 12 * result["prefetch_loads"]
        assert 0 <= len(wait_events) <= result["gpu_exec"]
        assert copy_ms >= 0 and demand_wait_ms >= 0 and prefetch_wait_ms >= 0

        print(f"\\nPrefetch {'ON' if enabled else 'OFF'}")
        print(f"  Total inference: {1000 * result['elapsed_s']:.1f} ms")
        print(f"  Weight transfers: {len(copy_events)} ({result['demand_loads']} demand + {result['prefetch_loads']} prefetch)")
        print(f"  Weight H2D: {cache.weight_h2d_bytes / MIB:.0f} MiB total, "
              f"{cache.demand_h2d_bytes / MIB:.0f} MiB demand, {cache.prefetch_h2d_bytes / MIB:.0f} MiB prefetch")
        print(f"  Pinned staging (host summed): {cache.staging_ms:.1f} ms")
        print(f"  CUDA copy-stream intervals (sum): {copy_ms:.1f} ms")
        print(f"  Host enqueue (summed): {cache.host_enqueue_ms:.1f} ms")
        print(f"  GPU stream waits for demand loads (sum): {demand_wait_ms:.1f} ms")
        print(f"  GPU stream waits for useful prefetched loads (sum): {prefetch_wait_ms:.1f} ms")
        print(f"  Host eviction waits (sum): {cache.eviction_wait_ms:.1f} ms")
        print(f"  Useful / evicted-wasted / still-pending prefetches: "
              f"{cache.useful_prefetches} / {cache.wasted_prefetches} / {pending}")

    print("\\nStep 11D transfer + load-wait profiling PASSED")
finally:
    engine.close()
'''
ast.parse(smoke)

testpath = Path('tests/profile_transfer_cost.py')
if testpath.exists():
    raise SystemExit('tests/profile_transfer_cost.py already exists; no files changed.')

path.write_text(source)
testpath.parent.mkdir(parents=True, exist_ok=True)
testpath.write_text(smoke)
print('Updated src/moe_hybrid/cache.py (optional transfer profiling)')
print('Created tests/profile_transfer_cost.py')
print('Use MOE_PROFILE_TRANSFERS=1 to enable CUDA transfer/wait events')
print('Step 11D patch syntax PASSED')
