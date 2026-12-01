"""Optional Step 11C expert compute profiling patch for the modular MoE repo.

Run from the repository root: python3 step11c_add_expert_profile.py
Then: MOE_PROFILE_EXPERTS=1 PYTHONPATH=src python3 tests/profile_expert_compute.py
"""

from pathlib import Path
import ast

executor = Path("src/moe_hybrid/executor.py")
source = executor.read_text()
if "MOE_PROFILE_EXPERTS" in source:
    raise SystemExit("Profiling patch already present; no files changed.")

# Only accept the known, validated executor's method body. Fail closed if it differs.
required = [
    "import torch\n",
    "gate_up, down = cache.demand((layer_id, expert_id))",
    "gate_up = self.gate_up_proj[expert_id].float()",
    "value = value.to(\"cuda\", dtype=hidden_states.dtype)",
    "value = F.linear(F.silu(gate) * up, down)",
]
for needle in required:
    if needle not in source:
        raise SystemExit(f"Executor format differs; no files changed. Missing: {needle}")
if source.count("value = F.linear(F.silu(gate) * up, down)") != 2:
    raise SystemExit("Expected exactly two expert-compute blocks; no files changed.")

lines = source.splitlines(keepends=True)

def before(target, snippet, occurrence=1):
    global lines
    positions = [i for i, line in enumerate(lines) if line.strip() == target]
    if len(positions) < occurrence:
        raise ValueError(f"Cannot locate {target!r}")
    i = positions[occurrence - 1]
    indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
    lines[i:i] = [indent + x + "\n" for x in snippet.splitlines()]

def after(target, snippet, occurrence=1):
    global lines
    positions = [i for i, line in enumerate(lines) if line.strip() == target]
    if len(positions) < occurrence:
        raise ValueError(f"Cannot locate {target!r}")
    i = positions[occurrence - 1]
    indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
    lines[i + 1:i + 1] = [indent + x + "\n" for x in snippet.splitlines()]

# GPU: CUDA events enclose ONLY the GPU expert matmuls and activation math.
after(
    "gate_up, down = cache.demand((layer_id, expert_id))",
    """if PROFILE_EXPERTS:
    gpu_start = torch.cuda.Event(enable_timing=True)
    gpu_end = torch.cuda.Event(enable_timing=True)
    gpu_start.record()""",
)
after(
    "value = F.linear(F.silu(gate) * up, down)",
    """if PROFILE_EXPERTS:
    gpu_end.record()
    stats.setdefault("gpu_expert_events", []).append((gpu_start, gpu_end))""",
    1,
)

# CPU: host wall time around float conversion and two expert matmuls.
before(
    "gate_up = self.gate_up_proj[expert_id].float()",
    "cpu_start = time.perf_counter() if PROFILE_EXPERTS else None",
)
after(
    "value = F.linear(F.silu(gate) * up, down)",
    """if PROFILE_EXPERTS:
    stats["cpu_expert_math_ms"] = (
        stats.get("cpu_expert_math_ms", 0.0)
        + (time.perf_counter() - cpu_start) * 1000.0
    )""",
    2,
)

# The CPU->GPU activation-output transfer call is a distinct cost.
before(
    'value = value.to("cuda", dtype=hidden_states.dtype)',
    "activation_start = time.perf_counter() if PROFILE_EXPERTS else None",
)
after(
    'value = value.to("cuda", dtype=hidden_states.dtype)',
    """if PROFILE_EXPERTS:
    stats["activation_to_gpu_call_ms"] = (
        stats.get("activation_to_gpu_call_ms", 0.0)
        + (time.perf_counter() - activation_start) * 1000.0
    )""",
)

patched = "".join(lines)
patched = patched.replace(
    "import torch\n",
    'import os\nimport time\nimport torch\n\nPROFILE_EXPERTS = os.getenv("MOE_PROFILE_EXPERTS", "0") == "1"\n',
    1,
)
ast.parse(patched)

profile_test = '''"""Step 11C: profile CPU and GPU expert execution on the same 8-token test."""
import os
assert os.getenv("MOE_PROFILE_EXPERTS") == "1", "Run with MOE_PROFILE_EXPERTS=1"

import torch
from moe_hybrid.inference import HybridMoE

PROMPT = "What causes ocean tides on Earth?"
EXPECTED = [187, 187, 48, 8705, 246, 1487, 403, 4269]
engine = HybridMoE(capacity=32, predictor_method="nn")

try:
    for enabled in (False, True):
        result = engine.generate(PROMPT, max_new_tokens=8, prefetch=enabled)
        torch.cuda.synchronize()
        stats = engine.stats
        pairs = stats.get("gpu_expert_events", [])
        assert len(pairs) == result["gpu_exec"] == 240
        gpu_math_ms = sum(start.elapsed_time(end) for start, end in pairs)
        cpu_math_ms = stats.get("cpu_expert_math_ms", 0.0)
        activation_ms = stats.get("activation_to_gpu_call_ms", 0.0)

        assert gpu_math_ms > 0
        assert cpu_math_ms > 0
        assert activation_ms > 0
        assert result["new_token_ids"] == EXPECTED
        assert (result["hits"], result["misses"], result["prefetch_loads"]) == (
            (62, 178, 15) if enabled else (50, 190, 0)
        )

        # CPU vs GPU sum is NOT an end-to-end latency breakdown: streams overlap,
        # CUDA kernel timing excludes other model ops, and event recording adds overhead.
        label = "ON" if enabled else "OFF"
        print(f"\\nPrefetch {label}")
        print(f"  Total inference time: {result['elapsed_s'] * 1000:.1f} ms")
        print(f"  CPU expert compute (sum, wall): {cpu_math_ms:.1f} ms")
        print(f"  GPU expert math (sum, CUDA events): {gpu_math_ms:.1f} ms")
        print(f"  CPU-to-GPU activation call time (sum, wall): {activation_ms:.1f} ms")
        print(f"  CPU/GPU expert executions: {result['cpu_exec']} / {result['gpu_exec']}")
        print(f"  Cache hits / misses: {result['hits']} / {result['misses']}")

    print("\\nStep 11C expert compute profiling PASSED")
finally:
    engine.close()
'''
ast.parse(profile_test)

test_path = Path("tests/profile_expert_compute.py")
if test_path.exists():
    raise SystemExit("tests/profile_expert_compute.py already exists; no files changed.")

executor.write_text(patched)
test_path.write_text(profile_test)
print("Patched src/moe_hybrid/executor.py with optional expert profiling")
print("Created tests/profile_expert_compute.py")
print("Normal inference unchanged when MOE_PROFILE_EXPERTS is unset")
print("Step 11C profiling patch syntax PASSED")
