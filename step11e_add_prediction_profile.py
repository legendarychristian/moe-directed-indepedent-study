"""Step 11E: optional live predictor accuracy and lookup profiling.

From repository root:
    python3 step11e_add_prediction_profile.py
    MOE_PROFILE_PREDICTIONS=1 PYTHONPATH=src python3 tests/profile_prediction_cost.py

Patch fails closed if the current runtime does not match the extracted Step 10F layout.
"""
from pathlib import Path
import ast

runtime_path = Path('src/moe_hybrid/runtime.py')
source = runtime_path.read_text()
if 'MOE_PROFILE_PREDICTIONS' in source:
    raise SystemExit('Prediction instrumentation already exists; no files changed.')

replacements = [
    (
        'import torch\n',
        'import os\nimport time\nimport torch\n\n'
        'PROFILE_PREDICTIONS = os.getenv("MOE_PROFILE_PREDICTIONS", "0") == "1"\n',
    ),
    (
        '            observed[layer_id] = torch.softmax(logits[-1].float(), -1).detach().cpu()\n',
        '            observed[layer_id] = torch.softmax(logits[-1].float(), -1).detach().cpu()\n'
        '            if PROFILE_PREDICTIONS:\n'
        '                # Score a prediction only after its target-layer router runs.\n'
        '                pending = stats.setdefault("_prediction_pending", {})\n'
        '                candidate = pending.pop(layer_id, None)\n'
        '                if candidate is not None:\n'
        '                    expert_id, accepted = candidate\n'
        '                    actual_top1 = int(observed[layer_id].argmax().item())\n'
        '                    correct = int(expert_id == actual_top1)\n'
        '                    stats["predictions_scored"] = stats.get("predictions_scored", 0) + 1\n'
        '                    stats["top1_correct"] = stats.get("top1_correct", 0) + correct\n'
        '                    if accepted:\n'
        '                        stats["accepted_predictions"] = stats.get("accepted_predictions", 0) + 1\n'
        '                        stats["accepted_correct"] = stats.get("accepted_correct", 0) + correct\n',
    ),
    (
        '            predicted_id, confidence = predictor.predict(\n'
        '                observed, known, method=method\n'
        '            )\n',
        '            lookup_start = time.perf_counter() if PROFILE_PREDICTIONS else None\n'
        '            predicted_id, confidence = predictor.predict(\n'
        '                observed, known, method=method\n'
        '            )\n'
        '            if PROFILE_PREDICTIONS:\n'
        '                stats["prediction_lookup_ms"] = (\n'
        '                    stats.get("prediction_lookup_ms", 0.0)\n'
        '                    + 1000 * (time.perf_counter() - lookup_start)\n'
        '                )\n'
        '                stats.setdefault("_prediction_pending", {})[known] = (\n'
        '                    int(predicted_id), confidence >= threshold\n'
        '                )\n',
    ),
]

for old, new in replacements:
    count = source.count(old)
    if count != 1:
        raise SystemExit(
            f'Unexpected runtime format: matched {count} occurrences of {old[:75]!r}. '
            'No files changed.'
        )
    source = source.replace(old, new, 1)

ast.parse(source)

test_source = '''"""Step 11E: live nearest-neighbor vs router top-1, plus lookup cost."""
import os

assert os.getenv("MOE_PROFILE_PREDICTIONS") == "1", (
    "Run with MOE_PROFILE_PREDICTIONS=1"
)

from moe_hybrid.inference import HybridMoE

PROMPT = "What causes ocean tides on Earth?"
EXPECTED_IDS = [187, 187, 48, 8705, 246, 1487, 403, 4269]
method = os.getenv("MOE_PREDICTOR", "nn")
assert method in ("nn", "mean")

engine = HybridMoE(capacity=32, predictor_method=method)
try:
    result = engine.generate(PROMPT, max_new_tokens=8, prefetch=True)
    stats = engine.stats
    scored = stats.get("predictions_scored", 0)
    correct = stats.get("top1_correct", 0)
    accepted = stats.get("accepted_predictions", 0)
    accepted_correct = stats.get("accepted_correct", 0)
    lookup_ms = stats.get("prediction_lookup_ms", 0.0)

    p = engine.predictor
    tensor_bytes = p.history.numel() * p.history.element_size() + sum(
        x.numel() * x.element_size() for x in p.prefixes.values()
    )

    print("Predictor:", method)
    print("Predictions scored:", scored)
    print("Exact top-1 matches:", correct)
    print("Exact top-1 accuracy (%):", round(100 * correct / max(1, scored), 2))
    print("Confidence-gated predictions:", accepted)
    print("Gated correct:", accepted_correct)
    print("Gated top-1 accuracy (%):", round(100 * accepted_correct / max(1, accepted), 2))
    print("Prediction lookup total (ms):", round(lookup_ms, 3))
    print("Prediction lookup mean (ms):", round(lookup_ms / max(1, scored), 4))
    print("History + prefix tensor memory (MiB):", round(tensor_bytes / 1024 ** 2, 3))
    print("Prefetch loads:", result["prefetch_loads"])
    print("Cache hits / misses:", result["hits"], result["misses"])

    assert result["new_token_ids"] == EXPECTED_IDS
    assert scored == stats["predictions"] and scored > 0
    assert 0 <= accepted_correct <= accepted <= scored
    assert 0 <= correct <= scored
    assert lookup_ms >= 0
    assert (result["hits"], result["misses"]) == (
        (62, 178) if method == "nn" else (52, 188)
    )
    print("Step 11E live prediction profiling PASSED")
finally:
    engine.close()
'''
ast.parse(test_source)

test_path = Path('tests/profile_prediction_cost.py')
if test_path.exists():
    raise SystemExit('tests/profile_prediction_cost.py already exists; no files changed.')
runtime_path.write_text(source)
test_path.parent.mkdir(parents=True, exist_ok=True)
test_path.write_text(test_source)
print('Updated src/moe_hybrid/runtime.py (optional prediction profiling)')
print('Created tests/profile_prediction_cost.py')
print('Step 11E patch syntax PASSED')
