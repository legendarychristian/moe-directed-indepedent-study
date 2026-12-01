
import time
import types
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
import statistics

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"
THRESHOLD = 0.98
TARGET_LAYER = 4
PROMPT = os.environ.get(
    "MOE_PROMPT",
    "Explain why the sky appears blue in one sentence.",
)
PREFETCH_ENABLED = os.environ.get(
    "MOE_PREFETCH", "1"
) == "1"
torch.manual_seed(42)

# Load historical router maps.
history = torch.load(
    "step7b_history.pt",
    map_location="cpu",
    weights_only=True,
)["expert_maps"].float().reshape(-1, 16, 64)

# Historical prefixes for Layers 0-3.
prefixes = F.normalize(
    history[:, :4].reshape(-1, 4 * 64),
    dim=-1,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map=0,
    local_files_only=True,
).eval()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    local_files_only=True,
)

inputs = tokenizer(
    PROMPT,
    return_tensors="pt",
).to("cuda")

# GPU-only reference.
with torch.inference_mode():
    reference = model(
        **inputs,
        use_cache=False,
    ).logits[:, -1].float()

# Offload only Layer 4's experts.
experts = model.model.layers[TARGET_LAYER].mlp.experts

before = torch.cuda.memory_allocated()
experts.to("cpu")
after = torch.cuda.memory_allocated()

observed = {}
gpu_cache = {}

stats = {
    "similarity": None,
    "predicted": None,
    "actual": None,
    "prefetches": 0,
    "prefetch_ms": 0.0,
    "hits": 0,
    "misses": 0,
    "gpu_executions": 0,
    "cpu_executions": 0,
}


def load_expert(expert_id):
    """Copy real expert weights from CPU to GPU, unless cached."""
    if expert_id not in gpu_cache:
        assert len(gpu_cache) < 3

        gpu_cache[expert_id] = (
            experts.gate_up_proj[expert_id].detach().to("cuda"),
            experts.down_proj[expert_id].detach().to("cuda"),
        )

    return gpu_cache[expert_id]


def make_router_hook(layer_id):
    def hook(module, args, result):
        logits, _, _ = result

        # Capture last prompt token's router probabilities.
        observed[layer_id] = torch.softmax(
            logits[-1].float(),
            dim=-1,
        ).detach().cpu()

        if layer_id != 3:
            return

        # Layer 4 has not executed yet.
        assert set(observed) == {0, 1, 2, 3}

        query = F.normalize(
            torch.cat([observed[i] for i in range(4)]),
            dim=0,
        )

        similarities = prefixes @ query
        nearest_id = int(similarities.argmax())

        confidence = float(similarities[nearest_id])
        predicted = (
            history[nearest_id, TARGET_LAYER]
            .topk(2)
            .indices.tolist()
        )

        stats["similarity"] = confidence
        stats["predicted"] = predicted

        if PREFETCH_ENABLED and confidence >= THRESHOLD:    
            start = time.perf_counter()

            for expert_id in predicted:
                load_expert(expert_id)
                stats["prefetches"] += 1

            torch.cuda.synchronize()

            stats["prefetch_ms"] = (
                time.perf_counter() - start
            ) * 1000

    return hook


hooks = [
    model.model.layers[i].mlp.gate.register_forward_hook(
        make_router_hook(i)
    )
    for i in range(4)
]


def hybrid_forward(self, hidden_states, top_k_index, top_k_weights):
    output = torch.zeros_like(hidden_states)
    last_token = hidden_states.shape[0] - 1

    for token_id in range(hidden_states.shape[0]):
        x_gpu = hidden_states[token_id:token_id + 1]
        x_cpu = x_gpu.float().cpu()

        for rank in range(top_k_index.shape[1]):
            expert_id = int(top_k_index[token_id, rank])
            weight = top_k_weights[token_id, rank]

            # For this pilot, use the GPU for only the last
            # prompt token's highest-ranked expert.
            if token_id == last_token and rank == 0:
                stats["actual"] = expert_id

                if expert_id in gpu_cache:
                    stats["hits"] += 1
                else:
                    stats["misses"] += 1

                gate_up, down = load_expert(expert_id)

                gate, up = F.linear(
                    x_gpu, gate_up
                ).chunk(2, dim=-1)

                result = F.linear(F.silu(gate) * up, down)

                stats["gpu_executions"] += 1

            else:
                # All other selected expert computations use CPU.
                gate_up = self.gate_up_proj[expert_id].float()
                down = self.down_proj[expert_id].float()

                gate, up = F.linear(
                    x_cpu, gate_up
                ).chunk(2, dim=-1)

                result = F.linear(F.silu(gate) * up, down)

                result = result.to(
                    "cuda",
                    dtype=hidden_states.dtype,
                )

                stats["cpu_executions"] += 1

            output[token_id:token_id + 1] += weight * result

    return output


# Replace Layer 4's expert computation.
experts.forward = types.MethodType(
    hybrid_forward,
    experts,
)

timings_ms = {False: [], True: []}
run_counts = {}

with torch.inference_mode():
    for run in range(15):
        # Alternate execution order to reduce ordering bias.
        order = (
            (False, True) if run % 2 == 0
            else (True, False)
        )

        for enabled in order:
            PREFETCH_ENABLED = enabled

            # Start every run with an empty expert cache.
            gpu_cache.clear()
            observed.clear()

            stats.update({
                "similarity": None,
                "predicted": None,
                "actual": None,
                "prefetches": 0,
                "prefetch_ms": 0.0,
                "hits": 0,
                "misses": 0,
                "gpu_executions": 0,
                "cpu_executions": 0,
            })

            torch.cuda.synchronize()
            start = time.perf_counter()

            hybrid = model(
                **inputs,
                use_cache=False,
            ).logits[:, -1].float()

            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000

            # Ignore the first three rounds (warmup).
            if run >= 3:
                timings_ms[enabled].append(elapsed_ms)
                run_counts[enabled] = (
                    stats["prefetches"],
                    stats["hits"],
                    stats["misses"],
                )

# Preserve the existing forward_ms print.
forward_ms = statistics.median(timings_ms[True])

no_prefetch_ms = statistics.median(timings_ms[False])
prefetch_ms = statistics.median(timings_ms[True])

print("\nRepeated timing comparison:")
print("Measured runs per configuration:", len(timings_ms[True]))
print("No-prefetch median (ms):", round(no_prefetch_ms, 3))
print("Prefetch median (ms):", round(prefetch_ms, 3))
print("Difference (ms):", round(prefetch_ms - no_prefetch_ms, 3))

print("No-prefetch range (ms):",
      round(min(timings_ms[False]), 3),
      round(max(timings_ms[False]), 3))

print("Prefetch range (ms):",
      round(min(timings_ms[True]), 3),
      round(max(timings_ms[True]), 3))

print("Counts (prefetches, hits, misses):", run_counts)


for hook in hooks:
    hook.remove()

relative_error = (
    (hybrid - reference).abs().mean()
    / reference.abs().mean().clamp_min(1e-8)
).item()

print("Layer 4 expert master weights:", experts.gate_up_proj.device)
print("Offload saved (GiB):", round((before - after) / 1024**3, 3))

print("Historical cosine similarity:", stats["similarity"])
print("Predicted expert:", stats["predicted"])
print("Actual top-1 expert:", stats["actual"])

print("Prefetch transfers:", stats["prefetches"])
print("Prefetch copy time (ms):", round(stats["prefetch_ms"], 3))
print("Demand cache hits:", stats["hits"])
print("Demand cache misses:", stats["misses"])
print("Cached expert IDs:", list(gpu_cache))

print("GPU expert executions:", stats["gpu_executions"])
print("CPU expert executions:", stats["cpu_executions"])
print("Relative mean logit error:", relative_error)

print("Reference next-token ID:", int(reference.argmax()))
print("Hybrid next-token ID:", int(hybrid.argmax()))

assert experts.gate_up_proj.device.type == "cpu"
assert stats["similarity"] is not None
assert stats["gpu_executions"] == 1
assert stats["hits"] + stats["misses"] == 1
assert len(gpu_cache) <= 3
assert torch.isfinite(hybrid).all()
assert relative_error < 0.1
# Prefetch may be skipped if similarity is below 0.98.
assert stats["prefetches"] in (0, 2)

# The highest-ranked expert must execute exactly once.
assert stats["hits"] + stats["misses"] == 1

# A hit requires both a prefetch and a correct prediction.
expected_hit = int(
    stats["prefetches"] == 2
    and stats["actual"] in stats["predicted"]
)

assert stats["hits"] == expected_hit

print("Prefetch enabled:", PREFETCH_ENABLED)
print("Hybrid forward time (ms):", round(forward_ms, 3))
print("Prompt:", PROMPT)
print("Step 8C multi-prompt live prefetch test PASSED")
