
import time
import types
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"
THRESHOLD = 0.98
TARGET_LAYER = 4
PROMPT = "Explain why the sky appears blue in one sentence."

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

# Dedicated CUDA stream for weight transfers.
copy_stream = torch.cuda.Stream()

# Keep pinned CPU buffers alive until transfers complete.
pinned_buffers = {}

# Track completion events for each prefetched expert.
copy_events = {}


def prefetch_expert(expert_id):
    if expert_id in gpu_cache:
        return

    assert len(gpu_cache) < 3

    # Stage the expert's CPU weights in pinned memory.
    gate_cpu = (
        experts.gate_up_proj[expert_id]
        .detach().contiguous().pin_memory()
    )

    down_cpu = (
        experts.down_proj[expert_id]
        .detach().contiguous().pin_memory()
    )

    pinned_buffers[expert_id] = (gate_cpu, down_cpu)

    # Schedule the transfers on our dedicated stream.
    with torch.cuda.stream(copy_stream):
        start_event = torch.cuda.Event(enable_timing=True)
        ready_event = torch.cuda.Event(enable_timing=True)

        start_event.record()

        gate_gpu = gate_cpu.to(
            "cuda", non_blocking=True
        )

        down_gpu = down_cpu.to(
            "cuda", non_blocking=True
        )

        ready_event.record()

    gpu_cache[expert_id] = (gate_gpu, down_gpu)
    copy_events[expert_id] = (start_event, ready_event)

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

        if confidence >= THRESHOLD:
            start = time.perf_counter()

            for expert_id in predicted:
                prefetch_expert(expert_id)
                stats["prefetches"] += 1

            # No torch.cuda.synchronize() here.
            # The model can continue executing Layer 3.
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

                # If this expert was prefetched asynchronously,
                # wait until its weights are ready before using them.
                if expert_id in copy_events:
                    ready_event = copy_events[expert_id][1]
                    torch.cuda.current_stream().wait_event(ready_event)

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

with torch.inference_mode():
    hybrid = model(
        **inputs,
        use_cache=False,
    ).logits[:, -1].float()

for hook in hooks:
    hook.remove()

relative_error = (
    (hybrid - reference).abs().mean()
    / reference.abs().mean().clamp_min(1e-8)
).item()

# Ensure even unused prefetches have completed.
copy_stream.synchronize()

print("\nAsynchronous transfer details:")

for expert_id, (start_event, ready_event) in copy_events.items():
    copy_ms = start_event.elapsed_time(ready_event)

    print(
        f"Expert {expert_id} H2D copy time: "
        f"{copy_ms:.3f} ms"
    )

print(
    "Host staging + enqueue time (ms):",
    round(stats["prefetch_ms"], 3),
)

print("Layer 4 expert master weights:", experts.gate_up_proj.device)
print("Offload saved (GiB):", round((before - after) / 1024**3, 3))

print("Historical cosine similarity:", stats["similarity"])
print("Predicted expert:", stats["predicted"])
print("Actual top-1 expert:", stats["actual"])

print("Prefetch transfers:", stats["prefetches"])
print("Host staging + enqueue time (ms):", round(stats["prefetch_ms"], 3))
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
assert stats["prefetches"] == 2
assert stats["hits"] == 1
assert stats["misses"] == 0
assert stats["actual"] in copy_events
assert all(event[1].query() for event in copy_events.values())

print("Step 8G asynchronous live prefetch test PASSED")