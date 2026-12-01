
import types
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"
torch.manual_seed(42)


class RealExpertCache:
    def __init__(self, capacity=2, alpha=0.5):
        self.capacity = capacity
        self.alpha = alpha
        self.entries = {}
        self.priorities = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def update_mrs(self, layer_id, probabilities):
        p = probabilities.detach().float().mean(dim=0).cpu()
        scores = torch.zeros_like(p)
        ids = torch.topk(p, min(16, p.numel())).indices
        scores[ids] = p[ids]

        for expert_id, score in enumerate(scores.tolist()):
            key = (layer_id, expert_id)
            old = self.priorities.get(key, 0.0)
            self.priorities[key] = (
                self.alpha * score
                + (1 - self.alpha) * old
            )

    def get(self, layer_id, expert_id, cpu_experts):
        key = (layer_id, expert_id)

        if key in self.entries:
            self.hits += 1
            return self.entries[key]

        self.misses += 1

        if len(self.entries) >= self.capacity:
            print("\nMRS eviction decision:")

            for cached_key in self.entries:
                score = self.priorities.get(cached_key, 0.0)
                print(f"  Cached {cached_key}: score={score:.6f}")

            victim = min(
                self.entries,
                key=lambda k: self.priorities.get(k, 0.0),
            )

            print("  Evicting:", victim)
            print("  Loading:", key)

            del self.entries[victim]
            self.evictions += 1

        weights = (
            cpu_experts.gate_up_proj[expert_id]
                .detach().to("cuda"),
            cpu_experts.down_proj[expert_id]
                .detach().to("cuda"),
        )

        self.entries[key] = weights
        return weights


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

input_ids = tokenizer(
    "Hello",
    add_special_tokens=False,
    return_tensors="pt",
)["input_ids"][:, -1:].to("cuda")

# Native reference, before offloading.
with torch.inference_mode():
    reference_logits = model(
        input_ids=input_ids,
        use_cache=False,
    ).logits.float()

blocks = [
    (i, model.model.layers[i].mlp)
    for i in range(model.config.num_hidden_layers)
]

before = torch.cuda.memory_allocated()

for layer_id, mlp in blocks:
    mlp.experts.to("cpu")

after = torch.cuda.memory_allocated()

cache = RealExpertCache(capacity=4)
counts = {
    "forward": 0,
    "gpu": 0,
    "cpu": 0,
    "top1": [],
}


# Each router updates the priorities of its own experts.
def make_router_hook(layer_id):
    def hook(module, args, output):
        logits, _, _ = output
        probabilities = torch.softmax(
            logits.float(), dim=-1
        )
        cache.update_mrs(layer_id, probabilities)

    return hook


hooks = [
    mlp.gate.register_forward_hook(
        make_router_hook(layer_id)
    )
    for layer_id, mlp in blocks
]


def hybrid_forward(self, hidden_states, top_k_index, top_k_weights):
    output = torch.zeros_like(hidden_states)
    cpu_inputs = hidden_states.float().cpu()

    layer_id = self.cache_layer_id
    counts["forward"] += 1

    for token_idx in range(hidden_states.shape[0]):
        x_gpu = hidden_states[token_idx:token_idx + 1]
        x_cpu = cpu_inputs[token_idx:token_idx + 1]

        for rank in range(top_k_index.shape[1]):
            expert_id = int(top_k_index[token_idx, rank].item())
            weight = top_k_weights[token_idx, rank]

            if rank == 0:
                # Highest-ranked expert uses the shared GPU cache.
                gate_up, down = cache.get(
                    layer_id, expert_id, self
                )

                gate, up = F.linear(
                    x_gpu, gate_up
                ).chunk(2, dim=-1)

                result = F.linear(F.silu(gate) * up, down)

                counts["gpu"] += 1
                counts["top1"].append((layer_id, expert_id))

            else:
                # Other seven experts execute on CPU.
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

                counts["cpu"] += 1

            output[token_idx:token_idx + 1] += weight * result

    return output


# Install the same executor in both layers.
for layer_id, mlp in blocks:
    mlp.experts.cache_layer_id = layer_id
    mlp.experts.forward = types.MethodType(
        hybrid_forward, mlp.experts
    )

# Repeat the same input three times.
with torch.inference_mode():
    for _ in range(3):
        hybrid_logits = model(
            input_ids=input_ids,
            use_cache=False,
        ).logits.float()

for hook in hooks:
    hook.remove()

relative_error = (
    (reference_logits - hybrid_logits).abs().mean()
    / reference_logits.abs().mean().clamp_min(1e-8)
).item()

print("Offloaded layers:", [i for i, _ in blocks])
print(
    "VRAM freed by offload (GiB):",
    round((before - after) / 1024**3, 3),
)
print("Top-ranked experts (layer, expert):", counts["top1"])
print("Shared GPU cache keys:", list(cache.entries))
print("Shared capacity:", cache.capacity)
print("Cache hits:", cache.hits)
print("Cache misses:", cache.misses)
print("Evictions:", cache.evictions)
print("Hybrid forwards:", counts["forward"])
print("GPU expert executions:", counts["gpu"])
print("CPU expert executions:", counts["cpu"])
print("Relative mean logit error:", relative_error)
print(
    "Reference next-token ID:",
    reference_logits[0, -1].argmax().item(),
)
print(
    "Hybrid next-token ID:",
    hybrid_logits[0, -1].argmax().item(),
)

# Verify device placement
assert all(
    mlp.experts.gate_up_proj.device.type == "cpu"
    for _, mlp in blocks
)
assert all(
    mlp.gate.weight.device.type == "cuda"
    for _, mlp in blocks
)

# Verify execution counts
assert counts["forward"] == 48
assert counts["gpu"] == 48
assert counts["cpu"] == 336

# Verify cache behavior
assert cache.hits + cache.misses == 48
assert cache.evictions == cache.misses - cache.capacity
assert len(cache.entries) == 4

# Verify every MoE layer executed
assert {
    layer_id for layer_id, expert_id in counts["top1"]
} == set(range(model.config.num_hidden_layers))

# Verify output correctness
assert torch.isfinite(hybrid_logits).all()
assert relative_error < 0.1

print("Step 6F all-layer shared cache test PASSED")