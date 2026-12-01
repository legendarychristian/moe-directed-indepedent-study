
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
        indices = torch.topk(p, min(16, p.numel())).indices
        scores[indices] = p[indices]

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

        if len(self.entries) == self.capacity:
            victim = min(
                self.entries,
                key=lambda k: self.priorities.get(k, 0.0),
            )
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


# Load the pretrained model.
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

# Native GPU-only reference.
with torch.inference_mode():
    reference_logits = model(
        input_ids=input_ids,
        use_cache=False,
    ).logits.float()


# Offload Layer 0's master expert weights.
mlp = model.model.layers[0].mlp
experts = mlp.experts
experts.to("cpu")

cache = RealExpertCache(capacity=2)

counts = {
    "forward": 0,
    "gpu": 0,
    "cpu": 0,
    "top1": [],
}


# Capture actual router probabilities before expert execution.
def record_router(module, args, output):
    logits, _, _ = output
    probabilities = torch.softmax(logits.float(), dim=-1)
    cache.update_mrs(0, probabilities)


hook = mlp.gate.register_forward_hook(record_router)


def hybrid_forward(self, hidden_states, top_k_index, top_k_weights):
    output = torch.zeros_like(hidden_states)
    cpu_inputs = hidden_states.float().cpu()

    counts["forward"] += 1

    for token_idx in range(hidden_states.shape[0]):
        x_gpu = hidden_states[token_idx:token_idx + 1]
        x_cpu = cpu_inputs[token_idx:token_idx + 1]

        for rank in range(top_k_index.shape[1]):
            expert_id = int(top_k_index[token_idx, rank].item())
            weight = top_k_weights[token_idx, rank]

            if rank == 0:
                # Cached GPU execution.
                gate_up, down = cache.get(0, expert_id, self)

                gate, up = F.linear(
                    x_gpu, gate_up
                ).chunk(2, dim=-1)

                result = F.linear(F.silu(gate) * up, down)

                counts["gpu"] += 1
                counts["top1"].append(expert_id)

            else:
                # Uncached CPU execution.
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


# Replace the native expert executor.
experts.forward = types.MethodType(hybrid_forward, experts)

# Run the SAME input three times.
with torch.inference_mode():
    for _ in range(3):
        hybrid_logits = model(
            input_ids=input_ids,
            use_cache=False,
        ).logits.float()

hook.remove()

relative_error = (
    (reference_logits - hybrid_logits).abs().mean()
    / reference_logits.abs().mean().clamp_min(1e-8)
).item()

print("Expert master weight device:", experts.gate_up_proj.device)
print("Router device:", mlp.gate.weight.device)
print("Top-ranked expert per run:", counts["top1"])
print("Cache keys:", list(cache.entries))

print("Cache capacity:", cache.capacity)
print("Hits:", cache.hits)
print("Misses:", cache.misses)
print("Evictions:", cache.evictions)

print("GPU expert executions:", counts["gpu"])
print("CPU expert executions:", counts["cpu"])

print("Relative mean logit error:", relative_error)
print(
    "Reference next token:",
    reference_logits[0, -1].argmax().item(),
)
print(
    "Hybrid next token:",
    hybrid_logits[0, -1].argmax().item(),
)

assert experts.gate_up_proj.device.type == "cpu"
assert mlp.gate.weight.device.type == "cuda"

assert counts["forward"] == 3
assert counts["gpu"] == 3
assert counts["cpu"] == 21

assert cache.hits == 2
assert cache.misses == 1
assert cache.evictions == 0

assert len(cache.entries) <= cache.capacity
assert relative_error < 0.03

print("Step 6B live cached forward test PASSED")
