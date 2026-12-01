
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"
torch.manual_seed(42)


class RealExpertCache:
    def __init__(self, capacity=2, alpha=0.5):
        self.capacity = capacity
        self.alpha = alpha

        # (layer_id, expert_id) -> GPU weights
        self.entries = {}
        self.priorities = {}

        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def update_mrs(self, layer_id, probabilities, keep_top=16):
        # Simplified MRS: retain top-16 router scores,
        # then update priorities using an EMA.
        p = probabilities.detach().float().cpu()

        indices = torch.topk(p, keep_top).indices
        top_scores = torch.zeros_like(p)
        top_scores[indices] = p[indices]

        for expert_id, score in enumerate(top_scores.tolist()):
            key = (layer_id, expert_id)
            old = self.priorities.get(key, 0.0)

            self.priorities[key] = (
                self.alpha * score
                + (1 - self.alpha) * old
            )

    def get(self, layer_id, expert_id, cpu_experts):
        key = (layer_id, expert_id)

        # Reuse weights already in GPU memory.
        if key in self.entries:
            self.hits += 1
            return self.entries[key]

        self.misses += 1

        # Evict the cached expert with lowest MRS score.
        if len(self.entries) == self.capacity:
            victim = min(
                self.entries,
                key=lambda k: self.priorities.get(k, 0.0),
            )

            del self.entries[victim]
            self.evictions += 1
            print("Evicted expert:", victim)

        # Load real pretrained weights from CPU to GPU.
        gpu_weights = (
            cpu_experts.gate_up_proj[expert_id]
                .detach().to("cuda"),
            cpu_experts.down_proj[expert_id]
                .detach().to("cuda"),
        )

        self.entries[key] = gpu_weights
        return gpu_weights


# Load the pretrained model.
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map=0,
    local_files_only=True,
).eval()

mlp = model.model.layers[0].mlp
experts = mlp.experts

x = torch.randn(
    1, 2048,
    device="cuda",
    dtype=torch.bfloat16,
)

with torch.inference_mode():
    # Use OLMoE's actual routing decisions.
    logits, weights, selected_ids = mlp.gate(x)
    first, second, third = selected_ids[0, :3].tolist()

    # Save a native GPU reference before offloading.
    reference = experts(
        x,
        torch.tensor([[first]], device="cuda"),
        torch.ones(
            1, 1,
            device="cuda",
            dtype=torch.bfloat16,
        ),
    )

    # Move the entire expert block to CPU.
    experts.to("cpu")
    assert experts.gate_up_proj.device.type == "cpu"

    before_cache = torch.cuda.memory_allocated()

    cache = RealExpertCache(capacity=2)

    probabilities = torch.softmax(
        logits.float(), dim=-1
    )[0]

    cache.update_mrs(
        layer_id=0,
        probabilities=probabilities,
    )

    # Miss: load first expert.
    cache.get(0, first, experts)

    # Miss: load second expert.
    cache.get(0, second, experts)

    # Hit: reuse first expert without transferring.
    gate_up_first, _ = cache.get(0, first, experts)
    first_ptr = gate_up_first.data_ptr()
    del gate_up_first

    # Miss: cache full, so MRS must evict an expert.
    cache.get(0, third, experts)

    # Verify first expert was reused, not reloaded.
    assert cache.entries[(0, first)][0].data_ptr() == first_ptr

    # Compute using the cached pretrained weights.
    gate_up, down = cache.entries[(0, first)]

    gate, up = F.linear(
        x, gate_up
    ).chunk(2, dim=-1)

    cached_output = F.linear(
        F.silu(gate) * up,
        down,
    )

    difference = (
        cached_output.float() - reference.float()
    ).abs().max().item()

    allocated = (
        torch.cuda.memory_allocated() - before_cache
    ) / 1024**2

print("Selected top 3 experts:", [first, second, third])

print("MRS priorities:", {
    expert_id: round(cache.priorities[(0, expert_id)], 6)
    for expert_id in [first, second, third]
})

print("GPU cache keys:", list(cache.entries))
print("Cache capacity:", cache.capacity)
print("Hits:", cache.hits)
print("Misses:", cache.misses)
print("Evictions:", cache.evictions)

print(
    "Approx GPU allocation added (MiB):",
    round(allocated, 2),
)
print("Cached output max difference:", difference)
print("CPU master expert device:", experts.gate_up_proj.device)

assert len(cache.entries) == 2
assert (0, first) in cache.entries
assert (0, third) in cache.entries
assert (0, second) not in cache.entries

assert (cache.hits, cache.misses, cache.evictions) == (1, 3, 1)
assert difference < 0.01
assert experts.gate_up_proj.device.type == "cpu"

print("Step 6A real expert cache test PASSED")
