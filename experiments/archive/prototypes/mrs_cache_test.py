import copy
import torch
import torch.nn as nn

torch.manual_seed(42)


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
        )

    def forward(self, x):
        return self.network(x)


class MRSCache:
    def __init__(self, cpu_experts, capacity=2, alpha=0.5):
        self.cpu_experts = cpu_experts
        self.capacity = capacity
        self.alpha = alpha

        self.cached = {}
        self.priority = torch.zeros(len(cpu_experts))

        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def update_scores(self, router_probs):
        # Keep scores for all experts, including uncached ones
        scores = router_probs.detach().cpu().flatten()

        # Our toy model has 4 experts and top-2 routing.
        # HybriMoE typically retains the top 2*k scores.
        top_p = min(4, len(scores))
        _, ids = torch.topk(scores, top_p)

        filtered = torch.zeros_like(scores)
        filtered[ids] = scores[ids]

        # Exponential moving average
        self.priority = (
            self.alpha * filtered
            + (1 - self.alpha) * self.priority
        )

    def get(self, expert_id):
        if expert_id in self.cached:
            self.hits += 1
            print(f"HIT: Expert {expert_id}")
            return self.cached[expert_id]

        self.misses += 1

        if len(self.cached) == self.capacity:
            # Evict the cached expert with lowest MRS priority
            victim = min(
                self.cached,
                key=lambda i: self.priority[i].item()
            )

            del self.cached[victim]
            self.evictions += 1
            print(f"EVICT: Expert {victim}")

        gpu_expert = copy.deepcopy(
            self.cpu_experts[expert_id]
        ).to("cuda")

        self.cached[expert_id] = gpu_expert

        print(f"MISS: Loaded expert {expert_id}")
        return gpu_expert


experts = nn.ModuleList([Expert() for _ in range(4)])
cache = MRSCache(experts, capacity=2)

x_cpu = torch.randn(1, 8)
x_gpu = x_cpu.to("cuda")

with torch.no_grad():
    # Fill the GPU cache
    cache.get(0)
    cache.get(1)

    # Simulate scores observed during a completed iteration
    router_probs = torch.tensor([0.70, 0.10, 0.15, 0.05])
    cache.update_scores(router_probs)

    print("MRS priorities:", cache.priority.tolist())

    # Cache is full. MRS should evict Expert 1.
    cache.get(2)

    # Expert 0 should still be cached
    gpu_expert = cache.get(0)

    # Check real GPU computation against CPU computation
    gpu_output = gpu_expert(x_gpu)
    cpu_output = experts[0](x_cpu)

    assert torch.allclose(
        gpu_output.cpu(), cpu_output,
        atol=1e-5, rtol=1e-5
    )

print("Cached experts:", sorted(cache.cached))
print("Hits:", cache.hits)
print("Misses:", cache.misses)
print("Evictions:", cache.evictions)

assert set(cache.cached) == {0, 2}
assert cache.hits == 1
assert cache.misses == 3
assert cache.evictions == 1

print("MRS cache test PASSED")