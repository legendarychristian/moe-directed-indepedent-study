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


class ExpertCache:
    def __init__(self, cpu_experts, capacity=2):
        self.cpu_experts = cpu_experts
        self.capacity = capacity
        self.cached = {}
        self.order = []

        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, expert_id):
        if expert_id in self.cached:
            self.hits += 1
            print(f"HIT: Expert {expert_id}")
            return self.cached[expert_id]

        self.misses += 1

        if len(self.cached) == self.capacity:
            evicted_id = self.order.pop(0)
            del self.cached[evicted_id]
            self.evictions += 1
            print(f"EVICT: Expert {evicted_id}")

        # Copy weights from CPU RAM into GPU VRAM
        gpu_expert = copy.deepcopy(
            self.cpu_experts[expert_id]
        ).to("cuda")

        self.cached[expert_id] = gpu_expert
        self.order.append(expert_id)

        print(f"MISS: Loaded expert {expert_id}")
        return gpu_expert


# Four CPU-resident experts
experts = nn.ModuleList([Expert() for _ in range(4)])
cache = ExpertCache(experts, capacity=2)

x_cpu = torch.randn(1, 8)
x_gpu = x_cpu.to("cuda")

# Deliberately repeat some expert requests
requests = [0, 1, 0, 2, 2, 0]

with torch.no_grad():
    for expert_id in requests:
        gpu_expert = cache.get(expert_id)

        gpu_output = gpu_expert(x_gpu)
        cpu_output = experts[expert_id](x_cpu)

        assert torch.allclose(
            gpu_output.cpu(), cpu_output,
            atol=1e-5, rtol=1e-5
        )
        assert len(cache.cached) <= cache.capacity

        print("Cached experts:", cache.order)
        print()

print("Hits:", cache.hits)
print("Misses:", cache.misses)
print("Evictions:", cache.evictions)

assert cache.hits == 2
assert cache.misses == 4
assert cache.evictions == 2

print("Expert cache test PASSED")