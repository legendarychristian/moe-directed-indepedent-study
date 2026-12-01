import copy
import torch
import torch.nn as nn

torch.manual_seed(42)
DEVICE = "cuda"


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8)
        )

    def forward(self, x):
        return self.network(x)


class MoELayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(8, 4).to(DEVICE)
        self.experts = nn.ModuleList([Expert() for _ in range(4)])


class MRSCache:
    def __init__(self, layers, capacity=5, alpha=0.5):
        self.layers = layers
        self.capacity = capacity
        self.alpha = alpha
        self.cached = {}       # (layer_id, expert_id) -> GPU expert
        self.priority = {}     # (layer_id, expert_id) -> MRS score
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def update_scores(self, layer_id, router_probs):
        scores = router_probs.detach().cpu().flatten()
        # For 4 experts and top-2 routing, top-p=2*k=4.
        filtered = torch.zeros_like(scores)
        top_ids = torch.topk(scores, k=min(4, len(scores))).indices
        filtered[top_ids] = scores[top_ids]

        for expert_id, score in enumerate(filtered.tolist()):
            key = (layer_id, expert_id)
            old = self.priority.get(key, 0.0)
            self.priority[key] = self.alpha * score + (1-self.alpha) * old

    def contains(self, layer_id, expert_id):
        return (layer_id, expert_id) in self.cached

    def get(self, layer_id, expert_id):
        key = (layer_id, expert_id)
        if key in self.cached:
            self.hits += 1
            return self.cached[key]

        self.misses += 1
        if len(self.cached) == self.capacity:
            victim = min(self.cached, key=lambda k: self.priority.get(k, 0))
            del self.cached[victim]
            self.evictions += 1

        expert = copy.deepcopy(self.layers[layer_id].experts[expert_id]).to(DEVICE)
        self.cached[key] = expert
        return expert


def run_model(layers, initial_x, cache=None):
    x = initial_x.clone()
    routing = []
    with torch.no_grad():
        for layer_id, layer in enumerate(layers):
            probs = torch.softmax(layer.router(x), dim=-1)
            weights, ids = torch.topk(probs, k=2, dim=-1)
            weights = weights / weights.sum(dim=-1, keepdim=True)
            chosen = ids[0].tolist()
            routing.append(chosen)

            if cache is not None:
                cache.update_scores(layer_id, probs)

            combined = torch.zeros_like(x)
            for rank, expert_id in enumerate(chosen):
                if cache is None:
                    # GPU-only correctness reference
                    expert = copy.deepcopy(layer.experts[expert_id]).to(DEVICE)
                    result = expert(x)
                elif rank == 0 or cache.contains(layer_id, expert_id):
                    # First-choice expert goes to GPU; reuse other cached experts.
                    result = cache.get(layer_id, expert_id)(x)
                else:
                    # Uncached second-choice expert executes on CPU.
                    result = layer.experts[expert_id](x.to('cpu')).to(DEVICE)

                combined += weights[0, rank] * result
            x = x + combined
    return x, routing


layers = nn.ModuleList([MoELayer() for _ in range(5)])
x = torch.randn(1, 8, device=DEVICE)
reference, reference_routes = run_model(layers, x)

cache = MRSCache(layers, capacity=5)
for pass_id in (1, 2):
    output, routes = run_model(layers, x, cache)
    assert routes == reference_routes
    assert torch.allclose(output, reference, atol=1e-5, rtol=1e-5)
    assert len(cache.cached) <= cache.capacity
    print(f'Pass {pass_id}: hits={cache.hits}, misses={cache.misses}, evictions={cache.evictions}')

assert cache.misses == 5
assert cache.hits == 5
assert cache.evictions == 0
assert len(cache.cached) == 5
assert len({layer_id for layer_id, _ in cache.cached}) == 5

# A smaller GPU cache must evict experts while preserving output correctness.
small_cache = MRSCache(layers, capacity=2)
small_output, _ = run_model(layers, x, small_cache)
assert torch.allclose(small_output, reference, atol=1e-5, rtol=1e-5)
assert len(small_cache.cached) <= 2
assert small_cache.evictions > 0
print('Capacity-2 evictions:', small_cache.evictions)
print('Multi-layer MRS cache test PASSED')
