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


class MoELayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(8, 4)
        self.experts = nn.ModuleList(
            [Expert() for _ in range(4)]
        )

    def forward(self, x):
        probs = torch.softmax(self.router(x), dim=-1)
        scores, ids = torch.topk(probs, k=2, dim=-1)
        scores = scores / scores.sum(dim=-1, keepdim=True)

        output = torch.zeros_like(x)

        for i in range(2):
            expert_id = ids[0, i].item()
            output = output + scores[0, i] * self.experts[expert_id](x)

        return output, probs, ids


# Five sequential MoE layers
layers = nn.ModuleList(
    [MoELayer() for _ in range(5)]
).to("cuda")

x = torch.randn(1, 8, device="cuda")
expert_maps = []

for layer_id, layer in enumerate(layers):
    output, probs, ids = layer(x)

    # Record the full routing distribution
    expert_maps.append(probs.detach().cpu())

    # Residual connection
    x = x + output

    print(f"Layer {layer_id}: selected {ids.tolist()}")

# One routing distribution per layer
expert_map = torch.cat(expert_maps, dim=0)

print("Expert map shape:", expert_map.shape)
print("Final output shape:", x.shape)

assert expert_map.shape == (5, 4)
assert torch.allclose(expert_map.sum(dim=1), torch.ones(5))
assert x.shape == (1, 8)
assert torch.isfinite(x).all()

print("Multi-layer MoE test PASSED")