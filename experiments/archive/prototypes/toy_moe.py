import torch
import torch.nn as nn

torch.manual_seed(42)

device = "cuda"

# Define one expert
class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 8)
        )

    def forward(self, x):
        return self.network(x)


# Create router and four experts
router = nn.Linear(8, 4).to(device)
experts = nn.ModuleList(
    [Expert() for _ in range(4)]
).to(device)

# One input token
x = torch.randn(1, 8, device=device)

# Step 1: Route the input
probs = torch.softmax(router(x), dim=-1)
scores, ids = torch.topk(probs, k=2, dim=-1)

# Normalize selected expert weights
scores = scores / scores.sum(dim=-1, keepdim=True)

# Step 2: Execute selected experts
output = torch.zeros_like(x)

for i in range(2):
    expert_id = ids[0, i].item()
    weight = scores[0, i]

    expert_output = experts[expert_id](x)

    output += weight * expert_output

    print(f"Executed expert {expert_id}")

# Step 3: Verify the result
print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Selected weights:", scores.tolist())

assert output.shape == x.shape
assert torch.isfinite(output).all()
assert torch.allclose(scores.sum(dim=-1),
                      torch.ones(1, device=device))

print("MoE test PASSED")