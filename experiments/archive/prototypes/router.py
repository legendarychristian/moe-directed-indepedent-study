import torch
import torch.nn as nn

torch.manual_seed(42)

# Four experts, each receiving an 8-dimensional input
router = nn.Linear(8, 4).to("cuda")

# One token's hidden representation
x = torch.randn(1, 8, device="cuda")

# Probability of selecting each expert
logits = router(x)
probs = torch.softmax(logits, dim=-1)

# Select the two highest-scoring experts
scores, expert_ids = torch.topk(probs, k=2, dim=-1)

print("Expert probabilities:", probs.tolist())
print("Selected expert IDs:", expert_ids.tolist())
print("Selected scores:", scores.tolist())

assert torch.allclose(probs.sum(dim=-1), torch.ones(1, device="cuda"))
assert expert_ids.shape == (1, 2)

print("Router test PASSED")