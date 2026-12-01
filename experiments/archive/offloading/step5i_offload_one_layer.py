"""Step 5I-A: Verify that OLMoE's first layer experts actually leave VRAM.

Do not run model.generate() after this change: the model is now split
across devices and needs a custom expert execution path first.
"""

import gc
import torch
from transformers import AutoModelForCausalLM

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map=0,
    local_files_only=True,
)
model.eval()

mlp = model.model.layers[0].mlp
experts = mlp.experts

# Measure actual live GPU allocations rather than cached allocator reservations.
torch.cuda.synchronize()
before = torch.cuda.memory_allocated(0)

# Size of the first layer's routed expert weights.
expert_weight_bytes = sum(
    param.numel() * param.element_size()
    for param in experts.parameters()
)

print("Before offload:")
print("  Router device:", next(mlp.gate.parameters()).device)
print("  Expert device:", next(experts.parameters()).device)
print("  GPU allocated (GiB):", round(before / 1024**3, 3))
print("  Routed expert weights (GiB):", round(expert_weight_bytes / 1024**3, 3))

# This MOVES the entire first layer's expert parameters to system RAM.
# The router and all other transformer components stay on the GPU.
experts.to("cpu")
gc.collect()
torch.cuda.synchronize()
after = torch.cuda.memory_allocated(0)

print("\nAfter offload:")
print("  Router device:", next(mlp.gate.parameters()).device)
print("  Expert device:", next(experts.parameters()).device)
print("  GPU allocated (GiB):", round(after / 1024**3, 3))
print("  GPU allocation reduction (GiB):", round((before - after) / 1024**3, 3))

assert all(p.device.type == "cpu" for p in experts.parameters())
assert all(p.device.type == "cuda" for p in mlp.gate.parameters())
assert after < before, "GPU allocations did not decrease after offloading"

print("\nStep 5I-A real expert offload test PASSED")
