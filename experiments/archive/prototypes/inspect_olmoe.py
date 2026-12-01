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

# Inspect the first transformer layer
layer = model.model.layers[0]

print("Model class:", type(model).__name__)
print("Layer class:", type(layer).__name__)

print("\nLayer components:")
for name, module in layer.named_children():
    print(f"  {name}: {type(module).__name__}")

print("\nMoE-related components:")
for name, module in layer.named_modules():
    if name and any(
        term in name.lower()
        for term in ["mlp", "gate", "expert"]
    ):
        if name.count(".") <= 2:
            print(f"  {name}: {type(module).__name__}")

print("\nMoE-related parameters (first 20):")
params = [
    (name, param)
    for name, param in layer.named_parameters()
    if any(term in name.lower()
           for term in ["mlp", "gate", "expert"])
]

for name, param in params[:20]:
    print(f"  {name}: {tuple(param.shape)} [{param.device}]")

print("\nTotal matching parameter tensors:", len(params))
print("\nStep 5D inspection complete")