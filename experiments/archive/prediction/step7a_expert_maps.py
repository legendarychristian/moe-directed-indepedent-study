
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"
torch.manual_seed(42)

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

num_layers = model.config.num_hidden_layers
num_experts = model.config.num_experts

# Store one 64-probability vector per layer and decode step.
maps = [[] for _ in range(num_layers)]


def make_router_hook(layer_id):
    def hook(module, args, output):
        logits, _, _ = output

        # Capture the complete probability distribution.
        probabilities = torch.softmax(
            logits.float(), dim=-1
        )

        assert probabilities.shape == (1, num_experts)

        maps[layer_id].append(
            probabilities[0].detach().cpu()
        )

    return hook


hooks = []

for layer_id, layer in enumerate(model.model.layers):
    hook = layer.mlp.gate.register_forward_hook(
        make_router_hook(layer_id)
    )
    hooks.append(hook)


# One-token input keeps each decode step easy to inspect.
input_ids = tokenizer(
    "Hello",
    add_special_tokens=False,
    return_tensors="pt",
)["input_ids"][:, -1:].to("cuda")

with torch.inference_mode():
    generated_ids = model.generate(
        input_ids=input_ids,
        max_new_tokens=5,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )

for hook in hooks:
    hook.remove()


# Assemble maps into [steps, layers, experts].
num_steps = len(maps[0])

assert all(
    len(layer_maps) == num_steps
    for layer_maps in maps
)

expert_maps = torch.stack(
    [
        torch.stack(layer_maps, dim=0)
        for layer_maps in maps
    ],
    dim=1,
)

# Verify the probabilities sum to one.
probability_sums = expert_maps.sum(dim=-1)

assert torch.allclose(
    probability_sums,
    torch.ones_like(probability_sums),
    atol=1e-5,
)

assert expert_maps.shape == (
    num_steps, num_layers, num_experts
)

# Save maps for future prediction experiments.
torch.save(
    {
        "model_id": MODEL_ID,
        "expert_maps": expert_maps,
        "input_ids": input_ids.cpu(),
        "generated_ids": generated_ids.cpu(),
    },
    "step7a_expert_maps.pt",
)

print("Decoding steps:", num_steps)
print("Expert map shape:", tuple(expert_maps.shape))
print(
    "Layer 0 preferred experts:",
    expert_maps[:, 0].argmax(dim=-1).tolist(),
)
print(
    "Layer 15 preferred experts:",
    expert_maps[:, 15].argmax(dim=-1).tolist(),
)
print(
    "Maximum probability-sum error:",
    (probability_sums - 1).abs().max().item(),
)
print("Saved maps to: step7a_expert_maps.pt")
print("Step 7A expert-map capture PASSED")
