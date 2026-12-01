
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"
STEPS = 6

PROMPTS = [
    "Explain what a computer cache does in one sentence.",
    "What causes rainfall?",
    "Write a short poem about the ocean.",
    "Why do magnets attract iron?",
    "Describe a simple pasta recipe.",
    "How does a bicycle brake work?",
    "What is the difference between RAM and storage?",
    "Give me a fun fact about Saturn.",
]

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

# Reset before every prompt.
current_maps = [[] for _ in range(num_layers)]


def make_hook(layer_id):
    def hook(module, inputs, outputs):
        logits, _, _ = outputs

        # Prefill processes multiple tokens.
        # Record only the last token's routing distribution.
        # Later decoding steps process one token at a time.
        probabilities = torch.softmax(
            logits[-1].float(),
            dim=-1,
        )

        current_maps[layer_id].append(
            probabilities.detach().cpu()
        )

    return hook


hooks = [
    layer.mlp.gate.register_forward_hook(make_hook(i))
    for i, layer in enumerate(model.model.layers)
]

all_maps = []
all_generated_ids = []

with torch.inference_mode():
    for prompt_id, prompt in enumerate(PROMPTS):
        current_maps = [[] for _ in range(num_layers)]

        encoded = tokenizer(
            prompt,
            return_tensors="pt",
        ).to("cuda")

        output_ids = model.generate(
            **encoded,
            max_new_tokens=STEPS,
            min_new_tokens=STEPS,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )

        assert all(
            len(layer_maps) == STEPS
            for layer_maps in current_maps
        ), [len(v) for v in current_maps]

        # Shape: [steps, layers, experts]
        prompt_map = torch.stack(
            [
                torch.stack(layer_maps, dim=0)
                for layer_maps in current_maps
            ],
            dim=1,
        )

        assert prompt_map.shape == (
            STEPS, num_layers, num_experts
        )

        all_maps.append(prompt_map)

        new_ids = output_ids[
            0, encoded["input_ids"].shape[1]:
        ].cpu()

        all_generated_ids.append(new_ids)

        print(
            f"Prompt {prompt_id + 1}/{len(PROMPTS)}:",
            tuple(prompt_map.shape),
        )

for hook in hooks:
    hook.remove()

# Shape: [prompts, steps, layers, experts]
history = torch.stack(all_maps)

max_error = (
    history.sum(dim=-1) - 1
).abs().max().item()

assert history.shape == (
    len(PROMPTS), STEPS, num_layers, num_experts
)
assert max_error < 1e-5

torch.save(
    {
        "model_id": MODEL_ID,
        "prompts": PROMPTS,
        "generated_ids": torch.stack(all_generated_ids),
        "expert_maps": history,
    },
    "step7b_history.pt",
)

print("\nHistory shape:", tuple(history.shape))
print("Total routing maps:", len(PROMPTS) * STEPS)
print("Maximum probability-sum error:", max_error)
print("Saved to: step7b_history.pt")
print("Step 7B historical expert-map collection PASSED")
