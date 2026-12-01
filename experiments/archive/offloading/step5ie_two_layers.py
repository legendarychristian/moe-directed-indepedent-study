
"""Step 5I-D: Generate text with one offloaded OLMoE layer."""

import types
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"
MAX_NEW_TOKENS = 5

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

# Use one input token to keep the test small.
input_ids = tokenizer(
    "Hello",
    add_special_tokens=False,
    return_tensors="pt",
)["input_ids"][:, -1:].to("cuda")

assert input_ids.shape == (1, 1)

generation_args = dict(
    input_ids=input_ids,
    max_new_tokens=MAX_NEW_TOKENS,
    do_sample=False,
    use_cache=True,
    pad_token_id=tokenizer.eos_token_id,
)

# First: run the original GPU-only model.
with torch.inference_mode():
    reference_ids = model.generate(**generation_args)

# Select the expert blocks from the first two layers
expert_blocks = [
    model.model.layers[i].mlp.experts
    for i in range(2)
]

before = torch.cuda.memory_allocated()

for experts in expert_blocks:
    experts.to("cpu")
torch.cuda.empty_cache()

after = torch.cuda.memory_allocated()

calls = {"gpu": 0, "cpu": 0, "forward": 0}


def hybrid_forward(self, hidden_states, top_k_index, top_k_weights):
    """Run the highest-ranked expert on GPU and the others on CPU."""

    assert hidden_states.ndim == 2

    output = torch.zeros_like(hidden_states)
    cpu_inputs = hidden_states.float().cpu()

    calls["forward"] += 1

    for token_idx in range(hidden_states.shape[0]):
        x_gpu = hidden_states[token_idx:token_idx + 1]
        x_cpu = cpu_inputs[token_idx:token_idx + 1]

        for rank in range(top_k_index.shape[1]):
            expert_id = int(top_k_index[token_idx, rank].item())
            weight = top_k_weights[token_idx, rank]

            if rank == 0:
                # Temporarily transfer expert weights to GPU.
                gate_up = self.gate_up_proj[expert_id].to("cuda")
                down = self.down_proj[expert_id].to("cuda")

                gate, up = F.linear(x_gpu, gate_up).chunk(2, dim=-1)
                result = F.linear(F.silu(gate) * up, down)

                calls["gpu"] += 1

            else:
                # Execute the expert using CPU-resident weights.
                gate_up = self.gate_up_proj[expert_id].float()
                down = self.down_proj[expert_id].float()

                gate, up = F.linear(x_cpu, gate_up).chunk(2, dim=-1)
                result = F.linear(F.silu(gate) * up, down)

                result = result.to(
                    device="cuda",
                    dtype=hidden_states.dtype,
                )

                calls["cpu"] += 1

            output[token_idx:token_idx + 1] += weight * result

    return output


for experts in expert_blocks:
    experts.forward = types.MethodType(
        hybrid_forward, experts
    )

# Generate using our hybrid model.
with torch.inference_mode():
    hybrid_ids = model.generate(**generation_args)

reference_new = reference_ids[0, input_ids.shape[-1]:].tolist()
hybrid_new = hybrid_ids[0, input_ids.shape[-1]:].tolist()

for i, experts in enumerate(expert_blocks):
    print(f"Layer {i} expert weights:", experts.gate_up_proj.device)

print("Router device:", model.model.layers[0].mlp.gate.weight.device)

print(
    "GPU memory freed (GiB):",
    round((before - after) / 1024**3, 3),
)

print("Hybrid forward calls:", calls["forward"])
print("GPU expert executions:", calls["gpu"])
print("CPU expert executions:", calls["cpu"])

print("Reference generated IDs:", reference_new)
print("Hybrid generated IDs:", hybrid_new)

print(
    "Reference text:",
    repr(tokenizer.decode(reference_new, skip_special_tokens=True)),
)

print(
    "Hybrid text:",
    repr(tokenizer.decode(hybrid_new, skip_special_tokens=True)),
)

print("Generated IDs identical:", reference_new == hybrid_new)

assert all(
    experts.gate_up_proj.device.type == "cpu"
    for experts in expert_blocks
)

assert model.model.layers[0].mlp.gate.weight.device.type == "cuda"
assert len(hybrid_new) > 0
assert calls["forward"] > 0
assert calls["gpu"] > 0
assert calls["cpu"] == 7 * calls["gpu"]

print("Step 5I-D short hybrid generation test PASSED")
