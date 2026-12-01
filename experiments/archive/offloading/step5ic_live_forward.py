"""Step 5I-C: one-token end-to-end OLMoE forward with first-layer experts on CPU.

Demonstration only: all other model experts remain on GPU. No persistent cache yet.
"""
import types

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"

torch.manual_seed(42)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map=0,
    local_files_only=True,
).eval()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)

# Keep the test to ONE input token. Multiple tokens can be very slow
# with this deliberately unoptimized Python loop.
input_ids = tokenizer("Hello", add_special_tokens=False, return_tensors="pt") ["input_ids"][:, -1:].to("cuda")

with torch.inference_mode():
    reference_logits = model(input_ids=input_ids, use_cache=False).logits.detach().clone()

experts = model.model.layers[0].mlp.experts
before = torch.cuda.memory_allocated()
experts.to("cpu")
torch.cuda.empty_cache()
after = torch.cuda.memory_allocated()

calls = {"gpu": 0, "cpu": 0}


def hybrid_forward(self, hidden_states, top_k_index, top_k_weights):
    """Substitute only one layer's expert implementation; do not modify routing."""
    assert hidden_states.ndim == 2
    output = torch.zeros_like(hidden_states)
    cpu_inputs = hidden_states.float().cpu()

    for token_idx in range(hidden_states.shape[0]):
        x_gpu = hidden_states[token_idx : token_idx + 1]
        x_cpu = cpu_inputs[token_idx : token_idx + 1]

        for rank in range(top_k_index.shape[1]):
            expert_id = int(top_k_index[token_idx, rank].item())
            weight = top_k_weights[token_idx, rank]

            if rank == 0:
                # On-demand weight transfer. CPU master tensors stay on CPU.
                gate_up = self.gate_up_proj[expert_id].to("cuda")
                down = self.down_proj[expert_id].to("cuda")
                gate, up = F.linear(x_gpu, gate_up).chunk(2, dim=-1)
                result = F.linear(F.silu(gate) * up, down)
                calls["gpu"] += 1
            else:
                gate_up = self.gate_up_proj[expert_id].float()
                down = self.down_proj[expert_id].float()
                gate, up = F.linear(x_cpu, gate_up).chunk(2, dim=-1)
                result = F.linear(F.silu(gate) * up, down)
                result = result.to(device="cuda", dtype=hidden_states.dtype)
                calls["cpu"] += 1

            output[token_idx : token_idx + 1] += weight * result
    return output


experts.forward = types.MethodType(hybrid_forward, experts)

with torch.inference_mode():
    hybrid_logits = model(input_ids=input_ids, use_cache=False).logits

abs_diff = (reference_logits.float() - hybrid_logits.float()).abs()
relative_mean_error = (
    abs_diff.mean() / reference_logits.float().abs().mean().clamp_min(1e-8)
).item()
reference_token = int(reference_logits[0, -1].argmax().item())
hybrid_token = int(hybrid_logits[0, -1].argmax().item())

print("Layer-0 expert weights device:", experts.gate_up_proj.device)
print("VRAM freed from layer-0 offload (GiB):", round((before-after) / 1024**3, 3))
print("Expert executions on GPU:", calls["gpu"])
print("Expert executions on CPU:", calls["cpu"])
print("Output logits shape:", tuple(hybrid_logits.shape))
print("Maximum logit difference:", abs_diff.max().item())
print("Relative mean logit error:", relative_mean_error)
print("Reference next-token ID:", reference_token)
print("Hybrid next-token ID:", hybrid_token)

assert experts.gate_up_proj.device.type == "cpu"
assert calls == {"gpu": 1, "cpu": 7}, calls
assert relative_mean_error < 0.02, relative_mean_error
print("Step 5I-C live forward test PASSED")
