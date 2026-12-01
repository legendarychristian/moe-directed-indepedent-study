import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"

torch.manual_seed(42)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map=0,
    local_files_only=True,
)

model.eval()

# Expert collection from Layer 0
experts = model.model.layers[0].mlp.experts
expert_id = 0

# Both implementations receive the same input
x = torch.randn(
    1, 2048,
    device="cuda",
    dtype=torch.bfloat16,
)

# Route this test input only to Expert 0
indices = torch.tensor([[expert_id]], device="cuda")
weights = torch.ones(
    1, 1,
    device="cuda",
    dtype=torch.bfloat16,
)

with torch.inference_mode():
    # 1. Original Hugging Face implementation
    native_output = experts(x, indices, weights)

    # 2. Our expert implementation
    gate_up = experts.gate_up_proj[expert_id]
    down = experts.down_proj[expert_id]

    gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
    hidden = experts.act_fn(gate) * up
    custom_output = F.linear(hidden, down)

    # 3. Compare results
    max_diff = (
        native_output.float() - custom_output.float()
    ).abs().max().item()

    matches = torch.allclose(
        native_output.float(),
        custom_output.float(),
        atol=1e-3,
        rtol=1e-2,
    )

print("Native output shape:", native_output.shape)
print("Custom output shape:", custom_output.shape)
print("Maximum difference:", max_diff)
print("Outputs match:", matches)

assert matches
print("Native expert comparison PASSED")