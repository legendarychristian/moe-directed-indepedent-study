import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"

torch.manual_seed(42)
torch.set_float32_matmul_precision("highest")

# Load our existing pretrained model
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map=0,
    local_files_only=True,
)

model.eval()

# Access Expert 0 in the first MoE layer
experts = model.model.layers[0].mlp.experts
expert_id = 0

# Extract this expert's pretrained weights
gate_up_gpu = (
    experts.gate_up_proj[expert_id]
    .detach()
    .float()
    .contiguous()
)

down_gpu = (
    experts.down_proj[expert_id]
    .detach()
    .float()
    .contiguous()
)

# The same expert computation used by OLMoE
def run_expert(x, gate_up, down):
    gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
    hidden = F.silu(gate) * up
    return F.linear(hidden, down)


# One test input
x_gpu = torch.randn(1, 2048, device="cuda")

with torch.inference_mode():
    # Execute the expert on GPU
    gpu_output = run_expert(x_gpu, gate_up_gpu, down_gpu)

    # Copy only this expert's weights to CPU
    gate_up_cpu = gate_up_gpu.cpu()
    down_cpu = down_gpu.cpu()

    # Execute the same expert on CPU
    cpu_output = run_expert(
        x_gpu.cpu(),
        gate_up_cpu,
        down_cpu,
    )

    # Compare the outputs
    difference = (
        gpu_output.cpu() - cpu_output
    ).abs().max().item()

    matches = torch.allclose(
        gpu_output.cpu(),
        cpu_output,
        atol=1e-4,
        rtol=1e-4,
    )

print("Expert ID:", expert_id)
print("GPU output device:", gpu_output.device)
print("CPU output device:", cpu_output.device)
print("Output shape:", gpu_output.shape)
print("Maximum difference:", difference)
print("Outputs match:", matches)

assert matches
print("Pretrained expert CPU-GPU test PASSED")