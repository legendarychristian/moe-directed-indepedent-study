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

experts = model.model.layers[0].mlp.experts
expert_id = 0

x_gpu = torch.randn(
    1, 2048,
    device="cuda",
    dtype=torch.bfloat16,
)

indices = torch.tensor([[expert_id]], device="cuda")
weights = torch.ones(
    1, 1,
    device="cuda",
    dtype=torch.bfloat16,
)

# Create CPU-resident copies of the pretrained expert weights
gate_up_cpu = (
    experts.gate_up_proj[expert_id]
    .detach().float().cpu().contiguous()
)

down_cpu = (
    experts.down_proj[expert_id]
    .detach().float().cpu().contiguous()
)

with torch.inference_mode():
    # Original GPU implementation (BF16)
    gpu_output = experts(x_gpu, indices, weights)

    # Our CPU implementation (FP32)
    x_cpu = x_gpu.float().cpu()

    gate, up = F.linear(
        x_cpu, gate_up_cpu
    ).chunk(2, dim=-1)

    hidden = F.silu(gate) * up
    cpu_output = F.linear(hidden, down_cpu)

    # Convert CPU output back to GPU and BF16
    hybrid_output = cpu_output.to(
        device="cuda",
        dtype=torch.bfloat16,
    )

    # Compare numerical differences
    diff = (gpu_output.float() - hybrid_output.float()).abs()

    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    relative_mean_error = (
        mean_diff / gpu_output.float().abs().mean().clamp_min(1e-8).item()
    )

    print("GPU output device:", gpu_output.device)
    print("CPU output device:", cpu_output.device)
    print("Hybrid output device:", hybrid_output.device)
    print("Output shape:", hybrid_output.shape)
    print("Maximum difference:", max_diff)
    print("Mean difference:", mean_diff)
    print("Relative mean error:", relative_mean_error)

    assert hybrid_output.shape == gpu_output.shape
    assert torch.isfinite(hybrid_output).all()
    assert relative_mean_error < 0.02

print("CPU vs native GPU expert test PASSED")