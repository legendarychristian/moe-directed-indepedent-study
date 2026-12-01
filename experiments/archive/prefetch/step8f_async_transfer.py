
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"
EXPERT_ID = 59

torch.manual_seed(42)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map=0,
    local_files_only=True,
).eval()

experts = model.model.layers[4].mlp.experts

x = torch.randn(
    1, 2048,
    device="cuda",
    dtype=torch.bfloat16,
)

indices = torch.tensor(
    [[EXPERT_ID]],
    device="cuda",
)

weights = torch.ones(
    1, 1,
    device="cuda",
    dtype=torch.bfloat16,
)

# Reference: native GPU execution.
with torch.inference_mode():
    reference = experts(x, indices, weights)

# Move master expert weights into CPU RAM.
before = torch.cuda.memory_allocated()
experts.to("cpu")
after = torch.cuda.memory_allocated()

assert experts.gate_up_proj.device.type == "cpu"

# Copy only Expert 59 into pinned CPU memory.
# This staging step is synchronous.
pinned_gate = (
    experts.gate_up_proj[EXPERT_ID]
    .detach()
    .contiguous()
    .pin_memory()
)

pinned_down = (
    experts.down_proj[EXPERT_ID]
    .detach()
    .contiguous()
    .pin_memory()
)

assert pinned_gate.is_pinned()
assert pinned_down.is_pinned()

# Dedicated stream for CPU-to-GPU transfers.
copy_stream = torch.cuda.Stream()

# CUDA events track work on the transfer stream.
copy_start = torch.cuda.Event(enable_timing=True)
copy_ready = torch.cuda.Event(enable_timing=True)

with torch.inference_mode():

    # Schedule asynchronous transfers.
    with torch.cuda.stream(copy_stream):
        copy_start.record()

        gate_gpu = pinned_gate.to(
            "cuda",
            non_blocking=True,
        )

        down_gpu = pinned_down.to(
            "cuda",
            non_blocking=True,
        )

        copy_ready.record()

    # The compute stream waits for the transferred
    # weights to become available.
    torch.cuda.current_stream().wait_event(copy_ready)

    # Execute the transferred expert on GPU.
    gate, up = F.linear(
        x, gate_gpu
    ).chunk(2, dim=-1)

    hidden = F.silu(gate) * up
    output = F.linear(hidden, down_gpu)

    # Wait before inspecting results and timing.
    torch.cuda.synchronize()

    max_diff = (
        output.float() - reference.float()
    ).abs().max().item()

    matches = torch.allclose(
        output.float(),
        reference.float(),
        atol=1e-3,
        rtol=1e-2,
    )

    transfer_ms = copy_start.elapsed_time(copy_ready)

transfer_bytes = (
    pinned_gate.numel() * pinned_gate.element_size()
    + pinned_down.numel() * pinned_down.element_size()
)

print("Expert ID:", EXPERT_ID)
print("CPU master device:", experts.gate_up_proj.device)
print("Pinned gate weights:", pinned_gate.is_pinned())
print("Pinned down weights:", pinned_down.is_pinned())
print("GPU transferred weights:", gate_gpu.device)

print(
    "VRAM freed by offload (GiB):",
    round((before - after) / 1024**3, 3),
)

print(
    "Expert transfer size (MiB):",
    round(transfer_bytes / 1024**2, 2),
)

print(
    "CUDA copy-stream time (ms):",
    round(transfer_ms, 3),
)

print("Maximum output difference:", max_diff)
print("Matches native expert:", matches)

assert experts.gate_up_proj.device.type == "cpu"
assert gate_gpu.device.type == "cuda"
assert down_gpu.device.type == "cuda"
assert matches

print("Step 8F async transfer test PASSED")
