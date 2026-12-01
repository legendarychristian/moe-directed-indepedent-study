"""Step 5I-B: Run real CPU-resident OLMoE experts in a mixed CPU/GPU top-8 path.

This is a single-layer correctness test. It is not full-model hybrid inference.
"""
import gc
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

mlp = model.model.layers[0].mlp
experts = mlp.experts
x_gpu = torch.randn(1, 2048, device="cuda", dtype=torch.bfloat16)

with torch.inference_mode():
    # Record the real routing decisions and a correct reference BEFORE offloading.
    logits, scores, ids = mlp.gate(x_gpu)
    native_output = experts(x_gpu, ids, scores)

    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()

    # Move all 64 experts in Layer 0 out of VRAM, but leave its router on GPU.
    experts.to("cpu")
    gc.collect()
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated()

    assert all(p.device.type == "cpu" for p in experts.parameters())
    assert all(p.device.type == "cuda" for p in mlp.gate.parameters())

    print("Selected experts:", ids.tolist())
    print("Expert weights after offload:", next(experts.parameters()).device)
    print("Router device:", next(mlp.gate.parameters()).device)
    print("VRAM freed (GiB):", round((before - after) / 1024**3, 3))

    # All selected experts begin in system RAM.
    # Execute rank 0 on GPU by copying *only that expert's weights* on demand.
    # Execute ranks 1..7 on CPU using FP32; return activations to GPU.
    x_cpu = x_gpu.float().cpu()
    hybrid_output = torch.zeros_like(x_gpu)

    for rank in range(ids.shape[1]):
        expert_id = int(ids[0, rank].item())
        weight = scores[0, rank]
        gate_up_cpu = experts.gate_up_proj[expert_id]
        down_cpu = experts.down_proj[expert_id]

        if rank == 0:
            gate_up = gate_up_cpu.to("cuda")
            down = down_cpu.to("cuda")
            gate, up = F.linear(x_gpu, gate_up).chunk(2, dim=-1)
            result = F.linear(F.silu(gate) * up, down)
            print(f"Expert {expert_id}: transferred CPU -> GPU, then executed on GPU")
        else:
            gate_up = gate_up_cpu.float()
            down = down_cpu.float()
            gate, up = F.linear(x_cpu, gate_up).chunk(2, dim=-1)
            result_cpu = F.linear(F.silu(gate) * up, down)
            result = result_cpu.to(device="cuda", dtype=torch.bfloat16)
            print(f"Expert {expert_id}: executed on CPU")

        hybrid_output += weight * result

    diff = (native_output.float() - hybrid_output.float()).abs()
    mean_abs = native_output.float().abs().mean().clamp_min(1e-8)
    relative_mean_error = (diff.mean() / mean_abs).item()

    print("Native output shape:", tuple(native_output.shape))
    print("Hybrid output shape:", tuple(hybrid_output.shape))
    print("Maximum difference:", diff.max().item())
    print("Relative mean error:", relative_mean_error)
    print("Expert weights still on:", next(experts.parameters()).device)

    assert ids.shape == (1, 8)
    assert hybrid_output.shape == native_output.shape
    assert torch.isfinite(hybrid_output).all()
    assert relative_mean_error < 0.02, "Hybrid output differs too much from native"
    assert all(p.device.type == "cpu" for p in experts.parameters())

print("Step 5I-B offloaded hybrid test PASSED")
