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

# First MoE layer
mlp = model.model.layers[0].mlp
experts = mlp.experts

# One token representation
x = torch.randn(
    1, 2048,
    device="cuda",
    dtype=torch.bfloat16,
)

with torch.inference_mode():

    # Step 1: Let OLMoE select eight experts
    logits, scores, ids = mlp.gate(x)

    print("Selected experts:", ids.tolist())
    print("Routing weights:", scores.tolist())

    # Step 2: Native GPU-only execution
    native_output = experts(x, ids, scores)

    # Step 3: Our hybrid execution
    hybrid_output = torch.zeros_like(x)
    x_cpu = x.float().cpu()

    for rank in range(ids.shape[1]):
        expert_id = ids[0, rank].item()
        weight = scores[0, rank]

        if rank == 0:
            # Highest-ranked expert executes on GPU
            gate_up = experts.gate_up_proj[expert_id]
            down = experts.down_proj[expert_id]

            gate, up = F.linear(
                x, gate_up
            ).chunk(2, dim=-1)

            hidden = F.silu(gate) * up
            result = F.linear(hidden, down)

            print(f"Expert {expert_id}: GPU")

        else:
            # Copy this expert's weights to CPU
            gate_up = (
                experts.gate_up_proj[expert_id]
                .detach().float().cpu()
            )
            down = (
                experts.down_proj[expert_id]
                .detach().float().cpu()
            )

            # Execute on CPU
            gate, up = F.linear(
                x_cpu, gate_up
            ).chunk(2, dim=-1)

            hidden = F.silu(gate) * up
            result = F.linear(hidden, down)

            # Return output to GPU
            result = result.to(
                "cuda", dtype=torch.bfloat16
            )

            print(f"Expert {expert_id}: CPU")

        # Add weighted expert output
        hybrid_output += weight * result

    # Step 4: Compare against native execution
    diff = (
        native_output.float()
        - hybrid_output.float()
    ).abs()

    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    relative_error = (
        mean_diff
        / native_output.float().abs().mean().clamp_min(1e-8).item()
    )

    print("\nNative output shape:", native_output.shape)
    print("Hybrid output shape:", hybrid_output.shape)
    print("Maximum difference:", max_diff)
    print("Mean difference:", mean_diff)
    print("Relative mean error:", relative_error)

    assert ids.shape == (1, 8)
    assert torch.isfinite(hybrid_output).all()
    assert relative_error < 0.02

    print("\nTop-8 hybrid expert test PASSED")