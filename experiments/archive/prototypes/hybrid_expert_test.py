import copy
import torch
import torch.nn as nn

torch.manual_seed(42)


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
        )

    def forward(self, x):
        return self.network(x)


# Router runs on the GPU
router = nn.Linear(8, 4).to("cuda")

# Store all four experts in CPU memory
experts = nn.ModuleList([Expert() for _ in range(4)])

# Create one input on the GPU
x = torch.randn(1, 8, device="cuda")

with torch.no_grad():
    # Select two experts
    probs = torch.softmax(router(x), dim=-1)
    scores, ids = torch.topk(probs, k=2, dim=-1)
    scores = scores / scores.sum(dim=-1, keepdim=True)

    gpu_id, cpu_id = ids[0].tolist()

    # Copy the first selected expert to the GPU
    gpu_expert = copy.deepcopy(experts[gpu_id]).to("cuda")

    # Keep the second selected expert on the CPU
    cpu_expert = experts[cpu_id]

    # Execute first expert on GPU
    gpu_output = gpu_expert(x)

    # Move input to CPU and execute second expert
    cpu_input = x.to("cpu")
    cpu_output = cpu_expert(cpu_input)

    # Move CPU result back to GPU
    cpu_output_gpu = cpu_output.to("cuda")

    # Combine the two expert outputs
    hybrid_output = (
        scores[0, 0] * gpu_output
        + scores[0, 1] * cpu_output_gpu
    )

    # Reference: execute both experts on GPU
    cpu_expert_gpu = copy.deepcopy(cpu_expert).to("cuda")

    reference_output = (
        scores[0, 0] * gpu_expert(x)
        + scores[0, 1] * cpu_expert_gpu(x)
    )

    print("GPU expert:", gpu_id)
    print("CPU expert:", cpu_id)
    print("GPU output device:", gpu_output.device)
    print("CPU output device:", cpu_output.device)
    print("Combined output device:", hybrid_output.device)

    matches = torch.allclose(
        hybrid_output,
        reference_output,
        atol=1e-5,
        rtol=1e-5,
    )

    print("Matches GPU-only reference:", matches)
    assert matches

    print("Hybrid execution test PASSED")