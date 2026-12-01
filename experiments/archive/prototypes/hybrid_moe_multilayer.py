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


class MoELayer(nn.Module):
    def __init__(self):
        super().__init__()

        # Router runs on GPU
        self.router = nn.Linear(8, 4).to("cuda")

        # All expert weights start in CPU memory
        self.experts = nn.ModuleList(
            [Expert() for _ in range(4)]
        )

    def forward(self, x, hybrid=True):
        probs = torch.softmax(self.router(x), dim=-1)
        scores, ids = torch.topk(probs, k=2, dim=-1)
        scores = scores / scores.sum(dim=-1, keepdim=True)

        gpu_id, cpu_id = ids[0].tolist()

        # First selected expert executes on GPU
        gpu_expert = copy.deepcopy(
            self.experts[gpu_id]
        ).to("cuda")

        gpu_output = gpu_expert(x)

        # Second expert executes on CPU or GPU
        if hybrid:
            cpu_input = x.to("cpu")
            second_output = self.experts[cpu_id](cpu_input)
            second_output = second_output.to("cuda")
        else:
            second_expert = copy.deepcopy(
                self.experts[cpu_id]
            ).to("cuda")

            second_output = second_expert(x)

        # Combine expert outputs
        output = (
            scores[0, 0] * gpu_output
            + scores[0, 1] * second_output
        )

        return x + output, ids


# Create five sequential MoE layers
layers = nn.ModuleList([
    MoELayer() for _ in range(5)
])

x = torch.randn(1, 8, device="cuda")

hybrid_x = x.clone()
reference_x = x.clone()

with torch.no_grad():
    for layer_id, layer in enumerate(layers):

        # Run with CPU-GPU execution
        hybrid_x, hybrid_ids = layer(
            hybrid_x, hybrid=True
        )

        # Run the same weights with GPU-only execution
        reference_x, reference_ids = layer(
            reference_x, hybrid=False
        )

        assert torch.equal(hybrid_ids, reference_ids)

        print(
            f"Layer {layer_id}: "
            f"GPU expert {hybrid_ids[0, 0].item()}, "
            f"CPU expert {hybrid_ids[0, 1].item()}"
        )

    matches = torch.allclose(
        hybrid_x,
        reference_x,
        atol=1e-5,
        rtol=1e-5,
    )

    max_diff = (hybrid_x - reference_x).abs().max().item()

    print("Final output device:", hybrid_x.device)
    print("Maximum difference:", max_diff)
    print("Matches GPU-only reference:", matches)

    assert matches
    print("Multi-layer hybrid test PASSED")