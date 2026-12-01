
import torch
import torch.nn.functional as F

data = torch.load(
    "step7b_history.pt",
    map_location="cpu",
    weights_only=True,
)

history = data["expert_maps"].float()

num_prompts, num_steps, num_layers, num_experts = history.shape

LOOKAHEAD = 3
MIN_OBSERVED = 4
CANDIDATE_COUNTS = (1, 2, 4, 8)

# Count how often the actual top-1 expert is predicted.
hits = {
    d: {k: 0 for k in CANDIDATE_COUNTS}
    for d in range(1, LOOKAHEAD + 1)
}

baseline_hits = {d: 0 for d in range(1, LOOKAHEAD + 1)}
counts = {d: 0 for d in range(1, LOOKAHEAD + 1)}

# Leave one entire prompt out.
for prompt_id in range(num_prompts):
    training = torch.cat(
        [
            history[p]
            for p in range(num_prompts)
            if p != prompt_id
        ],
        dim=0,
    )

    average_map = training.mean(dim=0)

    # Keep all three target layers within model bounds.
    for observed in range(
        MIN_OBSERVED,
        num_layers - LOOKAHEAD + 1,
    ):
        historical_prefixes = F.normalize(
            training[:, :observed].reshape(
                -1, observed * num_experts
            ),
            dim=-1,
        )

        for step in range(num_steps):
            current = history[prompt_id, step]

            query = F.normalize(
                current[:observed].reshape(-1),
                dim=0,
            )

            similarities = historical_prefixes @ query
            nearest_id = int(similarities.argmax())
            nearest_map = training[nearest_id]

            for distance in range(1, LOOKAHEAD + 1):
                target = observed + distance - 1

                # Prediction: historical nearest neighbor.
                predicted_ids = nearest_map[target].topk(8).indices

                # Baseline: most popular expert for this layer.
                baseline_id = int(average_map[target].argmax())

                # Ground truth, used only for evaluation.
                actual_top1 = int(current[target].argmax())

                counts[distance] += 1

                for k in CANDIDATE_COUNTS:
                    hits[distance][k] += int(
                        (predicted_ids[:k] == actual_top1).any()
                    )

                baseline_hits[distance] += int(
                    baseline_id == actual_top1
                )

print("History shape:", tuple(history.shape))

for distance in range(1, LOOKAHEAD + 1):
    total = counts[distance]

    print(f"\nLookahead +{distance} layers")
    print("Evaluations:", total)

    for k in CANDIDATE_COUNTS:
        accuracy = hits[distance][k] / total
        print(f"  Top-{k} candidate coverage: {accuracy:.2%}")

    baseline = baseline_hits[distance] / total
    print(f"  Baseline exact top-1: {baseline:.2%}")

    assert total == 480

print("\nCache capacity: 4 experts")
print("Top-1 prefetch across 3 layers requires 3 slots")
print("Top-2 prefetch across 3 layers requires 6 slots")

print("\nStep 7H prefetch coverage test PASSED")
