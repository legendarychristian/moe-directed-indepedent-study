
import torch
import torch.nn.functional as F

HISTORY_PATH = "step7b_history.pt"
MIN_OBSERVED_LAYERS = 4
LOOKAHEAD = 3
TOP_K = 8

data = torch.load(
    HISTORY_PATH,
    map_location="cpu",
    weights_only=True,
)

history = data["expert_maps"].float()
num_prompts, num_steps, num_layers, num_experts = history.shape

assert history.shape == (8, 6, 16, 64)

results = {
    distance: {
        "nn_overlap": [],
        "baseline_overlap": [],
        "nn_top1": [],
        "baseline_top1": [],
    }
    for distance in range(1, LOOKAHEAD + 1)
}


def top8(scores):
    return set(scores.topk(TOP_K).indices.tolist())


# Leave one entire prompt out for evaluation.
for prompt_id in range(num_prompts):

    other_prompts = [
        p for p in range(num_prompts)
        if p != prompt_id
    ]

    training = torch.cat(
        [history[p] for p in other_prompts],
        dim=0,
    )

    # Historical-average baseline for each target layer.
    average_map = training.mean(dim=0)

    # Roll forward as more layers become available.
    for observed in range(MIN_OBSERVED_LAYERS, num_layers):

        # Only historical layers already observed are searchable.
        historical_prefixes = training[:, :observed].reshape(
            -1, observed * num_experts
        )

        historical_prefixes = F.normalize(
            historical_prefixes, dim=-1
        )

        for step in range(num_steps):
            current = history[prompt_id, step]

            # Never include future-layer probabilities in the query.
            query = current[:observed].reshape(-1)
            query = F.normalize(query, dim=0)

            similarities = historical_prefixes @ query
            nearest_id = int(similarities.argmax())

            nearest_map = training[nearest_id]

            # Predict up to the next three layers.
            for distance in range(1, LOOKAHEAD + 1):
                target_layer = observed + distance - 1

                if target_layer >= num_layers:
                    continue

                predicted = top8(nearest_map[target_layer])
                baseline = top8(average_map[target_layer])

                # Ground truth is only accessed for scoring.
                actual_scores = current[target_layer]
                actual = top8(actual_scores)
                actual_top1 = int(actual_scores.argmax())

                metrics = results[distance]

                metrics["nn_overlap"].append(
                    len(predicted & actual) / TOP_K
                )
                metrics["baseline_overlap"].append(
                    len(baseline & actual) / TOP_K
                )
                metrics["nn_top1"].append(
                    int(actual_top1 in predicted)
                )
                metrics["baseline_top1"].append(
                    int(actual_top1 in baseline)
                )


print("History shape:", tuple(history.shape))
print("Maximum lookahead:", LOOKAHEAD)
print("Held-out evaluation prompts:", num_prompts)

print("\nPrediction accuracy by lookahead distance:")

for distance in range(1, LOOKAHEAD + 1):
    metrics = results[distance]
    count = len(metrics["nn_overlap"])

    nn_overlap = sum(metrics["nn_overlap"]) / count
    baseline_overlap = sum(metrics["baseline_overlap"]) / count

    nn_top1 = sum(metrics["nn_top1"]) / count
    baseline_top1 = sum(metrics["baseline_top1"]) / count

    print(f"\nDistance +{distance} layers:")
    print("  Predictions:", count)
    print(f"  NN top-8 overlap: {nn_overlap:.2%}")
    print(f"  Baseline overlap: {baseline_overlap:.2%}")
    print(f"  NN top-1 recall: {nn_top1:.2%}")
    print(f"  Baseline top-1 recall: {baseline_top1:.2%}")

assert len(results[1]["nn_overlap"]) == 576
assert len(results[2]["nn_overlap"]) == 528
assert len(results[3]["nn_overlap"]) == 480

print("\nStep 7E rolling lookahead test PASSED")
