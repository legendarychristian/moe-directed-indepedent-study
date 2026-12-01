
import torch
import torch.nn.functional as F

history = torch.load(
    "step7b_history.pt",
    map_location="cpu",
    weights_only=True,
)["expert_maps"].float()

num_prompts, num_steps, num_layers, num_experts = history.shape

records = []

# Leave one complete prompt out for evaluation.
for prompt_id in range(num_prompts):

    training = torch.cat(
        [
            history[p]
            for p in range(num_prompts)
            if p != prompt_id
        ],
        dim=0,
    )

    # Predict one layer ahead throughout the model.
    for observed in range(4, num_layers):

        prefixes = F.normalize(
            training[:, :observed].reshape(
                -1, observed * num_experts
            ),
            dim=-1,
        )

        for step in range(num_steps):
            current = history[prompt_id, step]

            # Query uses only layers already executed.
            query = F.normalize(
                current[:observed].reshape(-1),
                dim=0,
            )

            similarities = prefixes @ query
            nearest_id = int(similarities.argmax())

            target_layer = observed

            # Predicted expert from historical map.
            predicted_scores = training[
                nearest_id, target_layer
            ]

            predicted_expert = int(
                predicted_scores.argmax()
            )

            # Historical router probability of that expert.
            router_confidence = float(
                predicted_scores.max()
            )

            # Similarity of already-observed routing.
            similarity_confidence = float(
                similarities[nearest_id]
            )

            # Future-layer truth is used ONLY for scoring.
            actual_expert = int(
                current[target_layer].argmax()
            )

            correct = int(
                predicted_expert == actual_expert
            )

            records.append({
                "router": router_confidence,
                "similarity": similarity_confidence,
                "correct": correct,
            })


def evaluate_confidence(signal):
    print(f"\nConfidence signal: {signal}")

    ranked = sorted(
        records,
        key=lambda r: r[signal],
        reverse=True,
    )

    # Retain only the highest-confidence predictions.
    for fraction in (1.0, 0.75, 0.50, 0.25):
        count = int(len(ranked) * fraction)
        selected = ranked[:count]

        accuracy = sum(
            r["correct"] for r in selected
        ) / count

        min_confidence = selected[-1][signal]

        print(
            f"  Top {fraction:.0%} predictions:"
            f" count={count},"
            f" accuracy={accuracy:.2%},"
            f" minimum confidence={min_confidence:.4f}"
        )


print("History shape:", tuple(history.shape))
print("Total predictions:", len(records))

evaluate_confidence("router")
evaluate_confidence("similarity")

assert len(records) == 576
assert all(r["correct"] in (0, 1) for r in records)

print("\nStep 7O confidence evaluation PASSED")
