
import torch
import torch.nn.functional as F

DATA_PATH = "step7b_history.pt"

KNOWN_LAYERS = 4
LOOKAHEAD = 3
TOP_K = 8

data = torch.load(
    DATA_PATH,
    map_location="cpu",
    weights_only=True,
)

history = data["expert_maps"].float()

num_prompts, num_steps, num_layers, num_experts = history.shape

assert history.shape == (8, 6, 16, 64)
assert KNOWN_LAYERS + LOOKAHEAD <= num_layers

nn_overlaps = []
baseline_overlaps = []
nn_top1_hits = []
baseline_top1_hits = []

first_match = None


def top8(scores):
    return set(scores.topk(TOP_K).indices.tolist())


for prompt_id in range(num_prompts):

    # Exclude every map belonging to the current prompt.
    other_prompts = [
        p for p in range(num_prompts)
        if p != prompt_id
    ]

    training = torch.cat(
        [history[p] for p in other_prompts],
        dim=0,
    )

    # Only compare layers 0-3.
    historical_prefixes = training[:, :KNOWN_LAYERS]
    historical_prefixes = historical_prefixes.reshape(
        -1, KNOWN_LAYERS * num_experts
    )

    historical_prefixes = F.normalize(
        historical_prefixes,
        dim=-1,
    )

    for step in range(num_steps):

        current = history[prompt_id, step]

        # Routing probabilities from layers already executed.
        query = current[:KNOWN_LAYERS].reshape(-1)
        query = F.normalize(query, dim=0)

        # Cosine similarity against historical prefixes.
        similarities = historical_prefixes @ query

        nearest_id = int(similarities.argmax())
        nearest_map = training[nearest_id]

        matched_prompt = other_prompts[nearest_id // num_steps]
        matched_step = nearest_id % num_steps

        assert matched_prompt != prompt_id

        if first_match is None:
            first_match = (
                prompt_id,
                step,
                matched_prompt,
                matched_step,
                float(similarities[nearest_id]),
            )

        # Predict the next three layers.
        for layer_id in range(
            KNOWN_LAYERS,
            KNOWN_LAYERS + LOOKAHEAD,
        ):

            # Nearest-neighbor prediction.
            predicted = top8(nearest_map[layer_id])

            # Baseline: average historical router probabilities.
            baseline = top8(
                training[:, layer_id].mean(dim=0)
            )

            # Ground truth is used only for evaluation.
            actual_scores = current[layer_id]
            actual = top8(actual_scores)
            actual_top1 = int(actual_scores.argmax())

            nn_overlaps.append(
                len(predicted & actual) / TOP_K
            )

            baseline_overlaps.append(
                len(baseline & actual) / TOP_K
            )

            nn_top1_hits.append(
                int(actual_top1 in predicted)
            )

            baseline_top1_hits.append(
                int(actual_top1 in baseline)
            )


total = num_prompts * num_steps * LOOKAHEAD

assert len(nn_overlaps) == total
assert len(baseline_overlaps) == total

print("History shape:", tuple(history.shape))
print("Observed layers:", list(range(KNOWN_LAYERS)))
print(
    "Predicted layers:",
    list(range(KNOWN_LAYERS, KNOWN_LAYERS + LOOKAHEAD)),
)
print("Evaluated target layers:", total)

print("\nFirst nearest-neighbor match:")
print(
    "Query prompt/step:",
    first_match[0:2],
)
print(
    "Matched prompt/step:",
    first_match[2:4],
)
print("Cosine similarity:", first_match[4])

print("\nPrediction accuracy:")
print(
    "Nearest-neighbor top-8 overlap:",
    sum(nn_overlaps) / total,
)
print(
    "Baseline top-8 overlap:",
    sum(baseline_overlaps) / total,
)
print(
    "Nearest-neighbor top-1 recall:",
    sum(nn_top1_hits) / total,
)
print(
    "Baseline top-1 recall:",
    sum(baseline_top1_hits) / total,
)

# Reshape the recorded results:
# [prompts, decoding steps, predicted layers]
metrics = {
    "NN overlap": nn_overlaps,
    "Baseline overlap": baseline_overlaps,
    "NN top-1 recall": nn_top1_hits,
    "Baseline top-1 recall": baseline_top1_hits,
}

per_layer = {
    name: torch.tensor(values, dtype=torch.float32)
        .reshape(num_prompts, num_steps, LOOKAHEAD)
        .mean(dim=(0, 1))
    for name, values in metrics.items()
}

print("\nPer-layer prediction accuracy:")

for offset in range(LOOKAHEAD):
    layer_id = KNOWN_LAYERS + offset

    print(f"\nLayer {layer_id}:")
    for name, scores in per_layer.items():
        print(f"  {name}: {scores[offset].item():.2%}")

print("\nStep 7D layer breakdown test PASSED")
