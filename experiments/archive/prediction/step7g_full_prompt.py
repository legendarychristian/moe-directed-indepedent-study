
import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"

# Load the historical routing maps.
data = torch.load(
    "step7b_history.pt",
    map_location="cpu",
    weights_only=True,
)

history = data["expert_maps"].float()
assert history.shape == (8, 6, 16, 64)

# Flatten prompts and decoding steps into 48 historical maps.
historical_maps = history.reshape(-1, 16, 64)

# Precompute the prefixes used for similarity search.
historical_prefixes = F.normalize(
    historical_maps[:, :4].reshape(-1, 4 * 64),
    dim=-1,
)

# Load the original pretrained model.
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map=0,
    local_files_only=True,
).eval()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    local_files_only=True,
)

observed = {}
predicted = {}
actual = {}
search_time_ms = None
similarity_score = None


def make_hook(layer_id):
    def hook(module, inputs, outputs):
        global search_time_ms, similarity_score

        logits, _, selected_ids = outputs

        probabilities = torch.softmax(
            logits[-1].float(),
            dim=-1,
        ).detach().cpu()

        observed[layer_id] = probabilities

        # Layer 3 has just finished routing.
        if layer_id == 3:
            # Future layers must not have executed yet.
            assert set(observed) == {0, 1, 2, 3}

            query = torch.stack(
                [observed[i] for i in range(4)]
            ).reshape(-1)

            start = time.perf_counter()

            query = F.normalize(query, dim=0)
            similarities = historical_prefixes @ query

            nearest_id = int(similarities.argmax())
            nearest_map = historical_maps[nearest_id]

            # Predict the next three layers.
            for target_layer in (4, 5, 6):
                predicted[target_layer] = (
                    nearest_map[target_layer]
                    .topk(8)
                    .indices.tolist()
                )

            search_time_ms = (
                time.perf_counter() - start
            ) * 1000

            similarity_score = float(
                similarities[nearest_id]
            )

            print("Prediction made after Layer 3")
            print("Matched historical map:", nearest_id)
            print("Cosine similarity:", similarity_score)

        # Only after these layers execute do we see ground truth.
        if layer_id in (4, 5, 6):
            assert len(predicted) == 3
            actual[layer_id] = (
                selected_ids[-1].detach().cpu().tolist()
            )

    return hook


hooks = [
    model.model.layers[i].mlp.gate.register_forward_hook(
        make_hook(i)
    )
    for i in range(7)
]

prompt = "Explain why the sky appears blue in one sentence."

input_ids = tokenizer(
    prompt,
    return_tensors="pt",
)["input_ids"].to("cuda")

print("Input tokens:", input_ids.shape[1])

with torch.inference_mode():
    model(input_ids=input_ids, use_cache=False)

for hook in hooks:
    hook.remove()

assert len(predicted) == 3
assert len(actual) == 3

print("\nLive prediction results:")

overlaps = []

for layer_id in (4, 5, 6):
    predicted_set = set(predicted[layer_id])
    actual_set = set(actual[layer_id])

    overlap = len(predicted_set & actual_set) / 8
    overlaps.append(overlap)

    print(f"\nLayer {layer_id}:")
    print("  Predicted:", predicted[layer_id])
    print("  Actual:", actual[layer_id])
    print(f"  Top-8 overlap: {overlap:.2%}")

print("\nAverage overlap:", sum(overlaps) / 3)
print("Lookup time (ms):", search_time_ms)

baseline_overlaps = []

for layer_id in (4, 5, 6):
    # Predict using average historical probabilities.
    average_scores = historical_maps[:, layer_id].mean(dim=0)
    baseline_ids = set(average_scores.topk(8).indices.tolist())

    actual_ids = set(actual[layer_id])
    overlap = len(baseline_ids & actual_ids) / 8

    baseline_overlaps.append(overlap)

print("\nNearest-neighbor average:", f"{sum(overlaps) / 3:.2%}")
print("Historical-average baseline:", f"{sum(baseline_overlaps) / 3:.2%}")

assert search_time_ms is not None
assert all(len(predicted[i]) == 8 for i in (4, 5, 6))
assert all(len(actual[i]) == 8 for i in (4, 5, 6))

print("\nStep 7G full-prompt prediction test PASSED")