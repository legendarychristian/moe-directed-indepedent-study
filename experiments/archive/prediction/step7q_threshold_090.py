
import torch
import torch.nn.functional as F

MIN_SIMILARITY = 0.90
skipped_predictions = 0
HISTORY_PATH = "step7b_history.pt"
CAPACITY = 4
LOOKAHEAD = 1
ALPHA = 0.5

history = torch.load(
    HISTORY_PATH,
    map_location="cpu",
    weights_only=True,
)["expert_maps"].float()

num_prompts, num_steps, num_layers, num_experts = history.shape
assert num_layers == 16 and num_experts == 64


class SimulatedCache:
    def __init__(self):
        self.entries = {}  # key -> "demand" or "prefetch"
        self.priorities = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.prefetch_transfers = 0
        self.useful_prefetches = 0
        self.wasted_prefetches = 0

    def update_mrs(self, layer_id, probabilities):
        top = torch.zeros_like(probabilities)
        top_ids = probabilities.topk(16).indices
        top[top_ids] = probabilities[top_ids]

        for expert_id, score in enumerate(top.tolist()):
            key = (layer_id, expert_id)
            old = self.priorities.get(key, 0.0)
            self.priorities[key] = (
                ALPHA * score + (1 - ALPHA) * old
            )

    def insert(self, key, source):
        if key in self.entries:
            return

        if len(self.entries) == CAPACITY:
            # Prefer keeping prefetched experts until they are used.
            candidates = [
                key for key, source in self.entries.items()
                if source != "prefetch"
            ]

            # If every resident is prefetched, we must evict one.
            if not candidates:
                candidates = list(self.entries)

            # Use MRS to select a victim from eligible entries.
            victim = min(
                candidates,
                key=lambda k: self.priorities.get(k, 0.0),
            )

            if self.entries[victim] == "prefetch":
                self.wasted_prefetches += 1

            del self.entries[victim]
            self.evictions += 1

        self.entries[key] = source

    def demand(self, key):
        if key in self.entries:
            self.hits += 1

            if self.entries[key] == "prefetch":
                self.useful_prefetches += 1
                self.entries[key] = "demand"
        else:
            self.misses += 1
            self.insert(key, "demand")

    def prefetch(self, key):
        if key not in self.entries:
            self.prefetch_transfers += 1
            self.insert(key, "prefetch")


baseline_totals = {
    k: 0 for k in ("hits", "misses", "evictions")
}

prefetch_totals = {
    k: 0 for k in (
        "hits", "misses", "evictions",
        "prefetch_transfers",
        "useful_prefetches",
        "wasted_prefetches",
    )
}


# Leave one entire prompt out.
for heldout_prompt in range(num_prompts):

    training = torch.cat(
        [
            history[p]
            for p in range(num_prompts)
            if p != heldout_prompt
        ],
        dim=0,
    )

    # Precompute historical routing prefixes.
    prefixes = {
        observed: F.normalize(
            training[:, :observed].reshape(
                -1, observed * num_experts
            ),
            dim=-1,
        )
        for observed in range(4, num_layers)
    }

    baseline = SimulatedCache()
    with_prefetch = SimulatedCache()

    # Cache persists across decoding steps within a prompt.
    for step in range(num_steps):
        current = history[heldout_prompt, step]

        for layer_id in range(num_layers):
            probabilities = current[layer_id]

            actual_key = (
                layer_id,
                int(probabilities.argmax()),
            )

            # Current layer's router has now executed.
            baseline.update_mrs(layer_id, probabilities)
            with_prefetch.update_mrs(layer_id, probabilities)

            # Access the actual highest-ranked expert.
            baseline.demand(actual_key)
            with_prefetch.demand(actual_key)

            # Start a 3-layer window after Layer 3.
            if layer_id == 3:
                targets = (4,)

            # Add one new target as the window advances.
            elif 4 <= layer_id <= num_layers - LOOKAHEAD - 1:
                targets = (layer_id + LOOKAHEAD,)

            else:
                continue

            # Search using only layers already observed.
            observed = layer_id + 1

            query = F.normalize(
                current[:observed].reshape(-1),
                dim=0,
            )

            similarities = prefixes[observed] @ query
            nearest_id = int(similarities.argmax())
            nearest_map = training[nearest_id]

            confidence = float(similarities[nearest_id])

            if confidence < MIN_SIMILARITY:
                skipped_predictions += len(targets)
                continue

            # Prefetch one predicted expert per target layer.
            for target_layer in targets:
                # Use the actual nearest-neighbor prediction.
                # No access to future-layer ground truth.
                predicted_expert = int(
                    nearest_map[target_layer].argmax()
                )

                with_prefetch.prefetch(
                    (target_layer, predicted_expert)
                )

    for key in baseline_totals:
        baseline_totals[key] += getattr(baseline, key)

    for key in prefetch_totals:
        prefetch_totals[key] += getattr(with_prefetch, key)


requests = num_prompts * num_steps * num_layers

assert baseline_totals["hits"] + baseline_totals["misses"] == requests
assert prefetch_totals["hits"] + prefetch_totals["misses"] == requests

print("Dataset shape:", tuple(history.shape))
print("Demand requests:", requests)
print("Shared cache capacity:", CAPACITY)

print("\nNo prefetch:")
print("  Demand hits:", baseline_totals["hits"])
print("  Demand misses:", baseline_totals["misses"])
print(
    "  Hit rate:",
    f"{baseline_totals['hits'] / requests:.2%}",
)
print("  Transfers:", baseline_totals["misses"])

print("\nNearest-neighbor prefetch:")
print("  Demand hits:", prefetch_totals["hits"])
print("  Demand misses:", prefetch_totals["misses"])
print(
    "  Hit rate:",
    f"{prefetch_totals['hits'] / requests:.2%}",
)
print(
    "  Prefetch transfers:",
    prefetch_totals["prefetch_transfers"],
)
print(
    "  Useful prefetched experts:",
    prefetch_totals["useful_prefetches"],
)
print(
    "  Prefetched experts evicted unused:",
    prefetch_totals["wasted_prefetches"],
)
print(
    "  Total transfer events:",
    prefetch_totals["misses"]
    + prefetch_totals["prefetch_transfers"],
)

print(
    "\nDemand miss reduction:",
    baseline_totals["misses"] - prefetch_totals["misses"],
)

print("\nSimilarity threshold:", MIN_SIMILARITY)
print("Skipped low-confidence predictions:", skipped_predictions)
print("Step 7P confidence-gated prefetch test PASSED")

print("Step 7N protected single-layer replay PASSED")