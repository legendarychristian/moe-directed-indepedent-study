
import time
import types
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"
PROMPT = "Explain why the sky appears blue in one sentence."

MAX_NEW_TOKENS = 3
CAPACITY = 4
SIMILARITY_THRESHOLD = 0.98
ALPHA = 0.5

# Load historical routing maps.
history = torch.load(
    "step7b_history.pt",
    map_location="cpu",
    weights_only=True,
)["expert_maps"].float().reshape(-1, 16, 64)

assert history.shape == (48, 16, 64)

# Precompute historical routing prefixes.
prefixes = {
    n: F.normalize(
        history[:, :n].reshape(-1, n * 64),
        dim=-1,
    )
    for n in range(4, 16)
}

# Load OLMoE.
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

inputs = tokenizer(
    PROMPT,
    return_tensors="pt",
).to("cuda")

# Offload all 16 expert blocks.
blocks = [layer.mlp for layer in model.model.layers]

before = torch.cuda.memory_allocated()

for mlp in blocks:
    mlp.experts.to("cpu")

after = torch.cuda.memory_allocated()

print("Offloaded layers:", len(blocks))
print(
    "GPU memory freed (GiB):",
    round((before - after) / 1024**3, 3),
)


class SharedCache:
    def __init__(self):
        self.copy_stream = torch.cuda.Stream()
        self.priorities = {}
        self.entries = {}
        self.free_slots = list(range(CAPACITY))

        # Allocate reusable pinned CPU buffers once.
        sample = blocks[0].experts

        gate_shape = tuple(
            sample.gate_up_proj[0].shape
        )
        down_shape = tuple(
            sample.down_proj[0].shape
        )

        self.slots = [
            (
                torch.empty(
                    gate_shape,
                    dtype=torch.bfloat16,
                    pin_memory=True,
                ),
                torch.empty(
                    down_shape,
                    dtype=torch.bfloat16,
                    pin_memory=True,
                ),
            )
            for _ in range(CAPACITY)
        ]

        self.reset()

    def reset(self):
        self.copy_stream.synchronize()
        torch.cuda.synchronize()

        self.entries.clear()
        self.priorities.clear()
        self.free_slots = list(range(CAPACITY))

        self.hits = 0
        self.misses = 0
        self.evictions = 0

        self.prefetch_loads = 0
        self.useful_prefetches = 0
        self.wasted_prefetches = 0

        self.demand_loads = 0
        self.staging_ms = 0.0

    def update_mrs(self, layer_id, logits):
        probabilities = torch.softmax(
            logits.float(), dim=-1
        ).mean(0).cpu()

        chosen = probabilities.topk(16).indices
        scores = torch.zeros_like(probabilities)
        scores[chosen] = probabilities[chosen]

        for expert_id, score in enumerate(scores.tolist()):
            key = (layer_id, expert_id)

            self.priorities[key] = (
                ALPHA * score
                + (1 - ALPHA) * self.priorities.get(key, 0.0)
            )

    def insert(self, key, source):
        if key in self.entries:
            return self.entries[key]

        # Apply eviction when the shared GPU cache is full.
        if not self.free_slots:

            # Prefer evicting already-used experts.
            candidates = [
                k for k, entry in self.entries.items()
                if entry["source"] != "prefetch"
            ]

            if not candidates:
                candidates = list(self.entries)

            # MRS determines the eviction victim.
            victim = min(
                candidates,
                key=lambda k: self.priorities.get(k, 0),
            )

            old = self.entries.pop(victim)

            # Protect pinned memory from premature reuse.
            old["ready"].synchronize()

            if old["source"] == "prefetch":
                self.wasted_prefetches += 1

            self.free_slots.append(old["slot"])
            self.evictions += 1

        slot = self.free_slots.pop()
        gate_pin, down_pin = self.slots[slot]

        layer_id, expert_id = key
        experts = blocks[layer_id].experts

        # Reuse pinned staging buffers.
        start = time.perf_counter()

        gate_pin.copy_(
            experts.gate_up_proj[expert_id]
        )
        down_pin.copy_(
            experts.down_proj[expert_id]
        )

        self.staging_ms += (
            time.perf_counter() - start
        ) * 1000

        # Asynchronous CPU -> GPU transfers.
        with torch.cuda.stream(self.copy_stream):
            gate_gpu = gate_pin.to(
                "cuda",
                non_blocking=True,
            )

            down_gpu = down_pin.to(
                "cuda",
                non_blocking=True,
            )

            ready = torch.cuda.Event()
            ready.record(self.copy_stream)

        entry = {
            "weights": (gate_gpu, down_gpu),
            "ready": ready,
            "source": source,
            "slot": slot,
        }

        self.entries[key] = entry

        if source == "prefetch":
            self.prefetch_loads += 1
        else:
            self.demand_loads += 1

        assert len(self.entries) <= CAPACITY

        return entry

    def prefetch(self, key):
        if key not in self.entries:
            self.insert(key, "prefetch")

    def demand(self, key):
        if key in self.entries:
            self.hits += 1
            entry = self.entries[key]

            if entry["source"] == "prefetch":
                self.useful_prefetches += 1
        else:
            self.misses += 1
            entry = self.insert(key, "demand")

        # Wait only for the required expert's transfer.
        stream = torch.cuda.current_stream()
        stream.wait_event(entry["ready"])

        # Track use of copy-stream tensors on compute stream.
        for weight in entry["weights"]:
            weight.record_stream(stream)

        entry["source"] = "used"

        return entry["weights"]


cache = SharedCache()

observed = {}
prefetch_enabled = False
stats = {}


def router_hook(layer_id):
    def hook(module, args, result):
        logits, _, _ = result

        if layer_id == 0:
            observed.clear()

        cache.update_mrs(layer_id, logits)

        observed[layer_id] = torch.softmax(
            logits[-1].float(), dim=-1
        ).detach().cpu()

        # For now, prefetch during single-token decoding.
        # Multi-token prompt prefill still uses demand loading.
        if not prefetch_enabled or logits.shape[0] != 1:
            return

        if not (3 <= layer_id < 15):
            return

        known = layer_id + 1

        # Observe only layers already executed.
        query = F.normalize(
            torch.cat([
                observed[i] for i in range(known)
            ]),
            dim=0,
        )

        similarities = prefixes[known] @ query
        nearest_id = int(similarities.argmax())

        confidence = float(
            similarities[nearest_id]
        )

        stats["predictions"] += 1

        if confidence < SIMILARITY_THRESHOLD:
            stats["skipped"] += 1
            return

        # Predict the highest-ranked expert
        # in the immediately following layer.
        predicted_id = int(
            history[nearest_id, known].argmax()
        )

        cache.prefetch((known, predicted_id))

    return hook


def hybrid_forward(
    self,
    hidden_states,
    top_k_index,
    top_k_weights,
):
    layer_id = self.hybrid_layer_id

    output = torch.zeros_like(hidden_states)
    cpu_inputs = hidden_states.float().cpu()

    for token_id in range(hidden_states.shape[0]):
        x_gpu = hidden_states[
            token_id:token_id + 1
        ]
        x_cpu = cpu_inputs[
            token_id:token_id + 1
        ]

        for rank in range(top_k_index.shape[1]):
            expert_id = int(
                top_k_index[token_id, rank]
            )
            weight = top_k_weights[
                token_id, rank
            ]

            if rank == 0:
                # GPU execution using shared cache.
                gate_up, down = cache.demand(
                    (layer_id, expert_id)
                )

                gate, up = F.linear(
                    x_gpu, gate_up
                ).chunk(2, dim=-1)

                value = F.linear(
                    F.silu(gate) * up,
                    down,
                )

                stats["gpu_exec"] += 1

            else:
                # Remaining experts execute on CPU.
                gate_up = (
                    self.gate_up_proj[expert_id].float()
                )
                down = (
                    self.down_proj[expert_id].float()
                )

                gate, up = F.linear(
                    x_cpu, gate_up
                ).chunk(2, dim=-1)

                value = F.linear(
                    F.silu(gate) * up,
                    down,
                )

                value = value.to(
                    "cuda",
                    dtype=hidden_states.dtype,
                )

                stats["cpu_exec"] += 1

            output[token_id:token_id + 1] += (
                weight * value
            )

    return output


# Install hybrid execution in all 16 layers.
hooks = []

for i, mlp in enumerate(blocks):
    mlp.experts.hybrid_layer_id = i

    mlp.experts.forward = types.MethodType(
        hybrid_forward,
        mlp.experts,
    )

    hooks.append(
        mlp.gate.register_forward_hook(
            router_hook(i)
        )
    )


def run_mode(enabled):
    global prefetch_enabled, stats

    cache.reset()
    observed.clear()

    prefetch_enabled = enabled

    stats = {
        "predictions": 0,
        "skipped": 0,
        "gpu_exec": 0,
        "cpu_exec": 0,
    }

    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():
        result = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    print("\nPrefetch", "ON" if enabled else "OFF")

    new_tokens = result[
        0, inputs["input_ids"].shape[1]:
    ].tolist()

    print("  Generated IDs:", new_tokens)
    print("  Wall time (s):", round(elapsed, 3))

    print(
        "  Demand hits / misses:",
        cache.hits, cache.misses,
    )

    print(
        "  Demand / prefetch loads:",
        cache.demand_loads,
        cache.prefetch_loads,
    )

    print(
        "  Useful / wasted prefetches:",
        cache.useful_prefetches,
        cache.wasted_prefetches,
    )

    print("  Evictions:", cache.evictions)

    print(
        "  Predictions / skipped:",
        stats["predictions"],
        stats["skipped"],
    )

    print(
        "  GPU / CPU expert executions:",
        stats["gpu_exec"],
        stats["cpu_exec"],
    )

    print(
        "  Host pinned-buffer staging (ms):",
        round(cache.staging_ms, 2),
    )

    print(
        "  GPU cache entries:",
        len(cache.entries), "/", CAPACITY,
    )

    assert cache.hits + cache.misses == stats["gpu_exec"]
    assert stats["cpu_exec"] == 7 * stats["gpu_exec"]
    assert len(cache.entries) <= CAPACITY

    return result


# Compare both configurations on the same model and prompt.
without = run_mode(False)
with_prefetch = run_mode(True)

identical = torch.equal(without, with_prefetch)

print("\nSame generated token IDs:", identical)

print(
    "Output:",
    tokenizer.decode(
        with_prefetch[0],
        skip_special_tokens=True,
    ),
)

assert identical, "Prefetch changed model output"

assert all(
    mlp.experts.gate_up_proj.device.type == "cpu"
    for mlp in blocks
)

for hook in hooks:
    hook.remove()

print("\nStep 9A integrated hybrid inference PASSED")
