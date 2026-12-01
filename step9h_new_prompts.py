"""Step 9A: end-to-end OLMoE hybrid inference + MRS cache + async NN prefetch.

Two runs on one model: prefetch OFF and ON. One highest-ranked expert per
(token, layer) executes on GPU; the other seven execute on CPU.
The 4-slot GPU weight cache is shared by all 16 MoE layers.
"""
import time
import types
import statistics
import contextlib
import io
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

MODEL_ID = "allenai/OLMoE-1B-7B-0924-Instruct"
PROMPT = os.environ.get(
    "MOE_PROMPT",
    "What causes ocean tides on Earth?",
)

MAX_NEW_TOKENS = int(
    os.environ.get("MOE_TOKENS", "8")
)
CAPACITY = int(os.environ.get("MOE_CACHE", "4"))
SIMILARITY_THRESHOLD = 0.98
ALPHA = 0.5
WARMUP_PAIRS = 1
MEASURED_PAIRS = 3

# Historical router maps: [48 samples, 16 layers, 64 experts].
history = torch.load(
    "step7b_history.pt", map_location="cpu", weights_only=True
)["expert_maps"].float().reshape(-1, 16, 64)
assert history.shape == (48, 16, 64)

PREFETCH_PREDICTOR = os.environ.get(
    "MOE_PREDICTOR", "nn"
).lower()

assert PREFETCH_PREDICTOR in ("nn", "mean")

# Most probable expert per layer, averaged
# over all historical routing maps.
historical_mean_top1 = (
    history.mean(dim=0)
    .argmax(dim=-1)
    .tolist()
)

prefixes = {
    n: F.normalize(history[:, :n].reshape(-1, n * 64), dim=-1)
    for n in range(4, 16)
}

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.bfloat16, device_map=0, local_files_only=True
).eval()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
inputs = tokenizer(PROMPT, return_tensors="pt").to("cuda")

with torch.inference_mode():
    native_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )[0].tolist()

# All 16 expert blocks are genuinely offloaded. Routers and attention stay GPU.
blocks = [layer.mlp for layer in model.model.layers]
before = torch.cuda.memory_allocated()
for mlp in blocks:
    mlp.experts.to("cpu")
after = torch.cuda.memory_allocated()
print("Offloaded layers:", len(blocks))
print("GPU memory freed (GiB):", round((before - after) / 1024**3, 3))


class SharedCache:
    def __init__(self):
        self.copy_stream = torch.cuda.Stream()
        self.priorities = {}
        self.entries = {}
        self.free_slots = list(range(CAPACITY))

        # Reusable, bounded pinned-memory staging buffers: ~48 MiB total.
        sample = blocks[0].experts
        gate_shape = tuple(sample.gate_up_proj[0].shape)
        down_shape = tuple(sample.down_proj[0].shape)
        self.slots = [
            (
                torch.empty(gate_shape, dtype=torch.bfloat16, pin_memory=True),
                torch.empty(down_shape, dtype=torch.bfloat16, pin_memory=True),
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
        self.hits = self.misses = self.evictions = 0
        self.prefetch_loads = self.useful_prefetches = 0
        self.wasted_prefetches = 0
        self.demand_loads = 0
        self.staging_ms = 0.0

    def update_mrs(self, layer_id, logits):
        probabilities = torch.softmax(logits.float(), dim=-1).mean(0).cpu()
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

        if not self.free_slots:
            # Soft protection: evict an already-used entry first.
            candidates = [
                k for k, entry in self.entries.items()
                if entry["source"] != "prefetch"
            ]
            if not candidates:
                candidates = list(self.entries)
            victim = min(candidates, key=lambda k: self.priorities.get(k, 0))
            old = self.entries.pop(victim)

            # Do not overwrite pinned staging memory while DMA is in flight.
            old["ready"].synchronize()
            if old["source"] == "prefetch":
                self.wasted_prefetches += 1
            self.free_slots.append(old["slot"])
            self.evictions += 1

        slot = self.free_slots.pop()
        gate_pin, down_pin = self.slots[slot]
        layer_id, expert_id = key
        experts = blocks[layer_id].experts

        start = time.perf_counter()
        gate_pin.copy_(experts.gate_up_proj[expert_id])
        down_pin.copy_(experts.down_proj[expert_id])
        self.staging_ms += (time.perf_counter() - start) * 1000

        with torch.cuda.stream(self.copy_stream):
            gate_gpu = gate_pin.to("cuda", non_blocking=True)
            down_gpu = down_pin.to("cuda", non_blocking=True)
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

        # A GPU stream dependency, not a device-wide host synchronization.
        stream = torch.cuda.current_stream()
        stream.wait_event(entry["ready"])
        for weight in entry["weights"]:
            weight.record_stream(stream)  # Cross-stream allocator safety.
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
            observed.clear()  # New forward / decode step.
        cache.update_mrs(layer_id, logits)
        observed[layer_id] = torch.softmax(logits[-1].float(), -1).detach().cpu()

        # Prefill has many tokens. Start prefetching on 1-token decode steps.
        if not prefetch_enabled or logits.shape[0] != 1:
            return
        if not (3 <= layer_id < 15):
            return

        known = layer_id + 1
        query = F.normalize(torch.cat([observed[i] for i in range(known)]), dim=0)
        similarity = prefixes[known] @ query
        best_id = int(similarity.argmax())
        confidence = float(similarity[best_id])
        stats["predictions"] += 1
        if confidence < SIMILARITY_THRESHOLD:
            stats["skipped"] += 1
            return

        if PREFETCH_PREDICTOR == "nn":
            predicted_id = int(
                history[best_id, known].argmax()
            )
        else:
            predicted_id = historical_mean_top1[known]

        cache.prefetch((known, predicted_id))
    return hook


def hybrid_forward(self, hidden_states, top_k_index, top_k_weights):
    layer_id = self.hybrid_layer_id
    output = torch.zeros_like(hidden_states)
    cpu_inputs = hidden_states.float().cpu()

    for token_id in range(hidden_states.shape[0]):
        x_gpu = hidden_states[token_id:token_id + 1]
        x_cpu = cpu_inputs[token_id:token_id + 1]
        for rank in range(top_k_index.shape[1]):
            expert_id = int(top_k_index[token_id, rank])
            weight = top_k_weights[token_id, rank]
            if rank == 0:
                gate_up, down = cache.demand((layer_id, expert_id))
                gate, up = F.linear(x_gpu, gate_up).chunk(2, dim=-1)
                value = F.linear(F.silu(gate) * up, down)
                stats["gpu_exec"] += 1
            else:
                gate_up = self.gate_up_proj[expert_id].float()
                down = self.down_proj[expert_id].float()
                gate, up = F.linear(x_cpu, gate_up).chunk(2, dim=-1)
                value = F.linear(F.silu(gate) * up, down)
                value = value.to("cuda", dtype=hidden_states.dtype)
                stats["cpu_exec"] += 1
            output[token_id:token_id + 1] += weight * value
    return output


hooks = []
for i, mlp in enumerate(blocks):
    mlp.experts.hybrid_layer_id = i
    mlp.experts.forward = types.MethodType(hybrid_forward, mlp.experts)
    hooks.append(mlp.gate.register_forward_hook(router_hook(i)))


def run_mode(enabled):
    global prefetch_enabled, stats
    cache.reset()
    observed.clear()
    prefetch_enabled = enabled
    stats = {"predictions": 0, "skipped": 0, "gpu_exec": 0, "cpu_exec": 0}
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
    print("  Generated IDs:", result[0, inputs["input_ids"].shape[1]:].tolist())
    print("  Wall time (s):", round(elapsed, 3))
    print("  Demand hits / misses:", cache.hits, cache.misses)
    print("  Demand / prefetch loads:", cache.demand_loads, cache.prefetch_loads)
    print("  Useful / wasted prefetches:", cache.useful_prefetches, cache.wasted_prefetches)
    print("  Evictions:", cache.evictions)
    print("  Predictions / skipped:", stats["predictions"], stats["skipped"])
    print("  GPU / CPU expert executions:", stats["gpu_exec"], stats["cpu_exec"])
    print("  Host pinned-buffer staging (ms):", round(cache.staging_ms, 2))
    print("  GPU cache entries:", len(cache.entries), "/", CAPACITY)
    assert cache.hits + cache.misses == stats["gpu_exec"]
    assert stats["cpu_exec"] == 7 * stats["gpu_exec"]
    assert len(cache.entries) <= CAPACITY
    return result, elapsed


# Step 9B: warm up, then compare the same model in alternating order.
WARMUP_PAIRS = 2
MEASURED_PAIRS = 5
latencies = {False: [], True: []}
paired_deltas = []
reference_ids = None

for round_idx in range(WARMUP_PAIRS + MEASURED_PAIRS):
    order = (False, True) if round_idx % 2 == 0 else (True, False)
    pair = {}

    for enabled in order:
        # Keep the existing run's verbose diagnostics out of the timing log.
        # Redirected printing occurs after run_mode's measured region.
        with contextlib.redirect_stdout(io.StringIO()):
            result, elapsed = run_mode(enabled)

        token_ids = result[0].tolist()
        if reference_ids is None:
            reference_ids = token_ids
        assert token_ids == reference_ids, "Generated token IDs changed"

        pair[enabled] = elapsed
        if round_idx >= WARMUP_PAIRS:
            latencies[enabled].append(elapsed)

        print(
            f"Round {round_idx + 1} "
            f"({'warmup' if round_idx < WARMUP_PAIRS else 'measured'}), "
            f"prefetch {'ON' if enabled else 'OFF'}: "
            f"{elapsed:.3f}s, "
            f"hits={cache.hits}, misses={cache.misses}, "
            f"speculative_loads={cache.prefetch_loads}"
        )

    if round_idx >= WARMUP_PAIRS:
        paired_deltas.append(pair[True] - pair[False])

median_off = statistics.median(latencies[False])
median_on = statistics.median(latencies[True])

print("\nStep 9B repeated benchmark:")
print("Predictor:", PREFETCH_PREDICTOR)
print("\nPrompt:", PROMPT)
print("Maximum new tokens:", MAX_NEW_TOKENS)
print("Warmup pairs:", WARMUP_PAIRS)
print("Measured pairs:", MEASURED_PAIRS)
print("Prefetch OFF median (s):", round(median_off, 3))
print("Prefetch ON median (s):", round(median_on, 3))
print("Median difference ON - OFF (s):", round(median_on - median_off, 3))
print("Change (%):", round(100 * (median_on / median_off - 1), 2))
print("OFF range (s):", [round(min(latencies[False]), 3), round(max(latencies[False]), 3)])
print("ON range (s):", [round(min(latencies[True]), 3), round(max(latencies[True]), 3)])
print("Paired differences ON - OFF (s):", [round(x, 3) for x in paired_deltas])
print("All generated token IDs identical:", True)
native_matches = native_ids == reference_ids

print("Native model matches hybrid:", native_matches)
print(
    "Native generated IDs:",
    native_ids[inputs["input_ids"].shape[1]:],
)
print(
    "Hybrid generated IDs:",
    reference_ids[inputs["input_ids"].shape[1]:],
)

assert all(mlp.experts.gate_up_proj.device.type == "cpu" for mlp in blocks)
for hook in hooks:
    hook.remove()
print("\nStep 9B repeated integrated benchmark PASSED")
