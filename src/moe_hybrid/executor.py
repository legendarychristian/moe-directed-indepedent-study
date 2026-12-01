"""Hybrid CPU/GPU MoE expert execution, grouped by expert.

Each (token, top-k rank) pair is assigned to GPU or CPU by the scheduler, then
all pairs that share an (expert, device) are executed together: one cache
lookup / transfer and one batched matmul per group, instead of one per token.

Accounting is kept per (token, rank) pair, as before: stats["gpu_exec"] and
stats["cpu_exec"] count pairs, and cache.demand(key, accesses=n) counts n cache
accesses (one load at most, the rest hits).
"""

import os
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

from .scheduler import MODE, plan_decode_misses, should_run_on_gpu

CPU_BF16 = MODE == "misscpu"  # bf16 CPU math (no fp32 conversion); other modes unchanged

PROFILE_EXPERTS = os.getenv("MOE_PROFILE_EXPERTS", "0") == "1"


def _add(stats, key, value):
    stats[key] = stats.get(key, 0) + value


def make_hybrid_forward(cache, get_stats):
    def hybrid_forward(self, hidden_states, top_k_index, top_k_weights):
        stats = get_stats()
        layer_id = self.hybrid_layer_id
        num_tokens, top_k = top_k_index.shape
        is_decode = num_tokens == 1

        # Group (token, rank) pairs by (expert, device). One host sync for the indices.
        groups = defaultdict(lambda: ([], []))
        index_list = top_k_index.tolist()
        on_cpu = (plan_decode_misses(layer_id, index_list[0], cache)
                  if MODE == "misscpu" and is_decode else ())
        for token_id, experts in enumerate(index_list):
            for rank, expert_id in enumerate(experts):
                on_gpu = (expert_id not in on_cpu
                          and should_run_on_gpu(rank, (layer_id, expert_id), cache, is_decode))
                tokens, ranks = groups[(expert_id, on_gpu)]
                tokens.append(token_id)
                ranks.append(rank)

        # Hidden states go to the CPU only if some expert runs there.
        cpu_inputs = None
        if any(not on_gpu for _, on_gpu in groups):
            if PROFILE_EXPERTS:
                fp32_inputs = hidden_states.float()
                activation_start = time.perf_counter()
                cpu_inputs = fp32_inputs.cpu()
                _add(stats, "activation_d2h_call_ms", (time.perf_counter() - activation_start) * 1000.0)
                _add(stats, "activation_d2h_bytes", cpu_inputs.numel() * cpu_inputs.element_size())
                del fp32_inputs
            elif CPU_BF16:
                cpu_inputs = hidden_states.cpu()
            else:
                cpu_inputs = hidden_states.float().cpu()

        # values[t, r] = output of token t's rank-r expert, before the routing weight.
        values = torch.empty(
            (num_tokens, top_k, hidden_states.shape[-1]),
            dtype=hidden_states.dtype, device=hidden_states.device,
        )
        cpu_results = []
        ordered = sorted(groups.items(), key=lambda kv: not kv[0][1]) if CPU_BF16 else list(groups.items())
        # All groups' (token, rank) indices in one non-blocking upload. A per-group
        # torch.tensor(..., device="cuda") is a blocking copy that waits for the GPU.
        flat = [(t, r) for _, (tokens, ranks) in ordered for t, r in zip(tokens, ranks)]
        all_idx = torch.tensor(flat).T.contiguous().pin_memory().to(
            hidden_states.device, non_blocking=True)
        offset = 0
        for (expert_id, on_gpu), (tokens, ranks) in ordered:
            n = len(tokens)
            token_idx, rank_idx = all_idx[0, offset:offset + n], all_idx[1, offset:offset + n]
            offset += n
            if on_gpu:
                gate_up, down = cache.demand((layer_id, expert_id), accesses=n)
                if PROFILE_EXPERTS:
                    gpu_start = torch.cuda.Event(enable_timing=True)
                    gpu_end = torch.cuda.Event(enable_timing=True)
                    gpu_start.record()
                x = hidden_states[token_idx] if n < num_tokens else hidden_states
                gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
                value = F.linear(F.silu(gate) * up, down)
                if PROFILE_EXPERTS:
                    gpu_end.record()
                    stats.setdefault("gpu_expert_events", []).append((gpu_start, gpu_end))
                stats["gpu_exec"] += n
            else:
                cpu_start = time.perf_counter() if PROFILE_EXPERTS else None
                x = cpu_inputs[torch.tensor(tokens)]
                gate_up = self.gate_up_proj[expert_id]
                down = self.down_proj[expert_id]
                if not CPU_BF16:
                    gate_up, down = gate_up.float(), down.float()
                gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
                value = F.linear(F.silu(gate) * up, down)
                if PROFILE_EXPERTS:
                    _add(stats, "cpu_expert_math_ms", (time.perf_counter() - cpu_start) * 1000.0)
                    activation_start = time.perf_counter()
                    _add(stats, "activation_h2d_source_bytes", value.numel() * value.element_size())
                if CPU_BF16:
                    cpu_results.append((token_idx, rank_idx, value))
                    stats["cpu_exec"] += n
                    continue
                value = value.to("cuda", dtype=hidden_states.dtype)
                if PROFILE_EXPERTS:
                    _add(stats, "activation_h2d_destination_bytes", value.numel() * value.element_size())
                    _add(stats, "activation_to_gpu_call_ms", (time.perf_counter() - activation_start) * 1000.0)
                stats["cpu_exec"] += n
            values[token_idx, rank_idx] = value

        if cpu_results:
            moved = torch.cat([v for _, _, v in cpu_results]).to(hidden_states.device)
            values[torch.cat([t for t, _, _ in cpu_results]),
                   torch.cat([r for _, r, _ in cpu_results])] = moved

        # This layer's demand loads are enqueued; now the next layer's prefetches.
        cache.flush_prefetches()

        # Weighted sum in rank order, the same accumulation order as the per-token loop.
        output = torch.zeros_like(hidden_states)
        weights = top_k_weights.to(hidden_states.dtype)
        for rank in range(top_k):
            output += weights[:, rank, None] * values[:, rank]
        return output

    return hybrid_forward
