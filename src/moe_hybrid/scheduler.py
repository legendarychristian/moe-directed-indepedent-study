import math
import os

MODE = os.getenv("MOE_SCHEDULER", "fixed")
# misscpu: like gpu8, except that in decode some uncached experts run on the CPU
# instead of being copied over PCIe (see plan_decode_misses).
GPU_COUNTS = {"fixed": 1, "gpu4": 4, "gpu6": 6, "gpu8": 8, "misscpu": 8}
# Share of a decode step's cache misses that are still loaded to the GPU (highest MRS first).
MISS_GPU_SHARE = float(os.getenv("MOE_MISS_GPU_SHARE", "0.34"))

if MODE not in GPU_COUNTS:
    raise ValueError(f"Unknown scheduler: {MODE}")

def should_run_on_gpu(rank, key, cache, is_decode):
    return rank < GPU_COUNTS[MODE]

def plan_decode_misses(layer_id, expert_ids, cache):
    """misscpu, decode only: the uncached experts of this layer that run on the CPU.

    Cached experts stay on the GPU. Of the misses, the top MISS_GPU_SHARE by MRS score
    are loaded to the GPU (and cached); the rest are computed on the CPU in bf16, while
    those copies are in flight.
    """
    misses = [e for e in dict.fromkeys(expert_ids) if (layer_id, e) not in cache.entries]
    misses.sort(key=lambda e: cache.priorities[layer_id, e], reverse=True)
    n_gpu = math.ceil(len(misses) * MISS_GPU_SHARE)
    return set(misses[n_gpu:])
