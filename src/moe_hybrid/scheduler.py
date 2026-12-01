
import os

MODE = os.getenv("MOE_SCHEDULER", "fixed")
GPU_COUNTS = {"fixed": 1, "gpu4": 4, "gpu6": 6, "gpu8": 8}

if MODE not in GPU_COUNTS:
    raise ValueError(f"Unknown scheduler: {MODE}")

def should_run_on_gpu(rank, key, cache, is_decode):
    return rank < GPU_COUNTS[MODE]
