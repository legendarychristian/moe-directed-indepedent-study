"""Opt-in per-generation profiling. No extra dependencies; Linux + CUDA."""
import os
import threading
import torch

FLAGS = ("MOE_PROFILE_EXPERTS", "MOE_PROFILE_TRANSFERS", "MOE_PROFILE_PREDICTIONS")
PROFILE = any(os.getenv(k) == "1" for k in FLAGS)


def rss_bytes():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


class GenerationMemory:
    """RSS sampled every 10 ms; CUDA PyTorch allocator peaks are exact counters."""
    def __enter__(self):
        self.stop = threading.Event()
        self.error = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.rss_start = self.rss_peak = rss_bytes()
        self.gpu_start = torch.cuda.memory_allocated()
        self.worker = threading.Thread(target=self._sample, daemon=True)
        self.worker.start()
        return self

    def _sample(self):
        try:
            while not self.stop.wait(0.01):
                self.rss_peak = max(self.rss_peak, rss_bytes())
        except Exception as exc:
            self.error = exc

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        self.worker.join()
        if exc_type is not None:
            return False
        if self.error is not None:
            raise RuntimeError("RSS sampling failed") from self.error
        self.metrics = {
            "cpu_rss_start_bytes": self.rss_start,
            "cpu_rss_peak_sampled_bytes": max(self.rss_peak, rss_bytes()),
            "cpu_rss_sample_interval_ms": 10,
            "gpu_allocated_start_bytes": self.gpu_start,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        return False


def collect_profile(cache, stats):
    # generate() already synchronizes CUDA before it returns.
    def tagged(events, source):
        return sum(a.elapsed_time(b) for a, b, tag in events if tag == source)

    out = {k: getattr(cache, k) for k in (
        "weight_h2d_bytes", "demand_h2d_bytes", "prefetch_h2d_bytes",
        "eviction_wait_ms", "host_enqueue_ms",
    )}
    for source in ("demand", "prefetch"):
        out[source + "_weight_copy_ms"] = tagged(cache.copy_events, source)
        out[source + "_load_wait_ms"] = tagged(cache.load_wait_events, source)
    out["weight_copy_ms"] = out["demand_weight_copy_ms"] + out["prefetch_weight_copy_ms"]
    out["exposed_load_wait_ms"] = out["demand_load_wait_ms"] + out["prefetch_load_wait_ms"]
    out["gpu_expert_ms"] = sum(a.elapsed_time(b) for a, b in stats.get("gpu_expert_events", []))
    for key in ("cpu_expert_math_ms", "activation_d2h_call_ms", "activation_to_gpu_call_ms",
                "activation_d2h_bytes", "activation_h2d_source_bytes", "activation_h2d_destination_bytes",
                "prediction_lookup_ms", "predictions_scored", "top1_correct", "accepted_predictions", "accepted_correct",
                "predicted_experts_scored", "predicted_in_routed", "accepted_predicted_experts", "accepted_in_routed"):
        out[key] = stats.get(key, 0)
    n, a = out["predictions_scored"], out["accepted_predictions"]
    out["prediction_top1_accuracy"] = out["top1_correct"] / n if n else None
    out["prediction_gate_coverage"] = a / n if n else None
    out["accepted_prediction_accuracy"] = out["accepted_correct"] / a if a else None
    # Share of predicted experts that the token actually routed to (its top-8). For top-1
    # prediction this is "the predicted expert was used at all", looser than top1 accuracy.
    pe, ape = out["predicted_experts_scored"], out["accepted_predicted_experts"]
    out["prediction_routed_precision"] = out["predicted_in_routed"] / pe if pe else None
    out["accepted_routed_precision"] = out["accepted_in_routed"] / ape if ape else None
    out["unused_prefetches_at_end"] = sum(e["source"] == "prefetch" for e in cache.entries.values())
    if all(os.getenv(k) == "1" for k in FLAGS):
        assert len(cache.copy_events) == cache.demand_loads + cache.prefetch_loads
        # One GPU event per (expert, device) group; each group covers >= 1 (token, rank) pair.
        assert len(stats.get("gpu_expert_events", [])) <= stats["gpu_exec"]
        assert out["weight_h2d_bytes"] == out["demand_h2d_bytes"] + out["prefetch_h2d_bytes"]
        assert n == stats["predictions"] and a == n - stats["skipped"]
        assert cache.prefetch_loads == cache.useful_prefetches + cache.wasted_prefetches + out["unused_prefetches_at_end"]
    return out
