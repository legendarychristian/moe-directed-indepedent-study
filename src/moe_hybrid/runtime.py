"""Router observation and expert prefetch hooks."""

import os
import time
import torch

PROFILE_PREDICTIONS = os.getenv("MOE_PROFILE_PREDICTIONS", "0") == "1"
ROUTED_PER_TOKEN = 8  # OLMoE top-k


def make_router_hook(
    cache, predictor, observed, get_stats,
    get_prefetch_enabled, threshold, method, topk=1,
):
    def router_hook(layer_id):
        def hook(module, args, result):
            stats = get_stats()
            logits, _, _ = result
            if layer_id == 0:
                observed.clear()  # New forward / decode step.

            # Softmax once on the GPU; one device->host copy per layer carries both the
            # token-mean probabilities (MRS) and the last token's probabilities (profiling).
            probabilities = torch.softmax(logits.float(), dim=-1)
            observed[layer_id] = probabilities[-1]  # stays on the GPU for the predictor
            mean_cpu, last_cpu = torch.stack(
                [probabilities.mean(0), probabilities[-1]]
            ).cpu()
            cache.update_mrs(layer_id, mean_cpu)

            if PROFILE_PREDICTIONS:
                # Score a prediction only after its target-layer router runs.
                pending = stats.setdefault("_prediction_pending", {})
                candidate = pending.pop(layer_id, None)
                if candidate is not None:
                    expert_ids, accepted = candidate
                    actual_top1 = int(last_cpu.argmax())
                    routed = set(last_cpu.topk(ROUTED_PER_TOKEN).indices.tolist())
                    correct = int(expert_ids[0] == actual_top1)
                    in_routed = sum(e in routed for e in expert_ids)
                    stats["predictions_scored"] = stats.get("predictions_scored", 0) + 1
                    stats["top1_correct"] = stats.get("top1_correct", 0) + correct
                    stats["predicted_experts_scored"] = stats.get("predicted_experts_scored", 0) + len(expert_ids)
                    stats["predicted_in_routed"] = stats.get("predicted_in_routed", 0) + in_routed
                    if accepted:
                        stats["accepted_predictions"] = stats.get("accepted_predictions", 0) + 1
                        stats["accepted_correct"] = stats.get("accepted_correct", 0) + correct
                        stats["accepted_predicted_experts"] = stats.get("accepted_predicted_experts", 0) + len(expert_ids)
                        stats["accepted_in_routed"] = stats.get("accepted_in_routed", 0) + in_routed

            # Prefill has many tokens. Start prefetching on 1-token decode steps.
            if not get_prefetch_enabled() or logits.shape[0] != 1:
                return
            if not (3 <= layer_id < 15):
                return

            known = layer_id + 1
            lookup_start = time.perf_counter() if PROFILE_PREDICTIONS else None
            predicted_ids, confidence = predictor.predict_topk(
                observed, known, method=method, k=topk
            )
            if PROFILE_PREDICTIONS:
                stats["prediction_lookup_ms"] = (
                    stats.get("prediction_lookup_ms", 0.0)
                    + 1000 * (time.perf_counter() - lookup_start)
                )
                stats.setdefault("_prediction_pending", {})[known] = (
                    predicted_ids, confidence >= threshold
                )

            stats["predictions"] += 1

            if confidence < threshold:
                stats["skipped"] += 1
                return

            for expert_id in predicted_ids:  # best first
                cache.prefetch((known, expert_id))
        return hook
    return router_hook
