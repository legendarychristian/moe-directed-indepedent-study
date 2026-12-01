
import torch
import torch.nn.functional as F


class ExpertMapPredictor:
    def __init__(self, history_path, device="cpu"):
        data = torch.load(
            history_path,
            map_location="cpu",
            weights_only=True,
        )

        self.history = (
            data["expert_maps"]
            .float()
            .reshape(-1, 16, 64)
            .to(device)
        )

        self.prefixes = {
            n: F.normalize(
                self.history[:, :n].reshape(-1, n * 64),
                dim=-1,
            )
            for n in range(4, 16)
        }

        self.mean_map = self.history.mean(dim=0)
        self.mean_top1 = self.mean_map.argmax(dim=-1).tolist()

    def predict_topk(self, observed, known, method="nn", k=1):
        """
        Predict the `k` highest-ranked experts in layer `known`
        using routing probabilities from preceding layers.

        `observed[i]` may live on the CPU or the GPU; the search runs on the
        predictor's device. One device->host transfer returns the result.

        Returns:
            (predicted_expert_ids, cosine_similarity), ids best first
        """
        if method not in ("nn", "mean"):
            raise ValueError(f"Unknown predictor: {method}")

        prefixes = self.prefixes[known]
        query = F.normalize(
            torch.cat([
                observed[i] for i in range(known)
            ]).to(prefixes.device),
            dim=0,
        )

        similarities = prefixes @ query
        confidence, best_id = similarities.max(dim=0)

        if method == "nn":
            expert_map = self.history[best_id, known]
        else:
            expert_map = self.mean_map[known]
        # Stable sort: ties resolve to the lowest expert id, as argmax does, so k=1
        # reproduces the original argmax predictor exactly.
        expert_ids = expert_map.sort(descending=True, stable=True).indices[:k]

        result = torch.cat([confidence.view(1), expert_ids.float()]).tolist()
        return [int(e) for e in result[1:]], result[0]

    def predict(self, observed, known, method="nn"):
        """Top-1 prediction: (predicted_expert_id, cosine_similarity)."""
        expert_ids, confidence = self.predict_topk(
            observed, known, method=method, k=1
        )
        return expert_ids[0], confidence
