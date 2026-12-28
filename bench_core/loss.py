"""Loss and metrics."""
from __future__ import annotations

import torch
from torch.nn import functional as F
from .interfaces import LossResult
from .codec import TOKEN_BINS, TOKEN_START


class MaskedCrossEntropy:
    loss_metric_names = ("feature_loss", "total_loss", "base_loss", "cond_loss")

    def __init__(self, layout):
        self.layout = layout

    def compute(self, ctx, output):
        logits, mask = output.logits.float(), ctx.mask_indices
        expected = self.layout.sha256
        if (output.metadata.get("layout_sha256") != expected
                or logits.shape[-1] != TOKEN_BINS or ctx.token_ids.shape[1] != self.layout.block_size
                or torch.any(mask[:, :self.layout.prefix]) or torch.any(mask[:, self.layout.seq_length:])):
            raise ValueError("Loss input layout mismatch")
        labels = ctx.token_ids[mask] - TOKEN_START
        if torch.any((labels < 0) | (labels >= TOKEN_BINS)):
            raise ValueError("Label out of range")
        selected = logits if output.metadata.get("is_logits_masked_only") else logits[mask]
        if selected.shape != (int(mask.sum()), TOKEN_BINS):
            raise ValueError("Logits and labels do not align")
        per_sample = torch.zeros(len(mask), dtype=torch.float32, device=logits.device)
        if len(labels):
            probabilities = ctx.p_mask[mask].float()
            if torch.any(probabilities <= 0):
                raise ValueError("Expected positive p_mask values")
            weighted = F.cross_entropy(selected, labels, reduction="none") / probabilities
            per_sample.scatter_add_(0, mask.nonzero(as_tuple=True)[0], weighted)
        else:
            per_sample = per_sample + logits.sum() * 0
        normalized = per_sample / (self.layout.feature_dim + 1)
        value = normalized.mean()
        is_base = ctx.token_ids[:, 2] == self.layout.baseline_token
        metrics = {"loss": float(value.detach()), "feature_loss": float(value.detach()),
            "total_loss": float(value.detach()), "mask_rate": float(mask.float().mean()),
            "eligible_mask_rate": float(mask[:, self.layout.prefix:self.layout.seq_length].float().mean()),
            "eligible_features": float(self.layout.feature_dim), "base_fraction": float(is_base.float().mean())}
        weights = {}
        for name, flag in (("base_loss", is_base), ("cond_loss", ~is_base)):
            size = int(flag.sum())
            if size:
                metrics[name] = float(normalized.detach()[flag].mean())
                weights[name] = size
        return LossResult(value, metrics, metadata={"loss_metric_weights": weights})
