"""Masked MSE plus competition wMAE loss that is consistent across target scales."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class MaskedWMAEAugmentedLoss(nn.Module):
    """total = masked MSE (scaled units) + alpha * wMAE (physical units).

    Predictions and targets are in robust-scaled units. Because
    y_phys = y_scaled * scale + center, the physical absolute error equals
    |diff_scaled| * scale, so the wMAE term uses the physical-unit weights w_k
    directly and matches metrics.masked_wmae on the same batch.

    The MSE term averages squared errors over observed entries per target, then
    over targets present in the batch. Unobserved entries are removed with
    torch.where before any arithmetic, so NaN targets contribute zero gradient.
    """

    def __init__(self, target_scale: Sequence[float], wmae_weights: Sequence[float], alpha: float = 0.5):
        super().__init__()
        self.register_buffer("target_scale", torch.as_tensor(target_scale, dtype=torch.float64))
        self.register_buffer("wmae_weights", torch.as_tensor(wmae_weights, dtype=torch.float64))
        self.alpha = alpha

    def forward(
        self, preds: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = mask.bool()
        diff = torch.where(mask, preds - torch.nan_to_num(targets), torch.zeros_like(preds))
        counts = mask.sum(dim=0)
        per_target_mse = diff.pow(2).sum(dim=0) / counts.clamp(min=1)
        mse = per_target_mse.sum() / (counts > 0).sum().clamp(min=1)

        n_rows = mask.any(dim=1).sum().clamp(min=1)
        factor = (self.target_scale * self.wmae_weights).to(preds.dtype)
        wmae = (diff.abs() * factor).sum() / n_rows
        return mse + self.alpha * wmae, mse, wmae
