"""Competition wMAE (Open Polymer Challenge, arXiv:2512.08896, Eq. 1 and 2) on masked targets.

All functions take arrays of shape (rows, K) in physical units, with NaN for
unobserved labels.
"""

from __future__ import annotations

import numpy as np


def wmae_weights(y_train: np.ndarray) -> np.ndarray:
    """Per-target weights from observed training labels only.

    w_k = (1 / r_k) * (K * sqrt(1 / n_k) / sum_j sqrt(1 / n_j)), where n_k is the
    number of observed values and r_k = max - min of the observed values.
    """
    y = np.asarray(y_train, dtype=np.float64)
    n = (~np.isnan(y)).sum(axis=0)
    if (n == 0).any():
        raise ValueError(f"Targets at columns {np.flatnonzero(n == 0).tolist()} have no labels")
    r = np.nanmax(y, axis=0) - np.nanmin(y, axis=0)
    if (r <= 0).any():
        raise ValueError(f"Targets at columns {np.flatnonzero(r <= 0).tolist()} have zero range")
    inv_sqrt_n = np.sqrt(1.0 / n)
    return (1.0 / r) * (y.shape[1] * inv_sqrt_n / inv_sqrt_n.sum())


def masked_wmae(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float:
    """Sum of w_k * |y - y_hat| over observed entries, divided by the number of
    rows that have at least one observed label."""
    y_true = np.asarray(y_true, dtype=np.float64)
    observed = ~np.isnan(y_true)
    n_rows = int(observed.any(axis=1).sum())
    if n_rows == 0:
        raise ValueError("No observed labels to evaluate")
    err = np.where(observed, np.abs(np.nan_to_num(y_true) - y_pred), 0.0)
    return float((err * np.asarray(weights)).sum() / n_rows)


def per_target_mae(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Masked MAE for each target; NaN for targets with no observed label."""
    y_true = np.asarray(y_true, dtype=np.float64)
    observed = ~np.isnan(y_true)
    err = np.where(observed, np.abs(np.nan_to_num(y_true) - y_pred), 0.0).sum(axis=0)
    counts = observed.sum(axis=0)
    return np.divide(err, counts, out=np.full(err.shape, np.nan), where=counts > 0)
