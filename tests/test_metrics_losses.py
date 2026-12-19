import math

import numpy as np
import pytest
import torch

from polymer_chembert.data import MaskedRobustScaler
from polymer_chembert.losses import MaskedWMAEAugmentedLoss
from polymer_chembert.metrics import masked_wmae, per_target_mae, wmae_weights

nan = np.nan


def test_wmae_weights_match_formula_on_observed_values():
    y = np.array([[0.0, 1.0], [10.0, nan], [nan, 3.0], [5.0, nan]])
    # Target 0: n=3, r=10. Target 1: n=2, r=2. K=2.
    s = math.sqrt(1 / 3) + math.sqrt(1 / 2)
    expected = [(1 / 10) * 2 * math.sqrt(1 / 3) / s, (1 / 2) * 2 * math.sqrt(1 / 2) / s]
    np.testing.assert_allclose(wmae_weights(y), expected, rtol=1e-12)


@pytest.mark.parametrize("bad", [[[1.0, nan], [2.0, nan]], [[1.0, 4.0], [2.0, 4.0]]])
def test_wmae_weights_reject_empty_or_constant_targets(bad):
    with pytest.raises(ValueError):
        wmae_weights(np.array(bad))


def test_masked_wmae_sums_observed_errors_over_labeled_rows():
    y_true = np.array([[1.0, nan], [nan, 4.0], [3.0, 5.0], [nan, nan]])
    y_pred = np.array([[2.0, 100.0], [100.0, 2.0], [3.0, 8.0], [100.0, 100.0]])
    w = np.array([0.5, 2.0])
    # Observed errors: 1 (t0), 2 (t1), 0 (t0), 3 (t1); 3 rows have labels.
    expected = (0.5 * 1 + 2.0 * 2 + 0.5 * 0 + 2.0 * 3) / 3
    assert masked_wmae(y_true, y_pred, w) == pytest.approx(expected)
    np.testing.assert_allclose(per_target_mae(y_true, y_pred), [0.5, 2.5])


def test_per_target_mae_is_nan_for_unobserved_target():
    mae = per_target_mae(np.array([[1.0, nan]]), np.array([[2.0, 0.0]]))
    assert mae[0] == 1.0 and np.isnan(mae[1])


def _batch(seed=0):
    rng = np.random.default_rng(seed)
    y_phys = rng.normal([200.0, 0.4, 0.3, 1.1, 15.0], [80.0, 0.05, 0.1, 0.2, 4.0], size=(32, 5))
    y_phys[rng.random(y_phys.shape) < 0.5] = nan
    y_phys[np.arange(32), rng.integers(0, 5, 32)] = rng.normal(1.0, 0.1, 32)
    scaler = MaskedRobustScaler().fit(y_phys)
    preds_scaled = rng.normal(size=y_phys.shape)
    return y_phys, scaler, preds_scaled


@pytest.mark.parametrize("drop_tg", [False, True])
def test_loss_wmae_term_equals_competition_metric(drop_tg):
    y_phys, scaler, preds_scaled = _batch()
    weights = wmae_weights(y_phys)
    if drop_tg:  # a batch with no Tg labels, scaler and weights still from training data
        y_phys = y_phys.copy()
        y_phys[:, 0] = nan
        keep = ~np.isnan(y_phys).all(axis=1)
        y_phys, preds_scaled = y_phys[keep], preds_scaled[keep]
    y_scaled = scaler.transform(y_phys)
    mask = torch.as_tensor(~np.isnan(y_scaled))
    loss_fn = MaskedWMAEAugmentedLoss(scaler.scale, weights, alpha=0.3)
    total, mse, wmae = loss_fn(torch.as_tensor(preds_scaled), torch.as_tensor(y_scaled), mask)

    expected = masked_wmae(y_phys, scaler.inverse_transform(preds_scaled), weights)
    assert wmae.item() == pytest.approx(expected, rel=1e-12)
    assert torch.isfinite(total) and total.item() == pytest.approx(mse.item() + 0.3 * wmae.item())


def test_nan_targets_give_zero_gradient():
    y_phys, scaler, preds_scaled = _batch(seed=1)
    y_scaled = torch.as_tensor(scaler.transform(y_phys), dtype=torch.float32)
    mask = ~torch.isnan(y_scaled)
    preds = torch.tensor(preds_scaled, dtype=torch.float32, requires_grad=True)
    loss_fn = MaskedWMAEAugmentedLoss(scaler.scale, wmae_weights(y_phys))
    total, _, _ = loss_fn(preds, y_scaled, mask)
    total.backward()

    assert torch.isfinite(preds.grad).all()
    assert (preds.grad[~mask] == 0).all()
    assert (preds.grad[mask] != 0).any()
