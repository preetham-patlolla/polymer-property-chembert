import numpy as np
import pytest
import torch

from polymer_chembert.config import TARGETS, ModelConfig, parse_freeze_spec
from polymer_chembert.data import MaskedRobustScaler, PolymerDataset, collate_batch, make_splits
from polymer_chembert.model import ChemBERTRegressor, build_head

nan = np.nan


def test_scaler_ignores_nan_and_round_trips():
    y = np.array([[1.0, nan], [3.0, 10.0], [5.0, 30.0], [nan, 20.0], [9.0, nan]])
    scaler = MaskedRobustScaler(["a", "b"]).fit(y)
    np.testing.assert_allclose(scaler.center, [4.0, 20.0])
    np.testing.assert_allclose(scaler.scale, [np.subtract(*np.percentile([1, 3, 5, 9], [75, 25])), 10.0])

    restored = MaskedRobustScaler.from_state_dict(scaler.state_dict())
    back = restored.inverse_transform(scaler.transform(y))
    np.testing.assert_allclose(back, y)
    assert np.array_equal(np.isnan(back), np.isnan(y))


def test_scaler_rejects_unobserved_column():
    with pytest.raises(ValueError):
        MaskedRobustScaler(["a", "b"]).fit(np.array([[1.0, nan], [2.0, nan]]))


def test_collate_pads_to_longest_in_batch(tokenizer):
    smiles = ["*C*", "*CC(=O)O*", "*c1ccccc1*"]
    targets = np.array([[1.0, nan, nan, nan, nan], [nan, 0.3, nan, nan, nan], [2.0, 0.4, nan, 1.1, nan]])
    dataset = PolymerDataset(smiles, targets, tokenizer, max_length=48)
    batch = collate_batch([dataset[0], dataset[1]], pad_token_id=tokenizer.pad_token_id)

    lengths = [len(s) + 1 for s in smiles[:2]]
    assert batch["input_ids"].shape == (2, max(lengths))
    assert batch["attention_mask"].sum(dim=1).tolist() == lengths
    assert (batch["input_ids"][batch["attention_mask"] == 0] == tokenizer.pad_token_id).all()
    assert batch["mask"].tolist()[0] == [True, False, False, False, False]
    assert not torch.isnan(batch["targets"]).any()


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("none", (False, [])),
        ("embeddings", (True, [])),
        ("all_bert", (True, [0, 1, 2, 3])),
        ("first_2", (False, [0, 1])),
        ("last_1", (False, [3])),
        ("3, 0", (False, [0, 3])),
    ],
)
def test_parse_freeze_spec(spec, expected):
    assert parse_freeze_spec(spec, 4) == expected


@pytest.mark.parametrize("spec", ["first_0", "last_5", "7", "middle"])
def test_parse_freeze_spec_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        parse_freeze_spec(spec, 4)


def _frozen_layers(model):
    return [i for i, layer in enumerate(model.encoder.encoder.layer) if not any(p.requires_grad for p in layer.parameters())]


def test_freezing_applies_to_encoder_only(encoder_factory):
    model = ChemBERTRegressor(encoder_factory(), ModelConfig(freeze_layers="first_2"))
    assert _frozen_layers(model) == [0, 1]
    assert all(p.requires_grad for p in model.encoder.embeddings.parameters())

    model = ChemBERTRegressor(encoder_factory(), ModelConfig(freeze_layers="embeddings"))
    assert _frozen_layers(model) == []
    assert not any(p.requires_grad for p in model.encoder.embeddings.parameters())

    model = ChemBERTRegressor(encoder_factory(), ModelConfig(freeze_layers="all_bert"))
    head_params = sum(p.numel() for p in model.head.parameters())
    assert model.trainable_parameters() == head_params


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_head_depth_and_output_shape(layers, encoder_factory, tokenizer):
    cfg = ModelConfig(regression_layers=layers, hidden_size=24, dropout=0.0)
    head = build_head(16, cfg)
    assert sum(isinstance(m, torch.nn.Linear) for m in head) == layers

    model = ChemBERTRegressor(encoder_factory(), cfg)
    batch = collate_batch(PolymerDataset(["*CC*", "*O*"], None, tokenizer, 48), tokenizer.pad_token_id)
    assert model(batch["input_ids"], batch["attention_mask"]).shape == (2, len(TARGETS))


def test_max_length_is_capped_by_position_embeddings(encoder_factory):
    model = ChemBERTRegressor(encoder_factory(), ModelConfig(max_length=512))
    assert model.max_length == 48


@pytest.mark.parametrize("folds", [1, 3])
def test_splits_are_disjoint_and_cover_rows(folds):
    splits = make_splits(20, folds, 0.25, seed=0)
    assert len(splits) == folds
    for train_idx, val_idx in splits:
        assert not set(train_idx) & set(val_idx)
        assert sorted([*train_idx, *val_idx]) == list(range(20))
    if folds > 1:
        assert sorted(np.concatenate([v for _, v in splits]).tolist()) == list(range(20))
