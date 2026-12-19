import json

import numpy as np
import torch

from polymer_chembert.config import TARGETS, ModelConfig, TrainConfig
from polymer_chembert.data import MaskedRobustScaler, PolymerDataset, collate_batch
from polymer_chembert.model import ChemBERTRegressor, load_checkpoint, save_checkpoint
from polymer_chembert.predict import predict_smiles
from polymer_chembert.search import run_search
from polymer_chembert.train import run_cv

FAST = TrainConfig(epochs=2, batch_size=8, learning_rate=1e-3, patience=5, folds=2, device="cpu")


def test_checkpoint_round_trip_rebuilds_tuned_architecture(tmp_path, encoder_factory, tokenizer, polymer_df):
    cfg = ModelConfig(regression_layers=3, hidden_size=24, dropout=0.2, freeze_layers="first_1")
    model = ChemBERTRegressor(encoder_factory(), cfg).eval()
    y = polymer_df[list(TARGETS)].to_numpy()
    scaler = MaskedRobustScaler().fit(y)
    path = tmp_path / "fold_0.pt"
    save_checkpoint(path, model, scaler, np.ones(len(TARGETS)), {"fold": 0})

    payload = torch.load(path, weights_only=True)
    assert payload["model_config"]["regression_layers"] == 3
    assert json.loads(payload["encoder_config_json"])["num_hidden_layers"] == 4

    loaded, loaded_scaler, _ = load_checkpoint(path)
    batch = collate_batch(PolymerDataset(polymer_df["SMILES"], None, tokenizer, 48), tokenizer.pad_token_id)
    with torch.no_grad():
        expected = model(batch["input_ids"], batch["attention_mask"])
        actual = loaded(batch["input_ids"], batch["attention_mask"])
    torch.testing.assert_close(actual, expected)
    np.testing.assert_array_equal(loaded_scaler.scale, scaler.scale)


def test_cv_training_writes_loadable_fold_checkpoints(tmp_path, encoder_factory, tokenizer, polymer_df):
    results = run_cv(polymer_df, tokenizer, encoder_factory, ModelConfig(hidden_size=24), FAST, out_dir=tmp_path)

    assert [r.fold for r in results] == [0, 1]
    assert all(np.isfinite(r.val_wmae) and 1 <= r.best_epoch <= FAST.epochs for r in results)
    checkpoints = sorted(tmp_path.glob("fold_*.pt"))
    assert len(checkpoints) == 2
    preds = predict_smiles(checkpoints, tokenizer, ["*CC(*)C*", "*c1ccccc1*"])
    assert preds.shape == (2, len(TARGETS)) and np.isfinite(preds).all()


def test_search_runs_requested_trials_and_applies_freezing(encoder_factory, tokenizer, polymer_df):
    base_train = TrainConfig(epochs=1, folds=1, device="cpu")
    study = run_search(
        polymer_df, tokenizer, encoder_factory, ModelConfig(), base_train,
        n_trials=3, freeze_choices=("all_bert", "first_2"),
    )
    assert len(study.trials) == 3
    for trial in study.trials:
        params = trial.params
        cfg = ModelConfig(
            regression_layers=params["regression_layers"],
            hidden_size=params.get("hidden_size", ModelConfig().hidden_size),
            freeze_layers=params["freeze_layers"],
        )
        expected = ChemBERTRegressor(encoder_factory(), cfg).trainable_parameters()
        assert trial.user_attrs["trainable_params"] == expected
