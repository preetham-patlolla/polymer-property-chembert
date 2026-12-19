"""Optuna hyperparameter search over optimizer, loss, head and freezing settings."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from transformers import AutoTokenizer, PreTrainedModel

from .config import ModelConfig, TrainConfig, add_dataclass_args, dataclass_from_args
from .data import load_frame
from .model import pretrained_factory
from .train import configure_logging, run_cv, train_and_save

logger = logging.getLogger(__name__)

FREEZE_CHOICES: tuple[str, ...] = ("none", "embeddings", "first_2", "first_4", "first_6")


def suggest_configs(
    trial: optuna.Trial,
    base_model: ModelConfig,
    base_train: TrainConfig,
    freeze_choices: Sequence[str] = FREEZE_CHOICES,
) -> tuple[ModelConfig, TrainConfig]:
    """Sample one configuration. hidden_size is only searched when the head has a hidden layer."""
    layers = trial.suggest_int("regression_layers", 1, 3)
    hidden = trial.suggest_categorical("hidden_size", [128, 256, 512]) if layers > 1 else base_model.hidden_size
    model_cfg = replace(
        base_model,
        regression_layers=layers,
        hidden_size=hidden,
        dropout=trial.suggest_float("dropout", 0.0, 0.4),
        freeze_layers=trial.suggest_categorical("freeze_layers", list(freeze_choices)),
    )
    train_cfg = replace(
        base_train,
        learning_rate=trial.suggest_float("learning_rate", 1e-5, 3e-4, log=True),
        batch_size=trial.suggest_categorical("batch_size", [16, 32, 64]),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        wmae_alpha=trial.suggest_float("wmae_alpha", 0.0, 1.0),
    )
    return model_cfg, train_cfg


def run_search(
    df: pd.DataFrame,
    tokenizer,
    encoder_factory: Callable[[], PreTrainedModel],
    base_model: ModelConfig,
    base_train: TrainConfig,
    n_trials: int,
    timeout: float | None = None,
    freeze_choices: Sequence[str] = FREEZE_CHOICES,
) -> optuna.Study:
    """Minimize mean validation wMAE; every trial builds a fresh model from its own config."""

    def objective(trial: optuna.Trial) -> float:
        model_cfg, train_cfg = suggest_configs(trial, base_model, base_train, freeze_choices)

        def report(fold: int, epoch: int, score: float) -> None:
            trial.report(score, fold * train_cfg.epochs + epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        results = run_cv(df, tokenizer, encoder_factory, model_cfg, train_cfg, on_epoch=report)
        trial.set_user_attr("trainable_params", results[0].trainable_params)
        return float(np.mean([r.val_wmae for r in results]))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=base_train.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2),
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    return study


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Optuna search for ChemBERT polymer regression.")
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--timeout", type=float, default=None, help="Seconds")
    parser.add_argument("--retrain", action="store_true", help="Train and save the best config afterwards")
    add_dataclass_args(parser, ModelConfig)
    add_dataclass_args(parser, TrainConfig)
    args = parser.parse_args(argv)
    configure_logging()

    df = load_frame(args.train_csv)
    base_model = dataclass_from_args(ModelConfig, args)
    base_train = dataclass_from_args(TrainConfig, args)
    tokenizer = AutoTokenizer.from_pretrained(base_model.model_name)
    study = run_search(
        df, tokenizer, pretrained_factory(base_model.model_name), base_model, base_train,
        args.n_trials, args.timeout,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best = {"best_value": study.best_value, "best_params": study.best_params, "n_trials": len(study.trials)}
    (args.out_dir / "best_params.json").write_text(json.dumps(best, indent=2))
    logger.info("Best wMAE %.5f with %s", study.best_value, study.best_params)

    if args.retrain:
        fixed = optuna.trial.FixedTrial(study.best_params)
        model_cfg, train_cfg = suggest_configs(fixed, base_model, base_train)
        train_and_save(df, model_cfg, train_cfg, args.out_dir / "best_model")


if __name__ == "__main__":
    main()
