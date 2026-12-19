"""Training loop with masked loss, early stopping on validation wMAE, and K-fold CV."""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedModel

from .config import (
    TARGETS,
    ModelConfig,
    TrainConfig,
    add_dataclass_args,
    dataclass_from_args,
)
from .data import MaskedRobustScaler, PolymerDataset, collate_batch, load_frame, make_splits
from .losses import MaskedWMAEAugmentedLoss
from .metrics import masked_wmae, per_target_mae, wmae_weights
from .model import ChemBERTRegressor, predict_scaled, pretrained_factory, save_checkpoint

logger = logging.getLogger(__name__)

EpochCallback = Callable[[int, int, float], None]


@dataclass
class FoldResult:
    fold: int
    best_epoch: int
    val_wmae: float
    val_mae: list[float]
    trainable_params: int


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _format_mae(mae: np.ndarray) -> str:
    return " ".join(f"{t}={v:.4g}" for t, v in zip(TARGETS, mae))


def _train_epoch(model, loader, criterion, optimizer, params, grad_clip, device) -> float:
    model.train()
    total, seen = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        preds = model(batch["input_ids"], batch["attention_mask"])
        loss, _, _ = criterion(preds, batch["targets"], batch["mask"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        optimizer.step()
        total += loss.item() * len(preds)
        seen += len(preds)
    return total / seen


def fit_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    tokenizer,
    encoder_factory: Callable[[], PreTrainedModel],
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    fold: int = 0,
    out_dir: Path | None = None,
    on_epoch: EpochCallback | None = None,
) -> FoldResult:
    """Train one split. Scaler and wMAE weights are fit on the training rows only."""
    seed_everything(train_cfg.seed + fold)
    device = resolve_device(train_cfg.device)
    y_train = train_df[list(TARGETS)].to_numpy(dtype=np.float64)
    y_val = val_df[list(TARGETS)].to_numpy(dtype=np.float64)
    scaler = MaskedRobustScaler().fit(y_train)
    weights = wmae_weights(y_train)
    logger.info("Fold %d wMAE weights %s", fold, _format_mae(weights))

    model = ChemBERTRegressor(encoder_factory(), model_cfg).to(device)
    trainable = model.trainable_parameters()
    logger.info("Fold %d trainable parameters %d", fold, trainable)

    collate = partial(collate_batch, pad_token_id=tokenizer.pad_token_id)
    train_ds = PolymerDataset(train_df["SMILES"], scaler.transform(y_train), tokenizer, model.max_length)
    val_ds = PolymerDataset(val_df["SMILES"], None, tokenizer, model.max_length)
    generator = torch.Generator().manual_seed(train_cfg.seed + fold)
    train_loader = DataLoader(
        train_ds, batch_size=train_cfg.batch_size, shuffle=True, collate_fn=collate, generator=generator
    )
    val_loader = DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False, collate_fn=collate)

    criterion = MaskedWMAEAugmentedLoss(scaler.scale, weights, train_cfg.wmae_alpha).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(1, train_cfg.patience // 2)
    )

    best_wmae, best_epoch, best_mae, best_state, stale = float("inf"), 0, None, None, 0
    for epoch in range(1, train_cfg.epochs + 1):
        train_loss = _train_epoch(
            model, train_loader, criterion, optimizer, params, train_cfg.grad_clip, device
        )
        pred = scaler.inverse_transform(predict_scaled(model, val_loader, device))
        val_wmae = masked_wmae(y_val, pred, weights)
        mae = per_target_mae(y_val, pred)
        scheduler.step(val_wmae)
        logger.info(
            "Fold %d epoch %d train_loss %.4f val_wmae %.5f | MAE %s",
            fold, epoch, train_loss, val_wmae, _format_mae(mae),
        )
        if on_epoch is not None:
            on_epoch(fold, epoch, val_wmae)
        if val_wmae < best_wmae:
            best_wmae, best_epoch, best_mae, stale = val_wmae, epoch, mae, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= train_cfg.patience:
                logger.info("Fold %d early stop at epoch %d", fold, epoch)
                break

    model.load_state_dict(best_state)
    if out_dir is not None:
        extra = {"fold": fold, "best_epoch": best_epoch, "val_wmae": best_wmae}
        save_checkpoint(out_dir / f"fold_{fold}.pt", model, scaler, weights, extra)
    return FoldResult(fold, best_epoch, best_wmae, [float(v) for v in best_mae], trainable)


def run_cv(
    df: pd.DataFrame,
    tokenizer,
    encoder_factory: Callable[[], PreTrainedModel],
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    out_dir: Path | None = None,
    on_epoch: EpochCallback | None = None,
) -> list[FoldResult]:
    """Single split when train_cfg.folds <= 1, otherwise K-fold cross-validation."""
    splits = make_splits(len(df), train_cfg.folds, train_cfg.val_fraction, train_cfg.seed)
    results = [
        fit_fold(
            df.iloc[tr], df.iloc[va], tokenizer, encoder_factory, model_cfg, train_cfg,
            fold=fold, out_dir=out_dir, on_epoch=on_epoch,
        )
        for fold, (tr, va) in enumerate(splits)
    ]
    scores = np.array([r.val_wmae for r in results])
    logger.info("CV wMAE %.5f +/- %.5f over %d fold(s)", scores.mean(), scores.std(), len(scores))
    return results


def train_and_save(
    df: pd.DataFrame, model_cfg: ModelConfig, train_cfg: TrainConfig, out_dir: Path
) -> list[FoldResult]:
    """Run CV with the pretrained encoder and write checkpoints, tokenizer and a summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_cfg.model_name)
    tokenizer.save_pretrained(out_dir / "tokenizer")
    results = run_cv(df, tokenizer, pretrained_factory(model_cfg.model_name), model_cfg, train_cfg, out_dir)
    summary = {
        "model_config": asdict(model_cfg),
        "train_config": asdict(train_cfg),
        "folds": [asdict(r) for r in results],
        "cv_wmae": float(np.mean([r.val_wmae for r in results])),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return results


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ChemBERT on polymer properties.")
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    add_dataclass_args(parser, ModelConfig)
    add_dataclass_args(parser, TrainConfig)
    args = parser.parse_args(argv)
    configure_logging()
    train_and_save(
        load_frame(args.train_csv),
        dataclass_from_args(ModelConfig, args),
        dataclass_from_args(TrainConfig, args),
        args.out_dir,
    )


if __name__ == "__main__":
    main()
