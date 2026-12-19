"""Predict test SMILES with one or more fold checkpoints and write a submission CSV."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .config import TARGETS
from .data import PolymerDataset, collate_batch
from .model import load_checkpoint, predict_scaled
from .train import configure_logging, resolve_device

logger = logging.getLogger(__name__)


def predict_smiles(
    checkpoints: Sequence[Path], tokenizer, smiles: Sequence[str], batch_size: int = 64, device: str = "cpu"
) -> np.ndarray:
    """Average physical-unit predictions over all checkpoints, shape (len(smiles), K)."""
    if not checkpoints:
        raise ValueError("No checkpoints given")
    dev = resolve_device(device)
    collate = partial(collate_batch, pad_token_id=tokenizer.pad_token_id)
    preds = []
    for path in checkpoints:
        model, scaler, _ = load_checkpoint(path, dev)
        dataset = PolymerDataset(smiles, None, tokenizer, model.max_length)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
        preds.append(scaler.inverse_transform(predict_scaled(model, loader, dev)))
        logger.info("Predicted %d rows with %s", len(dataset), path)
    return np.mean(preds, axis=0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write a submission CSV from trained checkpoints.")
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="Directory with fold_*.pt and tokenizer/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    configure_logging()

    test_df = pd.read_csv(args.test_csv)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir / "tokenizer")
    checkpoints = sorted(args.model_dir.glob("fold_*.pt"))
    preds = predict_smiles(checkpoints, tokenizer, test_df["SMILES"], args.batch_size, args.device)
    submission = pd.DataFrame(preds, columns=list(TARGETS))
    submission.insert(0, "id", test_df["id"].to_numpy())
    submission.to_csv(args.output, index=False)
    logger.info("Wrote %d predictions to %s", len(submission), args.output)


if __name__ == "__main__":
    main()
