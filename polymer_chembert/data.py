"""Data loading, NaN-aware target scaling, tokenized datasets and splits."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import TARGETS

logger = logging.getLogger(__name__)


def load_frame(path: str | Path, smiles_column: str = "SMILES") -> pd.DataFrame:
    """Read a training CSV and drop rows that have no observed target."""
    df = pd.read_csv(path)
    missing = [c for c in (smiles_column, *TARGETS) if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    observed = df[list(TARGETS)].notna().any(axis=1)
    if (~observed).any():
        logger.info("Dropping %d rows without any observed target", int((~observed).sum()))
    df = df.loc[observed].reset_index(drop=True)
    counts = df[list(TARGETS)].notna().sum().to_dict()
    logger.info("Loaded %d rows from %s, observed counts %s", len(df), path, counts)
    return df


class MaskedRobustScaler:
    """Per-column median / IQR scaler that ignores NaN when fitting.

    NaN entries pass through transform and inverse_transform unchanged.
    """

    def __init__(self, target_columns: Sequence[str] = TARGETS):
        self.target_columns = list(target_columns)
        self.center: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, y: np.ndarray) -> MaskedRobustScaler:
        y = np.asarray(y, dtype=np.float64)
        empty = [c for c, ok in zip(self.target_columns, (~np.isnan(y)).any(axis=0)) if not ok]
        if empty:
            raise ValueError(f"No observed values to fit scaler for {empty}")
        self.center = np.nanmedian(y, axis=0)
        q75, q25 = np.nanpercentile(y, [75, 25], axis=0)
        iqr = q75 - q25
        self.scale = np.where(iqr > 0, iqr, 1.0)
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        return (np.asarray(y, dtype=np.float64) - self.center) / self.scale

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=np.float64) * self.scale + self.center

    def state_dict(self) -> dict:
        return {
            "center": [float(v) for v in self.center],
            "scale": [float(v) for v in self.scale],
            "target_columns": list(self.target_columns),
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> MaskedRobustScaler:
        scaler = cls(state["target_columns"])
        scaler.center = np.asarray(state["center"], dtype=np.float64)
        scaler.scale = np.asarray(state["scale"], dtype=np.float64)
        return scaler


class PolymerDataset(Dataset):
    """SMILES tokenized once without padding, plus optional (scaled) targets with NaN."""

    def __init__(self, smiles: Sequence[str], targets: np.ndarray | None, tokenizer, max_length: int):
        texts = [str(s) for s in smiles]
        self.input_ids = tokenizer(texts, truncation=True, max_length=max_length)["input_ids"]
        self.targets = None
        if targets is not None:
            self.targets = torch.as_tensor(np.asarray(targets, dtype=np.float32))
            if len(self.targets) != len(texts):
                raise ValueError("targets and smiles have different lengths")

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict:
        item = {"input_ids": self.input_ids[idx]}
        if self.targets is not None:
            item["targets"] = self.targets[idx]
        return item


def collate_batch(batch: list[dict], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Pad to the longest sequence in the batch and split targets into values and mask."""
    lengths = [len(item["input_ids"]) for item in batch]
    input_ids = torch.full((len(batch), max(lengths)), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for row, (item, n) in enumerate(zip(batch, lengths)):
        input_ids[row, :n] = torch.as_tensor(item["input_ids"], dtype=torch.long)
        attention_mask[row, :n] = 1
    out = {"input_ids": input_ids, "attention_mask": attention_mask}
    if "targets" in batch[0]:
        targets = torch.stack([item["targets"] for item in batch])
        out["mask"] = ~torch.isnan(targets)
        out["targets"] = torch.nan_to_num(targets, nan=0.0)
    return out


def make_splits(
    n_rows: int, folds: int, val_fraction: float, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return (train_idx, val_idx) pairs: one random split if folds <= 1, else K folds."""
    order = np.random.default_rng(seed).permutation(n_rows)
    if folds <= 1:
        if not 0.0 < val_fraction < 1.0:
            raise ValueError("val_fraction must be in (0, 1)")
        n_val = max(1, int(round(n_rows * val_fraction)))
        return [(np.sort(order[n_val:]), np.sort(order[:n_val]))]
    if folds > n_rows:
        raise ValueError(f"Cannot make {folds} folds from {n_rows} rows")
    chunks = np.array_split(order, folds)
    return [
        (np.sort(np.concatenate(chunks[:i] + chunks[i + 1 :])), np.sort(chunks[i]))
        for i in range(folds)
    ]
