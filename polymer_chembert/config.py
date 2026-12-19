"""Configuration dataclasses, CLI helpers and freeze-spec parsing."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, fields

TARGETS: tuple[str, ...] = ("Tg", "FFV", "Tc", "Density", "Rg")
DEFAULT_MODEL_NAME = "jonghyunlee/ChemBERT_ChEMBL_pretrained"


@dataclass
class ModelConfig:
    """Architecture settings. Everything here is stored in checkpoints."""

    model_name: str = DEFAULT_MODEL_NAME
    hidden_size: int = 256
    regression_layers: int = 2
    dropout: float = 0.1
    freeze_layers: str = "none"
    max_length: int = 128


@dataclass
class TrainConfig:
    """Optimization and data-split settings."""

    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 5e-5
    weight_decay: float = 1e-4
    wmae_alpha: float = 0.5
    patience: int = 6
    grad_clip: float = 1.0
    folds: int = 1
    val_fraction: float = 0.2
    seed: int = 42
    device: str = "auto"


def add_dataclass_args(parser: argparse.ArgumentParser, cls: type) -> None:
    """Add one --flag per dataclass field, typed from its default value."""
    group = parser.add_argument_group(cls.__name__)
    for f in fields(cls):
        group.add_argument(
            "--" + f.name.replace("_", "-"), type=type(f.default), default=f.default
        )


def dataclass_from_args(cls: type, args: argparse.Namespace):
    return cls(**{f.name: getattr(args, f.name) for f in fields(cls)})


def parse_freeze_spec(spec: str, num_layers: int) -> tuple[bool, list[int]]:
    """Translate a freeze spec into (freeze_embeddings, encoder_layer_indices).

    Accepted specs: none, all_bert, embeddings, first_N, last_N, or a
    comma-separated list of layer indices such as 0,2,5.
    """
    text = spec.strip().lower()
    if text in ("", "none"):
        return False, []
    if text == "all_bert":
        return True, list(range(num_layers))
    if text == "embeddings":
        return True, []
    match = re.fullmatch(r"(first|last)_(\d+)", text)
    if match:
        n = int(match.group(2))
        if not 1 <= n <= num_layers:
            raise ValueError(f"{spec!r} needs 1 <= N <= {num_layers}")
        if match.group(1) == "first":
            return False, list(range(n))
        return False, list(range(num_layers - n, num_layers))
    try:
        indices = sorted({int(part) for part in text.split(",")})
    except ValueError as err:
        raise ValueError(f"Unknown freeze spec {spec!r}") from err
    bad = [i for i in indices if not 0 <= i < num_layers]
    if bad:
        raise ValueError(f"Layer indices {bad} out of range for {num_layers} layers")
    return False, indices
