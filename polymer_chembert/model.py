"""ChemBERT encoder with an MLP regression head, layer freezing and safe checkpoints."""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, PreTrainedModel

from .config import TARGETS, ModelConfig, parse_freeze_spec
from .data import MaskedRobustScaler

logger = logging.getLogger(__name__)

CHECKPOINT_VERSION = 1


def build_head(in_features: int, cfg: ModelConfig) -> nn.Sequential:
    """MLP with regression_layers Linear layers; hidden layers use GELU and dropout."""
    if cfg.regression_layers < 1:
        raise ValueError("regression_layers must be >= 1")
    layers: list[nn.Module] = [nn.Dropout(cfg.dropout)]
    width = in_features
    for _ in range(cfg.regression_layers - 1):
        layers += [nn.Linear(width, cfg.hidden_size), nn.GELU(), nn.Dropout(cfg.dropout)]
        width = cfg.hidden_size
    layers.append(nn.Linear(width, len(TARGETS)))
    head = nn.Sequential(*layers)
    for module in head:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
    return head


def apply_freeze(encoder: PreTrainedModel, spec: str) -> None:
    """Freeze encoder parameters according to a spec (see config.parse_freeze_spec)."""
    if spec.strip().lower() == "all_bert":
        encoder.requires_grad_(False)
        return
    layers = encoder.encoder.layer
    freeze_embeddings, indices = parse_freeze_spec(spec, len(layers))
    if freeze_embeddings:
        encoder.embeddings.requires_grad_(False)
    for i in indices:
        layers[i].requires_grad_(False)


class ChemBERTRegressor(nn.Module):
    """Transformer encoder, first-token pooling, MLP head over all targets."""

    def __init__(self, encoder: PreTrainedModel, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = encoder
        apply_freeze(encoder, config.freeze_layers)
        self.head = build_head(encoder.config.hidden_size, config)

    @property
    def max_length(self) -> int:
        return min(self.config.max_length, self.encoder.config.max_position_embeddings)

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(hidden[:, 0])


def pretrained_factory(model_name: str) -> Callable[[], PreTrainedModel]:
    """Load pretrained weights once and hand out independent copies."""
    base = AutoModel.from_pretrained(model_name)
    return lambda: copy.deepcopy(base)


@torch.no_grad()
def predict_scaled(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    outputs = [
        model(batch["input_ids"].to(device), batch["attention_mask"].to(device)).cpu()
        for batch in loader
    ]
    return torch.cat(outputs).double().numpy()


def save_checkpoint(
    path: Path,
    model: ChemBERTRegressor,
    scaler: MaskedRobustScaler,
    weights: np.ndarray,
    extra: dict,
) -> None:
    """Write plain Python types and tensors only, so weights_only=True loading works."""
    payload = {
        "format_version": CHECKPOINT_VERSION,
        "model_state_dict": model.state_dict(),
        "model_config": asdict(model.config),
        "encoder_config_json": model.encoder.config.to_json_string(use_diff=False),
        "scaler": scaler.state_dict(),
        "wmae_weights": [float(w) for w in weights],
        **extra,
    }
    torch.save(payload, path)
    logger.info("Saved checkpoint %s", path)


def load_checkpoint(
    path: Path, device: str | torch.device = "cpu"
) -> tuple[ChemBERTRegressor, MaskedRobustScaler, dict]:
    """Rebuild the exact architecture from the checkpoint without downloading weights."""
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError(f"{path} has unsupported format {payload.get('format_version')}")
    encoder_config = AutoConfig.for_model(**json.loads(payload["encoder_config_json"]))
    encoder = AutoModel.from_config(encoder_config)
    model = ChemBERTRegressor(encoder, ModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["model_state_dict"])
    model.to(device).eval()
    scaler = MaskedRobustScaler.from_state_dict(payload["scaler"])
    if scaler.target_columns != list(TARGETS):
        raise ValueError(f"Checkpoint targets {scaler.target_columns} differ from {list(TARGETS)}")
    return model, scaler, payload
