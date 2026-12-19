"""Offline fixtures: a character tokenizer and a tiny BERT encoder."""

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertModel

from polymer_chembert.config import TARGETS

ALPHABET = "*()[]=#@+-/\\.%0123456789BCFHILNOPSbcilnops"


class CharTokenizer:
    """Minimal stand-in for a Hugging Face tokenizer: [CLS] + one id per character."""

    pad_token_id = 0
    cls_token_id = 1
    unk_token_id = 2

    def __init__(self):
        self.vocab = {ch: i + 3 for i, ch in enumerate(ALPHABET)}
        self.vocab_size = len(self.vocab) + 3

    def __call__(self, texts, truncation=True, max_length=None):
        ids = [[self.cls_token_id] + [self.vocab.get(ch, self.unk_token_id) for ch in t] for t in texts]
        if truncation and max_length is not None:
            ids = [seq[:max_length] for seq in ids]
        return {"input_ids": ids}


def tiny_bert(num_layers: int = 4) -> BertModel:
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=CharTokenizer().vocab_size,
        hidden_size=16,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=48,
        pad_token_id=0,
    )
    return BertModel(config)


@pytest.fixture
def tokenizer():
    return CharTokenizer()


@pytest.fixture
def encoder_factory():
    return tiny_bert


@pytest.fixture
def polymer_df():
    """24 synthetic polymers with sparse targets; every row has at least one label."""
    rng = np.random.default_rng(0)
    smiles = ["*" + "".join(rng.choice(list("CCCNOc1()="), size=rng.integers(4, 30))) + "*" for _ in range(24)]
    values = rng.normal(loc=[100.0, 0.35, 0.25, 1.0, 16.0], scale=[50.0, 0.05, 0.05, 0.1, 3.0], size=(24, 5))
    observed = rng.random((24, 5)) < 0.6
    observed[np.arange(24), rng.integers(0, 5, size=24)] = True
    df = pd.DataFrame(np.where(observed, values, np.nan), columns=list(TARGETS))
    df.insert(0, "SMILES", smiles)
    return df
