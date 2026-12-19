# polymer-chembert

Multi-target regression of five polymer properties from SMILES strings, built for the NeurIPS
Open Polymer Prediction 2025 task. The model fine-tunes a pretrained ChemBERT encoder
(`jonghyunlee/ChemBERT_ChEMBL_pretrained` by default, configurable with `--model-name`) with a
small MLP head that predicts all five targets at once.

Targets use the column names from the competition's `train.csv` (the same names as `TARGETS` in
`polymer_chembert/config.py`). Predictions, errors and MAE values are reported in these units:

| Column | Property | Unit |
| --- | --- | --- |
| `Tg` | Glass transition temperature | degrees Celsius |
| `FFV` | Fractional free volume | dimensionless fraction |
| `Tc` | Thermal conductivity | W/(m K) |
| `Density` | Density | g/cm^3 |
| `Rg` | Radius of gyration | Angstrom |

## Core design choices

- **Masked competition wMAE.** The metric follows Eq. 1 and 2 of the Open Polymer Challenge report
  (arXiv:2512.08896). Weights are `w_k = (1 / r_k) * (K * sqrt(1 / n_k) / sum_j sqrt(1 / n_j))`,
  where `r_k` is the observed training range (`max - min`) of target `k`, `n_k` is its number of
  observed training labels, and `K = 5` is the number of targets. The weights are
  computed from observed labels in the training fold only, and the score sums `w_k * |error|` over
  observed entries divided by the number of rows with at least one label. This matters because no
  row in `train.csv` has all five targets: across 7,973 rows the observed counts are `Tg=511`,
  `FFV=7030`, `Tc=737`, `Density=613`, `Rg=614`.
- **Scale-consistent loss.** `MaskedWMAEAugmentedLoss` adds a masked MSE on robust-scaled targets
  to the same wMAE term used for evaluation. Scaled errors are multiplied back by the target scale,
  so the physical-unit weights apply to physical-unit errors. Missing targets are removed before
  any arithmetic and produce exactly zero gradient.
- **Leak-free preprocessing and safe checkpoints.** `MaskedRobustScaler` (NaN-aware median and IQR)
  is fit on the training fold only. Batches are padded to their longest sequence instead of a
  fixed length. Checkpoints hold only tensors and plain Python types (model weights, architecture
  config, encoder config, scaler center and scale), so they load with `torch.load(weights_only=True)`
  and rebuild the exact architecture without downloading weights.
- **Deterministic hyperparameter search.** `search.py` runs Optuna with a seeded TPE sampler and a
  MedianPruner over learning rate, batch size, weight decay, loss weighting, dropout, head depth and
  width, and layer freezing. `--retrain` trains and saves the best configuration afterwards.

## Baseline result

Single train/validation split (80/20), 15 epochs, default architecture with 6.5M trainable
parameters:

```bash
polymer-train --train-csv data/train.csv --out-dir checkpoints/baseline \
    --folds 1 --epochs 15 --batch-size 32 --device cuda
```

| Validation metric | Epoch 1 | Epoch 15 |
| --- | --- | --- |
| wMAE | 0.03731 | 0.02365 |
| MAE `Tg` (degrees Celsius) | 66.30 | 55.97 |
| MAE `FFV` | 0.01251 | 0.00704 |
| MAE `Tc` (W/(m K)) | 0.03733 | 0.02409 |
| MAE `Density` (g/cm^3) | 0.05797 | 0.02505 |
| MAE `Rg` (Angstrom) | 2.554 | 1.397 |

This is one validation fold from a single run. It is not a 5-fold CV score and not a Kaggle
leaderboard submission.

## Negative findings from exploration

- Imputing missing targets with MICE broke 9 of 10 pairwise correlations between properties and
  made every target look fully observed, which collapses the inverse-sqrt rarity term of the
  competition weights. Training directly on the sparse observed labels replaced imputation.
- RDKit 3D conformer generation failed on every row, because every polymer SMILES contains `*`
  attachment points. 3D descriptors were dropped.

## Known limitations

- The pretrained backbone has 128 position embeddings. About 4.1% of training SMILES exceed 128
  tokens and are truncated from the left, which keeps `[SOS]` at position 0. The `*` wildcard maps
  to `[UNK]` in the ChemBERT vocabulary.
- External supplementary datasets are not used, so cross-validation stays strictly leak-free
  against `train.csv`.

## Quickstart

Requires Python 3.11 to 3.13.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -v
```

The 31 tests run offline on CPU in a few seconds, using a tiny BERT config and a character
tokenizer instead of downloading the pretrained model.

Download the competition data with the Kaggle CLI (after accepting the competition rules):

```bash
kaggle competitions download -c neurips-open-polymer-prediction-2025 -p data
unzip data/neurips-open-polymer-prediction-2025.zip -d data
```

Train with 5-fold cross-validation. Each fold writes `fold_<k>.pt`, and the run also saves the
tokenizer and a `summary.json` with per-fold scores:

```bash
polymer-train --train-csv data/train.csv --out-dir checkpoints/cv5 --folds 5 --epochs 30
```

Search hyperparameters, then retrain the best configuration into `checkpoints/search/best_model`:

```bash
polymer-search --train-csv data/train.csv --out-dir checkpoints/search \
    --n-trials 30 --epochs 15 --retrain
```

Write a submission by averaging predictions over every fold checkpoint in a directory:

```bash
polymer-predict --test-csv data/test.csv --model-dir checkpoints/cv5 --output submission.csv
```

Every field of `ModelConfig` and `TrainConfig` is also a command-line flag, for example
`--freeze-layers first_4`, `--regression-layers 3`, `--hidden-size 512`, `--wmae-alpha 0.5`.
Freeze specs accept `none`, `all_bert`, `embeddings`, `first_N`, `last_N`, or a comma-separated
list of layer indices. Run any command with `--help` for the full list.
