# Predicting Boolean network properties with graph learning

Course project (*Analysis of Complex Networks*, University of Luxembourg), run as a Kaggle
competition. Each sample is a Boolean network on 53 nodes, given as a directed graph whose edges
have three features (sign, necessary, sufficient). The task is to predict whether the network has
a property psi. Metric: ROC AUC.

Final model: a Boolean-logic GNN (necessary inputs combined with a minimum, sufficient inputs with
a maximum, one shared step applied 6 times) with 41 features per node, among them attractors
computed with mpbn. Public AUROC 0.948. Details are in `report/report.tex`.

## Setup

Python 3.12. Install PyTorch for your hardware first (CPU, CUDA or ROCm build from pytorch.org),
then:

```bash
pip install -r requirements.txt
pip install -e .
```

Put the competition files in `data/`: `train_graphs.pt`, `train_labels.csv`, `test_graphs.pt`,
`sample_submission.csv`.

## Reproduce the final submission

```bash
# 1. validation splits (folds keep copies and families together)
python scripts/prepare_splits.py

# 2. train 5 fold models on all 8000 graphs -> artifacts/runs/boolean_gnn_features_full/
#    the first run also computes the node features (a few minutes, cached in artifacts/features/)
python scripts/train.py --config configs/boolean_gnn_features_full.yaml

# 3. Kaggle file -> artifacts/submissions/boolean_gnn_features_full/submission.csv
python scripts/make_submission.py --run artifacts/runs/boolean_gnn_features_full
```

Every run saves its config, git commit, library versions, metrics, predictions and fold models.
The config sets `device: cuda` and falls back to CPU when no GPU is found. GPU training is not
bit-for-bit repeatable, so a new run gives slightly different predictions.

Any other model in `configs/` is trained the same way. Configs ending in `_full` train on all
graphs (used for Kaggle); `_family` configs score a model with family cross-validation.

## Tests

```bash
python -m pytest test
```

The tests use tiny synthetic graphs and do not need the competition data.

## Repository

```text
src/bnp/       library
  fileio.py      the only module that reads and writes files
  data.py        load graphs and labels, edge types, folds, families
  features.py    per-node features (rule shape, role, circuits, position, attractors)
  dynamics.py    rebuild Boolean rules from edge flags, attractors with mpbn
  models.py      GNNs (baseline, relational, Boolean-logic)
  baselines.py   logistic regression references
  training.py    training loop, cross-validation, predictions
  pretraining.py self-supervised pretraining on hidden edge types (experiment M7)
  ensemble.py    rank blending of submissions
  explain.py     edge edits, feature masking, ablation of the AND/OR/sum parts
  submission.py  predictions -> Kaggle CSV
scripts/       entry points: prepare_splits, train, make_submission, pretrain, blend, check_gpu
configs/       one YAML per model run
experiments/   one folder per experiment: PURPOSE.md (hypothesis) and OUTCOME.md (result)
notebooks/     analyses used in the report (01 EDA to 10 feature importance)
test/          pytest suite
report/        report and slides (LaTeX)
```
