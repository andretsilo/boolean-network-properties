# Predicting Boolean network properties with graph learning

Course project (*Analysis of Complex Networks*, University of Luxembourg), run as a Kaggle
competition: from the wiring of a Boolean network model of colorectal cancer cells (53 nodes,
directed edges typed by sign / necessary / sufficient), predict whether it has a dynamical
property psi. Metric: ROC AUC.

## Setup

Python 3.12. Install PyTorch for your hardware first (this project uses AMD ROCm wheels on
Windows; any CUDA or CPU build works), then:

```bash
pip install -r requirements.txt
pip install -e .
```

Put the competition files in `data/` (`train_graphs.pt`, `train_labels.csv`, `test_graphs.pt`,
`sample_submission.csv`).

## How to run

```bash
# 1. validation splits, once (grouped folds + test-like and edge-shift holdouts)
python scripts/prepare_splits.py

# 2. cross-validate a model config -> artifacts/runs/<name>/
python scripts/train.py --config configs/baseline_node_id.yaml

# 3. Kaggle file -> artifacts/submissions/<name>/submission.csv
python scripts/make_submission.py --run artifacts/runs/baseline_node_id
```

Every run stores its config, git commit, metrics and predictions, so each submission is
reproducible.

## Validation

Many train graphs are exact duplicates and about half of the test set has wirings unlike the
training set (see `notebooks/01_eda.ipynb`). Every model is therefore scored three times:

- **CV AUROC**: 5-fold cross-validation where duplicates share a fold.
- **Test-like AUROC**: on the 10% of train graphs that look most like the test set.
- **Edge-shift AUROC**: on the 10% of train graphs with the most "shifted" edges (common in test,
  rare in train), never trained on. It measures extrapolation to unseen edges and is harsher than
  Kaggle (see `experiments/02-shift-validation/OUTCOME.md`).

Both holdouts are excluded from training during experiments; final submissions train on all
graphs.

## Repository

```text
src/bnp/       library: fileio, data, models, training, submission
scripts/       entry points (prepare_splits, train, make_submission, check_gpu)
configs/       one YAML per model run
experiments/   one folder per experiment: purpose, outcome
notebooks/     analyses (EDA)
test/          pytest suite on tiny synthetic graphs: python -m pytest
```
