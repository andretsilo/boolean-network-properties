# 02 - Edge-shift validation and error analysis

## Why

Our validation could not separate the two baselines (CV 0.974 vs 0.981, test-like holdout 0.946
vs 0.961) while Kaggle did (about 0.70 vs 0.858). Model choices therefore cost Kaggle
submissions. We need a validation score that behaves like Kaggle, and to know what the current
models get wrong.

## Hypothesis

About half of the test graphs share a block of edges that is rare in training (457 test graphs
contain all 20 most "shifted" edges; no train graph has more than 15). Holding out the train
graphs with the most shifted edges, and never training on them, imitates this. On that
edge-shift holdout:

- the baseline (anonymous nodes) should score far below the node-identity model, as on Kaggle;
- both scores should be clearly lower than CV, closer to the Kaggle level.

If both hold, the edge-shift AUROC becomes the main number for choosing models.

## Setup

- Splits: `python scripts/prepare_splits.py` (10% test-like holdout + 10% edge-shift holdout,
  20 shifted edges; folds over the remaining graphs).
- Runs: `configs/baseline.yaml`, `configs/baseline_node_id.yaml`, unchanged, re-run on the new
  splits.
- Error analysis: `notebooks/02_error_analysis.ipynb` on the node-identity run.
- Reported: CV AUROC mean +- std, test-like AUROC, edge-shift AUROC, Kaggle score (from 01).

## Outcome

See `OUTCOME.md` (written after the runs).
