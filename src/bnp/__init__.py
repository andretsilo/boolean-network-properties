"""
Graph learning toolbox for predicting Boolean network properties.

Modules:
- `fileio`: the only module that reads and writes files (pt, csv, yaml, json).
- `data`: load the competition graphs, duplicate groups, folds and the test-like holdout.
- `models`: GNN models sharing one interface (graph batch in, one logit per graph out).
- `training`: train with early stopping, cross-validation, predictions and metrics.
- `submission`: turn test predictions into the Kaggle CSV format.
"""
