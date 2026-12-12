"""
Graph learning toolbox for predicting Boolean network properties.

Modules:
- `fileio`: the only module that reads and writes files (pt, csv, yaml, json).
- `data`: load the competition graphs, duplicate groups, folds and the two holdouts.
- `features`: structural properties per graph (edge types, self-loops, signed feedback loops).
- `models`: GNN models sharing one interface (graph batch in, one logit per graph out).
- `baselines`: linear probe scoring fixed graph representations on every validation part.
- `training`: train with early stopping, cross-validation, predictions and metrics.
- `submission`: turn test predictions into the Kaggle CSV format.
"""
