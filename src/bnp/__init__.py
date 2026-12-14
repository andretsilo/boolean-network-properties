"""
Graph learning toolbox for predicting Boolean network properties.

Modules:
- `fileio`: the only module that reads and writes files (pt, csv, yaml, json).
- `data`: load the competition graphs, duplicate groups, folds and the two holdouts.
- `features`: structural properties per graph (edge types, self-loops, signed feedback loops).
- `models`: GNN models sharing one interface (baseline, relational, recurrent Boolean-logic GNN).
- `baselines`: linear probe scoring fixed graph representations on every validation part.
- `training`: train with early stopping, cross-validation, predictions and metrics.
- `pretraining`: self-supervised masked edge-type pretraining on unlabelled graphs.
- `explain`: edit single edges or switch off model parts to see what drives predictions.
- `ensemble`: blend predictions of several models by rank, optionally per test domain.
- `submission`: turn test predictions into the Kaggle CSV format.
"""
