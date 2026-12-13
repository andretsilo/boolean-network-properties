# 07 - Outcome (2026/12/13)

| Model (all graphs) | Kaggle public |
|---|---|
| Boolean-logic GNN from scratch (`boolean_gnn_full`) | **0.895** |
| Same, pretrained on masked edge types (`boolean_gnn_pretrained_full`) | 0.857 |

Pretraining: hidden-edge accuracy 0.92 after one epoch, 0.974 after 50 (loss 0.59 -> 0.079).

## Verdict

Hypothesis rejected: -0.038. The pretext task is mostly solved by local patterns (0.92 after one
epoch), and `notebooks/05_what_switches_psi.ipynb` later showed psi hinges on the AND / OR flags
of edges into gene 13: predicting hidden edge types from their neighbourhood rewards smoothing
over exactly the flags that decide psi.

## Decision

Keep training from scratch. The pretraining code stays available (`scripts/pretrain.py`) and is a
negative result for the report.
