# 06 - Outcome (2026/12/13)

| Model (all graphs) | Kaggle public |
|---|---|
| Boolean-logic GNN, 6 steps (`boolean_gnn_full`) | **0.895** |
| Boolean-logic GNN, 10 steps (`boolean_gnn_steps10_full`) | 0.853 |

## Verdict

Hypothesis rejected: 10 steps lose 0.04. More iterations do not extrapolate here; 6 steps stay.

## Decision

Stop tuning the architecture blind. Next: analyse what the unfamiliar test half does differently
(`notebooks/04_test_set_analysis.ipynb`) before the next change.
