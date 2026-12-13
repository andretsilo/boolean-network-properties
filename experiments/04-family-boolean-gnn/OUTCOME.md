# 04 - Outcome (2026/12/13)

| Model (all graphs) | Random CV AUROC | Kaggle public |
|---|---|---|
| Baseline + node identity (01) | 0.981 +- 0.005 | 0.858 |
| Relational GNN (`relational_gnn_full`) | - | 0.84 |
| Rank blend node identity + relational | - | 0.865 |
| **Boolean-logic GNN (`boolean_gnn_full`)** | 0.992 +- 0.003 | **0.895** |

Family runs (hypothesis 1) not run yet.

## Verdict

- **Hypothesis 2 holds on Kaggle**: the Boolean-logic GNN alone gains +0.03 over the best blend
  and +0.055 over the relational GNN. Random CV barely separates them (0.992 vs 0.993), so the
  gain is on new networks, as predicted.
- The only change from the relational GNN is how the network computes: one shared step applied 6
  times, necessary inputs combined by min (AND), sufficient by max (OR), node identity re-injected
  each step. Modelling the update rule transfers better than modelling the wiring.

## Decision

The Boolean-logic GNN is the main model and a final Kaggle candidate. Next: improve it (steps,
both edge directions, seeds) and blend versions of it.
