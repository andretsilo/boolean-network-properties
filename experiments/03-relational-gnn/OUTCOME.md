# 03 - Outcome (2026/12/12)

| Model | CV AUROC | Test-like | Edge-shift | Kaggle public |
|---|---|---|---|---|
| Baseline (anonymous nodes), 2 layers | 0.980 +- 0.006 | 0.931 | 0.732 | ~0.70 (01 run) |
| Baseline + node identity | 0.981 +- 0.005 | 0.904 | 0.578 | 0.858 (01 run, 10% held out) |
| **Relational GNN** (holdouts kept out) | **0.993 +- 0.003** | **0.949** | **0.767** | 0.80 |
| Relational GNN, all graphs (`relational_gnn_full`) | - | - | - | 0.84 |
| Rank blend: node identity (01) + relational full | - | - | - | **0.865** |
| Node identity, ranked per test half | - | - | - | below 0.858 |
| Blend, ranked per test half | - | - | - | below 0.865 |

## Verdict

- **On our validation the hypothesis holds clearly**: one transform per edge type, summed inputs
  and 3 layers beat the node-identity GNN everywhere, most on never-seen edges (+0.19), as the
  feature probe predicted (`notebooks/03_feature_probe.ipynb`, reproduced: typed edges 0.772,
  typed + degrees 0.804 on edge-shift).
- **On Kaggle it does not**: 0.84 trained on all graphs vs 0.858. The difference is within
  public-leaderboard noise but not an improvement. Kaggle's unfamiliar half (test ids 1000-1999)
  has edges that occur in some train graphs, a situation none of our holdouts imitates.
- **Training on all graphs matters**: the holdout run scored 0.80, the full run 0.84. Every
  Kaggle submission must come from a `_full` config.
- **Blending helps** (0.865, best so far): the two models rank the unfamiliar half differently
  (Spearman 0.64), so their errors partly cancel.
- **Ranking each test half separately hurts**: the unfamiliar half really has fewer psi graphs;
  the models' lower predictions there are correct.

## Decision

The remaining gap is on wiring that is rare or absent in training. Representations learned from
train graphs alone cannot cover it; the unlabelled test graphs are the only place it exists.
Next: learn from them (pseudo-labels, self-supervised pretraining on all 10,000 graphs).
