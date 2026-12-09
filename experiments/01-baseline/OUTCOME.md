# 01 - Outcome (2026/12/10)

| Model | CV AUROC | Holdout AUROC | Kaggle public |
|---|---|---|---|
| Linear diagnostic (EDA, not submitted) | 0.982 | 0.925 | - |
| Baseline, 2 layers | 0.974 +- 0.002 | 0.946 | ~0.70 |
| Baseline + node identity | 0.981 +- 0.005 | 0.961 | **0.858** |

(A first baseline run with 1 layer and a 200-epoch cap reached 0.882 CV / 0.791 holdout.)

## What it means

- **Node identity is essential.** It barely moves CV (+0.007) but lifts Kaggle by about +0.16.
  Knowing *which* gene is wired to which transfers to new wirings; the shape alone does not.
- **Our validation does not see the real difficulty.** CV and holdout stay above 0.94 for both
  models, while Kaggle shows 0.70 vs 0.86. About 46% of test graphs have wirings unlike any train
  graph (no train graph reaches test-likeness 0.74; 919 test graphs exceed 0.9), and the holdout
  cannot imitate them.
- **The two models rank the unfamiliar test graphs in unrelated orders** (Spearman -0.08, vs
  0.83 on familiar ones): the baseline is close to random there.

## Decision

- Keep node identity in every next model.
- Build a validation that imitates new wirings (edge-shift holdout) before comparing
  architectures, since CV cannot rank models on what decides the leaderboard.
- Next: error analysis (feedback loops, path lengths), then relational and Boolean-logic GNNs.
