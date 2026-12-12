# 02 - Outcome (2026/12/12)

Same configs as 01, re-run on the new splits (test-like and edge-shift holdouts both excluded
from training, folds over the remaining 81%).

| Model | CV AUROC | Test-like AUROC | Edge-shift AUROC | Kaggle public (from 01) |
|---|---|---|---|---|
| Baseline, 2 layers | 0.980 +- 0.006 | 0.931 | **0.732** | ~0.70 |
| Baseline + node identity | 0.981 +- 0.005 | 0.904 | **0.578** | **0.858** |

## Calibration verdict: hypothesis rejected

The edge-shift AUROC is far below CV, as expected, but it ranks the two models in the **opposite**
order to Kaggle. It cannot be used alone to choose models.

Why: the Kaggle runs were trained on graphs with 6 to 15 shifted edges; the edge-shift holdout
removes exactly those graphs. Node identity learns what each shifted edge does from those graphs
and transfers it to the test graphs, so it wins on Kaggle; without them it has never seen the
edges and collapses (0.58). The anonymous baseline does not rely on seeing them, so its
edge-shift score (0.73) is close to its Kaggle score (0.70). The edge-shift AUROC therefore
measures *pure extrapolation to never-seen edges*, a harsher test than Kaggle.

## Error analysis (`notebooks/02_error_analysis.ipynb`, node-identity run)

- **Label noise is negligible:** 4 duplicate groups (13 graphs, 0.16%) have mixed labels.
- **Errors sit in the shift cluster:** AUROC is 0.97-0.99 for edge-shift scores 0-5 and drops to
  0.71 at 6+. Mean absolute error is 0.075 in CV, 0.164 test-like, 0.365 edge-shift.
- **No missing structural property:** all correlations of the residual with edge-type counts,
  degrees and signed feedback loops are weak (|r| <= 0.10). Absolute-error correlations (up to
  0.28) only mirror the edge mix of the shift cluster. Adding loop counts is unlikely to help.
- **Overconfident mistakes:** the worst errors are predictions of exactly 0.0 or 1.0. Eleven
  consecutive train graphs (ids 4264-4274, all psi) are predicted 0.0.
- **File order has structure (side finding):** train graphs come in blocks with very different
  psi rates (0.00 to 0.80 per 250 ids), and test ids 1000-1999 are the unfamiliar half
  (test-likeness 0.91-1.00), ids 0-999 the familiar one. The data looks generated in families of
  related networks. Ids are never used as a model input.

## Decisions

1. **Use three signals together:** CV (sanity), edge-shift AUROC (robustness to never-seen
   edges) and the Kaggle public score (the target). A model is better when it improves Kaggle
   without collapsing on edge-shift.
2. **Final submissions train on everything** (`use_holdout: false`). The high-shift train graphs
   are the most valuable ones for the test set. Next cheap check: re-submit node identity trained
   on all graphs.
3. **Next models aim at both:** keep node identity (Kaggle) and add structure that extrapolates
   (relational edge types, Boolean-logic updates), plus calibration (ensembles, label smoothing)
   against the overconfident mistakes. Handcrafted loop features are not a priority.
