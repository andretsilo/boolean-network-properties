# 09 - Blend the Boolean GNN with a model of each gene's rule

## Hypothesis

`notebooks/06_what_decides_psi.ipynb` showed that each gene's rule alone (incoming edges counted by
type, 8 numbers per gene, no wiring) predicts psi at AUROC 0.82 on unseen families, close to the
Boolean GNN (0.88). The two models see the network differently (rules only vs rules + wiring +
dynamics), so their errors on the new test families should partly cancel: a rank blend should
beat `boolean_gnn_full` (0.895).

## Setup

- `configs/rule_model_full.yaml`: logistic regression on `features.rule_counts`, family CV for the
  score, one model fit on all 8000 graphs for the test predictions.
- Kaggle: `F_blend_bool_rules` = rank average of `boolean_gnn_full` and `rule_model_full`;
  the rule model alone is uploaded too, to know its own level.

## Outcome

See `OUTCOME.md` (written after the run).
