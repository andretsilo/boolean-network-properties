# 04 - Family validation and the recurrent Boolean-logic GNN

## Why

Kaggle's unfamiliar test half (ids 1000-1999) is made of new networks: median 76 edges from any
train graph. The train set is made of families of near-copies, so random CV always finds a close
relative (all models about 0.98) and never tracked Kaggle. On 13 isolated train families
(scratch check, 3 folds) GNNs scored 0.78-0.83 with the baseline lowest, as on Kaggle; node
identity added only 0.005 there, edge-type semantics 0.04.

## Hypotheses

1. **Family validation tracks Kaggle better than random CV**: it should rank
   baseline + node identity and relational GNN within a few points of their Kaggle order
   (Kaggle 0.858 / 0.84), and clearly below random CV.
2. **A model of how the network computes transfers better to new families** than a model of how
   it is wired: the Boolean-logic GNN (one shared step applied 6 times, necessary inputs AND-like,
   sufficient OR-like, node identity re-injected; Bansal et al. 2022) beats the relational GNN on
   family validation.

## Setup

- Splits: `python scripts/prepare_splits.py` (adds families at edge distance <= 30 and 5 family
  folds).
- Family runs: `baseline_node_id_family`, `relational_family`, `boolean_gnn_family`.
- Kaggle: `boolean_gnn_full` (all graphs), and a rank blend with the best previous submissions.
- Reported: family CV AUROC mean +- std, Kaggle public score.

## Outcome

See `OUTCOME.md` (written after the runs).
