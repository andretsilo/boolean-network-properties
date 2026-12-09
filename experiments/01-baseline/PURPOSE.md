# 01 - Baseline and node identity

## Why

Set the reference every later model is compared to, and test the first EDA lesson.

## Hypothesis

The EDA showed that *which* edge is present (with its type) carries almost all the signal
(linear diagnostic: 0.982 grouped CV, 0.925 test-like). The course baseline cannot tell nodes
apart, so it cannot see which edge is which. Adding a learned vector per node identity should
raise the CV AUROC clearly. It may also widen the gap to the test-like holdout, because node
identity makes memorising specific edges easier.

## Setup

- Configs: `configs/baseline.yaml`, `configs/baseline_node_id.yaml` (only `use_node_id` differs).
- Validation: 5-fold CV grouped by duplicates + 10% test-like holdout (`artifacts/splits/`).
- Reported: CV AUROC mean +- std, holdout AUROC, Kaggle public score of the submitted one.

## Outcome

See `OUTCOME.md` (written after the runs).
