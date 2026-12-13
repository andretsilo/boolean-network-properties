# 06 - More update steps for the Boolean-logic GNN

## Why

The Boolean-logic GNN (Kaggle 0.895) applies one shared logic step 6 times, so an input's effect
reaches genes at most 6 edges away. Recurrent weight-tied networks extrapolate to harder
instances by running more iterations (Bansal et al. 2022). Unlike experiment 05, this does not
depend on which genes play which role, the thing that shifts between train and test.

## Hypothesis

10 steps instead of 6 lets signals reach the whole network and settle closer to a steady state:
Kaggle above 0.895. Only `steps` changes.

## Setup

- Kaggle: `boolean_gnn_steps10_full`, compared with `boolean_gnn_full` (0.895).

## Outcome

See `OUTCOME.md` (written after the run).
