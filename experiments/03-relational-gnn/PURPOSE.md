# 03 - Relational GNN

## Why

The node-identity GNN reaches 0.858 on Kaggle but collapses on the edge-shift holdout (0.578),
while plain linear models on typed edges keep 0.77-0.80 there (`notebooks/03_feature_probe.ipynb`).
The GNN has the edge features but loses them: it mixes sign, necessary and sufficient into one
vector and averages messages, so it cannot tell an inhibiting necessary input from an activating
sufficient one, nor count inputs.

## Hypothesis

A GNN that represents what the probe found useful beats the node-identity baseline:

- **one transform per edge type** (8 types) -> edge semantics, the main signal;
- **summed messages** -> number of inputs of each type, like AND / OR logic;
- **3 layers, both directions** -> 2-3 step influence, which added signal in the probe.

Expected: CV and test-like at least as good as the baseline (0.981 / 0.904), edge-shift clearly
higher (target: above 0.70, towards the probe's 0.80), and Kaggle above 0.858.

## Setup

- Config: `configs/relational_gnn.yaml` (hidden 64, 3 layers, reverse messages, node identity;
  training settings as the baselines).
- Splits: the experiment-02 splits (`artifacts/splits/`), unchanged.
- Compared to: `baseline_node_id` on the same splits; Kaggle public score of the submission.

## Outcome

See `OUTCOME.md` (written after the run).
