# 07 - Self-supervised pretraining on all graphs

## Why

`notebooks/04_test_set_analysis.ipynb`: the unfamiliar test half is not renamed train wiring (0 of
1000 share a name-free graph hash with train; renaming genes moves them further away). It is 57
new families of near-copies (largest 316 graphs; nearest other test graph usually 0 edges away,
nearest train graph about 90), built around genes in other roles (gene 23: input in 27% of train
graphs, output in 63% of the unfamiliar half). Edge counts and edge-type mix are unchanged. Every
model so far learned only from train wiring, so these families are new to it; their wiring is
available without labels.

## Hypothesis

Pretraining the Boolean-logic GNN to predict hidden edge types on all 10,000 graphs (labels never
used) teaches it the wiring of the test-only families. Fine-tuned on psi from those weights, it
beats the same model from scratch: Kaggle above 0.895.

Only the starting weights change (plus one unused relation for hidden edges).

## Setup

- `python scripts/pretrain.py --config configs/pretrain_boolean.yaml` (50 epochs, 15% hidden).
- `python scripts/train.py --config configs/boolean_gnn_pretrained_full.yaml`, then submit.
- Reported: hidden-edge accuracy, random CV AUROC, Kaggle public vs `boolean_gnn_full` (0.895).

## Outcome

See `OUTCOME.md` (written after the runs).
