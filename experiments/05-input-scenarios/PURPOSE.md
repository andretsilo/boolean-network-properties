# 05 - Input scenarios for the Boolean-logic GNN

## Why

Every network has exactly 4 input genes (a positive self-loop, no other regulator; all 10,000
graphs). Which genes they are differs between train (mostly 51, 22, 7, 16) and the unfamiliar
test half (51, 5, 21, 17). A Boolean network's behaviour depends on how its inputs are set, and a
property like psi is judged per input setting. The Boolean-logic GNN (Kaggle 0.895) runs once from
one learned start and does not know which genes are the switches.

## Hypothesis

Running the same logic step under all 16 ON/OFF settings of the inputs (each input held by a
learned ON or OFF vector) and combining the results with mean and max improves on new networks:
Kaggle above 0.895, family AUROC above `boolean_gnn_family`.

Only this changes; steps, edge direction and readout stay as in experiment 04.

## Setup

- Kaggle: `boolean_gnn_scenarios_full`, compared with `boolean_gnn_full` (0.895).
- Validation (optional): `boolean_gnn_scenarios_family` vs `boolean_gnn_family`.

## Outcome

See `OUTCOME.md` (written after the runs).
