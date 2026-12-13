# 05 - Outcome (2026/12/13)

| Model (all graphs) | Random CV AUROC | Kaggle public |
|---|---|---|
| Boolean-logic GNN (`boolean_gnn_full`) | 0.992 +- 0.003 | **0.895** |
| + 16 input scenarios (`boolean_gnn_scenarios_full`) | 0.991 +- 0.002 | 0.819 |

## Verdict

- **Hypothesis rejected**: -0.076 on Kaggle, no change on random CV.
- The loss is on the unfamiliar test half. On the familiar half both models rank graphs alike
  (Spearman 0.94); on the unfamiliar half they do not (0.37), and the scenario model predicts psi
  much more often there (mean 0.38 vs 0.26; 0.26 matches the ranking that scored 0.895).
- Likely cause: in train the inputs are mostly genes 51, 22, 7, 16; in the unfamiliar half
  5, 21, 17 are inputs. Holding a gene ON/OFF that was never an input in training, and taking the
  max over 16 settings, gives the model new extreme states to extrapolate from.

## Decision

Keep `boolean_gnn_full` as the main model; `scenarios` stays as an option (default off) and as a
negative result for the report. Explicit input handling makes the model depend more on which genes
are inputs, which is exactly what shifts between train and test.
