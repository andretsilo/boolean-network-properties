# 08 - Outcome (2026/12/13)

- Kaggle public AUROC: **0.847** for `boolean_gnn_gene_readout_full`, against 0.895 for `boolean_gnn_full`.
- Hypothesis rejected: reading genes with learned weights did not help on Kaggle.
- On the unusual test half, all five Boolean GNN variants rank networks very differently
  (Spearman 0.09-0.54, against 0.92-0.96 on the familiar half), so one run's Kaggle score is noisy.
- Decision: keep `boolean_gnn_full` as the reference; study what decides psi (notebook 06) before
  any new model.
