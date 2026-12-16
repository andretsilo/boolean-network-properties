# 10 - Per-gene node features: outcome (2026/12/14)

**Hypothesis.** The Boolean-logic GNN only sees gene identity and edge types. Features computed per
network (rule shape, role, feedback circuits, position, attractor behaviour from mpbn) describe each
gene's role in *its own* network, which should transfer to the unseen test families.

**Run.** `configs/boolean_gnn_features_full.yaml` = `boolean_gnn_full` + `node_features: 41`.

**Result.** Random CV 0.994 +- 0.003 (0.992 without features). Public Kaggle **0.948**
(0.895 without features).

**Decision.** Kept: new best model. Next: which feature group drives the gain
(`notebooks/10_feature_importance.ipynb`) and the same model without gene name tags
(`configs/boolean_gnn_features_no_id_full.yaml`).
