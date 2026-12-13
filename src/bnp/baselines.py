"""
Classical models on fixed graph representations.

`linear_probe` measures how much signal a representation (see `features`) carries that
generalises, with the same validation parts as GNN runs: CV, test-like and edge-shift holdouts.
It guides model design; it is not a submitted model.

`rule_model_cv` is the same kind of model used as a submitted model: cross-validated like a GNN run
(out-of-fold and test predictions), to be blended with GNNs.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def linear_probe(features: np.ndarray, splits: pd.DataFrame, c: float = 0.05) -> dict[str, float]:
    """
    Score a representation with a regularised logistic regression on every validation part.

    CV is fold 0 scored by a model fit on the other folds; both holdouts are scored by a model fit
    on all folded graphs. Holdout rows are never fitted on, and columns constant over the fitted
    graphs are dropped.

    ### Inputs:
    - `features`: `[n_train, n_features]`, row i = train graph i
    - `splits`: table from `data.make_splits` (`label`, `fold`, `holdout`, `shift_holdout`)
    - `c`: inverse regularisation strength

    ### Outputs:
    - AUROC per part: `cv`, `test_like`, `edge_shift`
    """
    labels, folds = splits.label.to_numpy(), splits.fold.to_numpy()
    folded = folds >= 0
    features = features[:, features[folded].std(axis=0) > 0]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))

    cv_fit, cv_val = folded & (folds != 0), folds == 0
    model.fit(features[cv_fit], labels[cv_fit])
    cv = roc_auc_score(labels[cv_val], model.predict_proba(features[cv_val])[:, 1])
    model.fit(features[folded], labels[folded])
    predictions = model.predict_proba(features)[:, 1]
    scores = {"cv": cv}
    for name, flag in (("test_like", "holdout"), ("edge_shift", "shift_holdout")):
        held = splits[flag].to_numpy()
        scores[name] = roc_auc_score(labels[held], predictions[held])
    return {name: float(value) for name, value in scores.items()}


def rule_model_cv(train_x: np.ndarray, test_x: np.ndarray, labels: np.ndarray,
                  folds: np.ndarray, c: float = 0.1) -> dict:
    """
    Cross-validate a regularised logistic regression on fixed graph features.

    Each train graph is scored by a model fit on the other folds; test predictions come from one
    model fit on all train graphs. Outputs have the same format as `training.run_cv`, so runs can
    be turned into submissions and blended the same way.

    ### Inputs:
    - `train_x`, `test_x`: features `[n_train, n_features]`, `[n_test, n_features]`
    - `labels`: 0/1 `[n_train]`
    - `folds`: fold of each train graph, 0 to k-1 (e.g. family folds)
    - `c`: inverse regularisation strength

    ### Outputs:
    dict with `metrics` (`fold_auroc`, `mean_auroc`, `std_auroc`, `oof_auroc`), `oof` (DataFrame
    `id`, `fold`, `prediction`) and `test` (DataFrame `id`, `prediction`)
    """
    def model():
        return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))

    oof, fold_auroc = np.zeros(len(labels)), []
    for fold in range(folds.max() + 1):
        fit, score = folds != fold, folds == fold
        oof[score] = model().fit(train_x[fit], labels[fit]).predict_proba(train_x[score])[:, 1]
        fold_auroc.append(float(roc_auc_score(labels[score], oof[score])))
    test_pred = model().fit(train_x, labels).predict_proba(test_x)[:, 1]
    metrics = {"fold_auroc": fold_auroc, "mean_auroc": float(np.mean(fold_auroc)),
               "std_auroc": float(np.std(fold_auroc)),
               "oof_auroc": float(roc_auc_score(labels, oof))}
    return {"metrics": metrics,
            "oof": pd.DataFrame({"id": np.arange(len(labels)), "fold": folds, "prediction": oof}),
            "test": pd.DataFrame({"id": np.arange(len(test_x)), "prediction": test_pred})}
