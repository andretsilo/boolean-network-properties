"""
Classical models on fixed graph representations.

`linear_probe` measures how much signal a representation (see `features`) carries that
generalises, with the same validation parts as GNN runs: CV, test-like and edge-shift holdouts.
It guides model design; it is not a submitted model.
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
