"""
Combine predictions of several models.

Blending is done on ranks: AUROC only depends on the order of predictions, and ranks make models
with different confidence levels comparable. `rank_within` ranks each domain (e.g. familiar vs
unfamiliar test graphs) separately, so a model's systematic offset between domains does not
decide the order across them.
"""
import numpy as np
from scipy.stats import rankdata


def rank_average(predictions: list[np.ndarray]) -> np.ndarray:
    """Mean of the models' percentile ranks, `[n]` in (0, 1]."""
    return np.mean([rankdata(p) / len(p) for p in predictions], axis=0)


def rank_within(prediction: np.ndarray, domain: np.ndarray) -> np.ndarray:
    """Percentile rank of each prediction inside its own domain, `[n]` in (0, 1]."""
    ranked = np.empty(len(prediction))
    for value in np.unique(domain):
        members = domain == value
        ranked[members] = rankdata(prediction[members]) / members.sum()
    return ranked
