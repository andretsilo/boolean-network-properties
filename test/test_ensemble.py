"""Tests for ensemble: rank blending and per-domain ranking."""
import numpy as np

from bnp import ensemble


def test_rank_average() -> None:
    """Blends by rank, so only the order of each model's predictions matters."""
    a = np.array([0.1, 0.2, 0.9, 0.3])
    b = np.array([0.001, 0.002, 0.003, 0.0001])   # same order except the last, tiny scale
    blended = ensemble.rank_average([a, b])
    assert blended.shape == (4,) and blended.min() > 0 and blended.max() <= 1
    assert np.argmax(blended) == 2 and np.argmin(blended) in (0, 3)
    assert np.allclose(ensemble.rank_average([a]), ensemble.rank_average([a * 100]))


def test_rank_within_domains() -> None:
    """Each domain is ranked on its own, so both cover the same range of scores."""
    prediction = np.array([0.1, 0.2, 0.3, 0.01, 0.02, 0.03])
    domain = np.array([0, 0, 0, 1, 1, 1])
    ranked = ensemble.rank_within(prediction, domain)
    assert np.allclose(ranked[:3], ranked[3:])
    assert np.all(np.diff(ranked[:3]) > 0)
