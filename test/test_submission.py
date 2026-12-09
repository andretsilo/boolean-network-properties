"""Tests for submission: Kaggle CSV format."""
import pandas as pd

from bnp import submission


def test_to_submission() -> None:
    """Header id,Label, ids in order, probabilities kept."""
    test_pred = pd.DataFrame({"id": [2, 0, 1], "prediction": [0.9, 0.1, 0.5]})
    result = submission.to_submission(test_pred)
    assert list(result.columns) == ["id", "Label"]
    assert result.id.tolist() == [0, 1, 2]
    assert result.Label.tolist() == [0.1, 0.5, 0.9]
