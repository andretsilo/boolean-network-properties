"""Turn test predictions into the Kaggle submission format (`id,Label`, one row per test graph)."""
import pandas as pd


def to_submission(test_pred: pd.DataFrame) -> pd.DataFrame:
    """
    Kaggle submission table from a run's test predictions.

    ### Inputs:
    - `test_pred`: DataFrame `id`, `prediction` (probability of psi)

    ### Outputs:
    - DataFrame `id`, `Label` sorted by `id`, as in `data/sample_submission.csv`
    """
    renamed = test_pred.rename(columns={"prediction": "Label"})[["id", "Label"]]
    return renamed.sort_values("id", ignore_index=True)
