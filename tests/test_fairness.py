from __future__ import annotations

import numpy as np
import pandas as pd

from monitoring.fairness import compute_fairness_by_sex


def test_compute_fairness_by_sex_groups_and_gaps() -> None:
    df_features = pd.DataFrame(
        {
            "sex": ["male", "male", "female", "female"],
            "age": [30, 40, 28, 35],
        }
    )
    y_true = pd.Series([1, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 0])

    result = compute_fairness_by_sex(df_features, y_true, y_pred, sex_col="sex")

    assert result["available"] is True
    assert set(result["groups"].keys()) == {"female", "male"}
    assert "f1_gap" in result["gaps"]
    assert "selection_rate_gap" in result["gaps"]
    assert result["gaps"]["f1_gap"] >= 0.0
