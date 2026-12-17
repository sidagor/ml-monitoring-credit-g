from __future__ import annotations

import pandas as pd

from monitoring.data import load_and_split_data, simulate_drift


def test_load_and_split_data_shapes_and_target() -> None:
    x_ref, x_curr, y_ref, y_curr, cat_cols = load_and_split_data(test_size=0.3, random_state=42)

    assert len(x_ref) > 0
    assert len(x_curr) > 0
    assert len(x_ref) == len(y_ref)
    assert len(x_curr) == len(y_curr)
    assert set(y_ref.unique()).issubset({0, 1})
    assert set(y_curr.unique()).issubset({0, 1})
    assert isinstance(cat_cols, list)
    assert len(cat_cols) > 0


def test_simulate_drift_shifts_age_and_target_share() -> None:
    x_curr = pd.DataFrame(
        {
            "age": [25.0, 30.0, 35.0, 40.0],
            "sex": ["male", "female", "male", "female"],
        }
    )
    y_curr = pd.Series([0, 0, 1, 1])

    x_drifted, y_drifted = simulate_drift(
        x_curr,
        y_curr,
        age_shift=5.0,
        target_class_1_share=0.75,
        random_state=42,
    )

    assert len(x_drifted) == len(x_curr)
    assert len(y_drifted) == len(y_curr)
    assert x_drifted["age"].min() >= x_curr["age"].min() + 5.0
    assert abs(float(y_drifted.mean()) - 0.75) < 1e-9
