from __future__ import annotations

import numpy as np
import pandas as pd

from monitoring.model import compute_classification_metrics, predict_labels, train_model


def test_train_predict_and_metrics() -> None:
    x_train = pd.DataFrame(
        {
            "duration": [6.0, 12.0, 24.0, 36.0, 18.0, 30.0],
            "purpose": ["car", "radio", "furniture", "car", "education", "radio"],
        }
    )
    y_train = pd.Series([0, 0, 1, 1, 0, 1])

    model = train_model(x_train, y_train, cat_cols=["purpose"])
    preds = predict_labels(model, x_train)

    assert isinstance(preds, np.ndarray)
    assert preds.ndim == 1
    assert len(preds) == len(y_train)

    metrics = compute_classification_metrics(y_train, preds)
    assert set(metrics.keys()) == {"f1", "precision", "recall"}
    for val in metrics.values():
        assert 0.0 <= val <= 1.0
