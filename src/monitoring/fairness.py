"""Оценка метрик справедливости модели по признаку sex."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def compute_fairness_by_sex(
    df_features: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    sex_col: str = "sex",
) -> dict[str, Any]:
    """Посчитать метрики справедливости и разрывы между группами по признаку ``sex``.

    Args:
        df_features: Датафрейм признаков, содержащий чувствительный столбец.
        y_true: Истинные бинарные метки классов.
        y_pred: Предсказанные бинарные метки классов.
        sex_col: Название столбца с группами по признаку ``sex``.

    Returns:
        Словарь с метриками по группам (``selection_rate``, ``f1``, ``tpr``, ``fpr``)
        и попарными разрывами ``max - min``.
    """
    if sex_col not in df_features.columns:
        return {"available": False, "reason": f"Column '{sex_col}' not found"}

    groups = df_features[sex_col].astype(str)
    unique_groups = sorted(groups.unique().tolist())
    per_group: dict[str, dict[str, float]] = {}

    y_true_arr = y_true.to_numpy()
    y_pred_arr = np.asarray(y_pred)

    for g in unique_groups:
        mask = (groups == g).to_numpy()
        yt = y_true_arr[mask]
        yp = y_pred_arr[mask]

        pos_mask = yt == 1
        neg_mask = yt == 0

        tpr = float((yp[pos_mask] == 1).mean()) if pos_mask.sum() > 0 else float("nan")
        fpr = float((yp[neg_mask] == 1).mean()) if neg_mask.sum() > 0 else float("nan")

        per_group[g] = {
            "count": float(mask.sum()),
            "selection_rate": float((yp == 1).mean()) if len(yp) > 0 else float("nan"),
            "f1": float(f1_score(yt, yp, zero_division=0)) if len(yt) > 0 else float("nan"),
            "tpr": tpr,
            "fpr": fpr,
        }

    gaps: dict[str, float] = {}
    for metric_name in ["selection_rate", "f1", "tpr", "fpr"]:
        vals = [m[metric_name] for m in per_group.values() if not np.isnan(m[metric_name])]
        if len(vals) >= 2:
            gaps[f"{metric_name}_gap"] = float(max(vals) - min(vals))

    return {
        "available": True,
        "groups": per_group,
        "gaps": gaps,
    }
