"""Обучение модели CatBoost, получение предсказаний и расчёт метрик классификации."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, precision_score, recall_score


def train_model(
    x_ref: pd.DataFrame,
    y_ref: pd.Series,
    cat_cols: list[str],
) -> CatBoostClassifier:
    """Обучить модель CatBoost на эталонной выборке.

    Args:
        x_ref: Матрица признаков эталонной выборки.
        y_ref: Бинарные целевые метки эталонной выборки.
        cat_cols: Список названий категориальных признаков для CatBoost.

    Returns:
        Обученный экземпляр ``CatBoostClassifier``.
    """
    model = CatBoostClassifier(
        iterations=300,
        learning_rate=0.06,
        depth=6,
        random_seed=42,
        verbose=0,
    )
    model.fit(x_ref, y_ref, cat_features=cat_cols)
    return model


def predict_labels(model: CatBoostClassifier, x: pd.DataFrame) -> np.ndarray:
    """Получить одномерный массив предсказанных классов для входных данных.

    Args:
        model: Обученная модель классификации.
        x: Матрица признаков для расчёта предсказаний.

    Returns:
        Одномерный массив предсказанных целочисленных меток класса.
    """
    return model.predict(x).astype(int).reshape(-1)


def compute_classification_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Посчитать метрики F1, precision и recall для бинарной классификации.

    Args:
        y_true: Истинные бинарные метки классов.
        y_pred: Предсказанные бинарные метки классов.

    Returns:
        Словарь со значениями метрик ``f1``, ``precision`` и ``recall``.
    """
    return {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }
