"""Загрузка датасета credit-g, разбиение выборок и симуляция дрифта."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


def load_and_split_data(
    test_size: float = 0.3,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Загрузить датасет credit-g и разбить его на эталонную и текущую выборки.

    Args:
        test_size: Доля данных, выделяемая под текущую выборку.
        random_state: Зерно генератора случайных чисел для воспроизводимого сплита.

    Returns:
        Кортеж ``(x_ref, x_curr, y_ref, y_curr, cat_cols)``.
    """
    dataset = fetch_openml("credit-g", version=1, as_frame=True)
    df: pd.DataFrame = dataset.frame.copy()

    target_col = dataset.target_names[0] if dataset.target_names else "class"
    y_raw = df[target_col].astype(str).str.lower()
    # "bad" -> 1, "good" -> 0
    y = (y_raw == "bad").astype(int)
    x = df.drop(columns=[target_col])

    cat_cols = x.select_dtypes(include=["category", "object"]).columns.tolist()
    num_cols = [c for c in x.columns if c not in cat_cols]

    for col in cat_cols:
        x[col] = x[col].astype(str)
    for col in num_cols:
        x[col] = pd.to_numeric(x[col], errors="coerce")

    x_ref, x_curr, y_ref, y_curr = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return (
        x_ref.reset_index(drop=True),
        x_curr.reset_index(drop=True),
        y_ref.reset_index(drop=True),
        y_curr.reset_index(drop=True),
        cat_cols,
    )


def simulate_drift(
    x_curr: pd.DataFrame,
    y_curr: pd.Series,
    age_shift: float = 5.0,
    target_class_1_share: float = 0.65,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Симулировать дрифт признаков и целевой переменной на текущей выборке.

    Args:
        x_curr: Матрица признаков текущей выборки.
        y_curr: Целевые метки текущей выборки.
        age_shift: Величина сдвига для столбца ``age`` при его наличии.
        target_class_1_share: Целевая доля класса ``1`` после ресэмплинга.
        random_state: Зерно генератора случайных чисел для воспроизводимости.

    Returns:
        Кортеж ``(x_drifted, y_drifted)`` после внесения дрифта.
    """
    rng = np.random.default_rng(random_state)
    x_drifted = x_curr.copy()

    if "age" in x_drifted.columns:
        x_drifted["age"] = x_drifted["age"] + age_shift

    idx_1 = y_curr[y_curr == 1].index.to_numpy()
    idx_0 = y_curr[y_curr == 0].index.to_numpy()

    n_total = len(y_curr)
    n_1 = min(max(int(round(n_total * target_class_1_share)), 0), n_total)
    n_0 = n_total - n_1

    sampled_1 = (
        rng.choice(idx_1, size=n_1, replace=True)
        if len(idx_1) > 0 and n_1 > 0
        else np.array([], dtype=int)
    )
    sampled_0 = (
        rng.choice(idx_0, size=n_0, replace=True)
        if len(idx_0) > 0 and n_0 > 0
        else np.array([], dtype=int)
    )

    combined_idx = np.concatenate([sampled_1, sampled_0])
    rng.shuffle(combined_idx)

    return (
        x_drifted.iloc[combined_idx].reset_index(drop=True),
        y_curr.iloc[combined_idx].reset_index(drop=True),
    )
