"""Формирование отчёта о дрифте данных с помощью Evidently."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_REPORT_PATH = Path("artifacts/drift_report.html")


def _extract_drifted_count(report_dict: dict[str, Any]) -> int | None:
    """Извлечь число сдрейфовавших признаков из словаря отчёта Evidently."""
    for item in report_dict.get("metrics", []):
        if not isinstance(item, dict):
            continue
        res = item.get("result")
        if isinstance(res, dict) and "number_of_drifted_columns" in res:
            return int(res["number_of_drifted_columns"])
        metric_id = str(item.get("metric_id", "") or item.get("metric_name", ""))
        if "DriftedColumnsCount" in metric_id:
            val = item.get("value")
            if isinstance(val, dict) and "count" in val:
                return int(float(val["count"]))
            if isinstance(val, int | float):
                return int(val)
    return None


def run_evidently_drift_report(
    ref_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    out_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Сформировать HTML-отчёт о дрифте данных с помощью Evidently.

    Args:
        ref_df: Эталонный датафрейм (при необходимости с целевой колонкой).
        curr_df: Текущий датафрейм для сравнения с эталоном.
        out_path: Путь для сохранения итогового HTML-отчёта.

    Returns:
        Словарь с путём к отчёту, числом сдрейфовавших признаков или ошибкой.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "report_path": str(out_path),
        "drifted_columns_count": None,
    }

    try:
        from evidently import Report
        from evidently.metrics import DriftedColumnsCount
        from evidently.presets import DataDriftPreset

        report = Report(metrics=[DataDriftPreset(), DriftedColumnsCount()])
        eval_result = report.run(reference_data=ref_df, current_data=curr_df)

        target_obj = eval_result if hasattr(eval_result, "save_html") else report
        target_obj.save_html(str(out_path))

        if hasattr(eval_result, "dict"):
            summary["drifted_columns_count"] = _extract_drifted_count(eval_result.dict())
        elif hasattr(report, "as_dict"):
            summary["drifted_columns_count"] = _extract_drifted_count(report.as_dict())
        return summary
    except Exception:
        pass

    try:
        from evidently.legacy.metric_preset import DataDriftPreset as LegacyDataDriftPreset
        from evidently.legacy.metrics import DatasetDriftMetric
        from evidently.legacy.report import Report as LegacyReport

        legacy_report = LegacyReport(metrics=[DatasetDriftMetric(), LegacyDataDriftPreset()])
        legacy_report.run(reference_data=ref_df, current_data=curr_df)
        legacy_report.save_html(str(out_path))

        report_dict = legacy_report.as_dict()
        summary["drifted_columns_count"] = _extract_drifted_count(report_dict)
    except Exception as exc:
        summary["error"] = str(exc)

    return summary
