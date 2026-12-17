"""Оркестратор запуска шагов 01–06 локального пайплайна мониторинга."""

from __future__ import annotations

from monitoring.data import load_and_split_data, simulate_drift
from monitoring.drift_report import run_evidently_drift_report
from monitoring.exporter import export_metrics_to_prometheus
from monitoring.fairness import compute_fairness_by_sex
from monitoring.model import (
    compute_classification_metrics,
    predict_labels,
    train_model,
)


def main() -> None:
    """Последовательно выполнить шаги 01–06 локального пайплайна мониторинга."""
    # 01
    x_ref, x_curr, y_ref, y_curr, cat_cols = load_and_split_data()
    print(
        f"[01] Данные загружены: reference={len(x_ref)}, "
        f"current={len(x_curr)}, cat_cols={len(cat_cols)}"
    )

    # 02
    model = train_model(x_ref, y_ref, cat_cols)
    pred_ref = predict_labels(model, x_ref)
    pred_curr_clean = predict_labels(model, x_curr)

    metrics_ref = compute_classification_metrics(y_ref, pred_ref)
    metrics_curr_clean = compute_classification_metrics(y_curr, pred_curr_clean)
    print(
        f"[02] Модель обучена. F1 (ref): {metrics_ref['f1']:.4f} | "
        f"F1 (current clean): {metrics_curr_clean['f1']:.4f}"
    )

    # 03
    x_curr_drift, y_curr_drift = simulate_drift(
        x_curr,
        y_curr,
        age_shift=20.0,
        target_class_1_share=0.15,
    )
    pred_curr_drift = predict_labels(model, x_curr_drift)
    metrics_curr_drift = compute_classification_metrics(y_curr_drift, pred_curr_drift)
    print(f"[03] Дрифт симулирован. F1 (current drifted): {metrics_curr_drift['f1']:.4f}")

    # 04
    ref_for_evidently = x_ref.copy()
    ref_for_evidently["target"] = y_ref
    curr_for_evidently = x_curr_drift.copy()
    curr_for_evidently["target"] = y_curr_drift

    drift_info = run_evidently_drift_report(ref_for_evidently, curr_for_evidently)
    print(f"[04] Evidently: {drift_info}")

    # 05
    sex_col = "sex" if "sex" in x_ref.columns else "personal_status"
    fairness_ref = compute_fairness_by_sex(x_ref, y_ref, pred_ref, sex_col=sex_col)
    fairness_drift = compute_fairness_by_sex(
        x_curr_drift, y_curr_drift, pred_curr_drift, sex_col=sex_col
    )
    print(f"[05] Fairness по {sex_col} (ref gaps): {fairness_ref.get('gaps')}")
    print(f"[05] Fairness по {sex_col} (drifted gaps): {fairness_drift.get('gaps')}")

    # 06
    f1_gap_val = fairness_drift.get("gaps", {}).get("f1_gap")
    export_metrics_to_prometheus(
        f1_ref=metrics_ref["f1"],
        f1_curr_drifted=metrics_curr_drift["f1"],
        fairness_f1_gap=f1_gap_val,
        port=8000,
        keep_alive_seconds=120,
    )


if __name__ == "__main__":
    main()
