"""HTTP-экспортер метрик качества модели и fairness в Prometheus."""

from __future__ import annotations

import time

import numpy as np
from prometheus_client import Gauge, start_http_server


def export_metrics_to_prometheus(
    f1_ref: float,
    f1_curr_drifted: float,
    fairness_f1_gap: float | None = None,
    port: int = 8000,
    keep_alive_seconds: int = 120,
) -> None:
    """Опубликовать метрики качества модели и fairness на HTTP-эндпоинте ``/metrics``.

    Args:
        f1_ref: Базовое значение F1 на эталонной выборке.
        f1_curr_drifted: Значение F1 на текущей выборке после симуляции дрифта.
        fairness_f1_gap: Опциональный разрыв F1 между группами по чувствительному признаку.
        port: Порт для запуска HTTP-экспортера Prometheus.
        keep_alive_seconds: Время работы процесса экспортера до завершения.
    """
    g_f1_ref = Gauge("model_f1_reference", "F1 score on reference dataset")
    g_f1_curr = Gauge("model_f1_current", "F1 score on current (possibly drifted) dataset")
    g_f1_gap = Gauge("model_fairness_sex_f1_gap", "Max-min F1 gap across sex groups")

    g_f1_ref.set(f1_ref)
    g_f1_curr.set(f1_curr_drifted)
    if fairness_f1_gap is not None and not np.isnan(fairness_f1_gap):
        g_f1_gap.set(fairness_f1_gap)

    start_http_server(port)
    print(f"\nPrometheus exporter запущен: http://localhost:{port}/metrics")
    print("Нажмите Ctrl+C для остановки.")
    try:
        time.sleep(keep_alive_seconds)
    except KeyboardInterrupt:
        pass
