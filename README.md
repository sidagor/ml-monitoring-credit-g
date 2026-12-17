# ML Monitoring — `credit-g`

Пайплайн мониторинга качества, дрифта данных и fairness ML-модели на датасете **`credit-g`** с формированием отчёта **Evidently**, экспортом метрик в **Prometheus** и настройкой алертинга при падении `F1-score`.

## Основные возможности

- **Оценка качества и fairness**: расчёт эталонного `F1` (`model_f1_reference`), текущего `F1` на сдвинутых данных (`model_f1_current`) и разрыва `F1` между группами (`model_fairness_sex_f1_gap`, анализ чувствительного признака `personal_status` / групп по полу).
- **Отчёт о дрифте данных**: генерация HTML-отчёта **Evidently** (`artifacts/drift_report.html`) для сравнения референсной и текущей выборок.
- **Симуляция дрифта**: настраиваемая функция `simulate_drift` (сдвиг признаков, например `age_shift`, и изменение распределения целевого класса `target_class_1_share`) для воспроизводимой проверки сценариев деградации.
- **Экспорт метрик и алерты**: HTTP-эндпоинт `/metrics` (`http://localhost:8000/metrics`), конфигурация скрапинга `prometheus.yml` и правило срабатывания `ModelF1ScoreDropped` в `alerts.yml` при `model_f1_current < 0.60`.

## Структура проекта

```text
ml-monitoring-credit-g/
├── artifacts/
│   └── drift_report.html       # Генерируемый отчёт Evidently о дрифте данных
├── src/
│   └── monitoring/
│       └── pipeline.py         # Обучение/оценка, симуляция дрифта, отчёт и экспортер :8000
├── tests/                      # Автотесты (pytest)
├── alerts.yml                  # Правила алертинга Prometheus (ModelF1ScoreDropped)
├── prometheus.yml              # Конфигурация сбора метрик Prometheus
├── pyproject.toml              # Зависимости (Poetry) и настройки ruff / pytest
├── screenshots                 # Скриншоты работы Prometheus
└── README.md

```

## Требования и окружение

- **ОС**: Windows (проверено в PowerShell)
- **Python**: `3.12`
- **Управление зависимостями**: `Poetry`
- **Мониторинг и алертинг**: бинарный дистрибутив Prometheus (`prometheus.exe`, `promtool.exe`)

## Установка зависимостей

Выполните из корня репозитория:

```powershell
poetry install
```

## Запуск

### 1. Запуск пайплайна и экспортера метрик

Из корня проекта запустите пайплайн с экспортером метрик (по умолчанию слушает `http://localhost:8000/metrics`):

```powershell
poetry run python -m monitoring.pipeline
```

Проверить отдачу метрик можно в браузере по адресу `http://localhost:8000/metrics` или в PowerShell:

```powershell
Invoke-WebRequest -Uri "http://localhost:8000/metrics" -UseBasicParsing | Select-Object -ExpandProperty Content
```

Ключевые метрики приложения:
- `model_f1_reference` — `F1-score` на референсной выборке;
- `model_f1_current` — `F1-score` на текущей (сдвинутой) выборке;
- `model_fairness_sex_f1_gap` — разница между максимальным и минимальным `F1-score` по группам.

### 2. Проверка конфигурации и запуск Prometheus

1. Распакуйте архив `prometheus-*-windows-amd64.zip` в удобную директорию (например, `<путь\к\prometheus>`).
2. Из корня репозитория проверьте конфигурацию и правила через `promtool.exe` (укажите путь к распакованному бинарнику):

```powershell
& "<путь\к\prometheus>\promtool.exe" check config .\prometheus.yml
& "<путь\к\prometheus>\promtool.exe" check rules .\alerts.yml
```

3. Запустите сервер Prometheus из корня репозитория:

```powershell
& "<путь\к\prometheus>\prometheus.exe" --config.file=.\prometheus.yml
```

4. Откройте веб-интерфейс Prometheus:
   - `http://localhost:9090/targets` — убедитесь, что таргет экспортера метрик в статусе **`UP`**;
   - `http://localhost:9090/alerts` — проверьте правило **`ModelF1ScoreDropped`** (`model_f1_current < 0.60`, `for: 1m`): при падении метрики ниже порога правило переходит из `inactive` в `pending`, а затем в `firing`.

## Конфигурация Prometheus и алерта

`prometheus.yml`:

```yaml
global:
  scrape_interval: 15s
  evaluation_interval: 15s

rule_files:
  - alerts.yml

scrape_configs:
  - job_name: ml_monitoring
    static_configs:
      - targets: ["localhost:8000"]
```

`alerts.yml`:

```yaml
groups:
  - name: ml_model_monitoring
    rules:
      - alert: ModelF1ScoreDropped
        expr: model_f1_current < 0.60
        for: 1m
        labels:
          severity: warning
        annotations:
          summary: "Упал F1-score модели в мониторинге"
          description: "Текущее значение model_f1_current={{ $value }} ниже порога 0.60."
```

## Проверка качества кода и тесты

Выполните из корня репозитория:

```powershell
poetry run ruff check src tests
poetry run ruff format --check src tests
poetry run pytest
```
