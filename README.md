# Industrial Event Ranker

ML-система приоритизации инцидентов на логистическом терминале — умный помощник диспетчера. Проект в рамках курса ML System Design (MLSD).

## О проекте

На площадке одновременно работают ричтраки, погрузчики, тягачи и пеший персонал. Диспетчер получает 200–400 событий за смену, из которых 10–20 требуют немедленной реакции. Система автоматически ранжирует активные инциденты по приоритету (P1–P4), выдаёт оценку уверенности и топ-3 объясняющих признака на основе SHAP, а неуверенные случаи направляет на ручной разбор.

Модель не принимает решения о реагировании самостоятельно — окончательное решение остаётся за диспетчером.

**Стек:** Python, pandas, scikit-learn, LightGBM, CatBoost, FastAPI, Docker. Объяснения строятся по нативным SHAP-вкладам LightGBM.

## Документация

Полное описание бизнес-требований, постановки ML-задачи, метрик, архитектуры и плана работ находится в файле:

- [`docs/ml_system_design_doc.md`](docs/ml_system_design_doc.md)

Это основной источник информации о целях итерации, границах скоупа и критериях успеха.

## Установка

Рекомендуется Python 3.12+ и виртуальное окружение.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Линтеры и форматирование

В проекте используется [Ruff](https://docs.astral.sh/ruff/)..

```bash
pre-commit run --all-files
```

Ручной запуск:

```bash
ruff check . --fix
ruff format .
```

Конфигурация Ruff находится в `pyproject.toml`, хуки — в `.pre-commit-config.yaml`.

## Inference-сервис

В репозитории есть самостоятельный сервис `service/`: FastAPI API, интерфейс оператора, журнал решений, fallback и SHAP-объяснения. Он использует обученные артефакты из `reports/` и историческую выгрузку `data/incidents_raw_1.csv` для replay-очередей.

Сервис не импортирует код из `notebooks/`.

### Быстрый старт

```bash
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

# Собрать очереди, порог fallback, офлайн-метрики и latency-артефакты
python scripts/build_service_artifacts.py

# Запустить API и UI на порту 8000
uvicorn service.app:app --host 127.0.0.1 --port 8000
```

Если порт 8000 занят, укажите другой, например `--port 8010`.

После запуска доступны:

- интерфейс оператора — <http://127.0.0.1:8000/>;
- вкладка результатов и графиков нагрузки — <http://127.0.0.1:8000/results>;
- Swagger UI — <http://127.0.0.1:8000/docs>;
- health/readiness — `/api/health`, `/api/ready`;
- Prometheus-метрики — `/metrics`.

### Что показывает интерфейс

Интерфейс оператора загружает выбранную replay-очередь и показывает для каждого инцидента:

- рекомендацию модели P1–P4, уверенность и топ-3 SHAP-признака;
- независимую рекомендацию проектных правил и их объяснения;
- причины fallback для блока «Требует ручного разбора»;
- время выполнения запроса и отдельных этапов inference;
- кнопки «Принять», «Изменить приоритет» и «На ручной разбор» с записью решения в журнал.

Вкладка `/results` содержит сравнение модели и правил на test, confusion matrix, метрики по классам, долю fallback, офлайн-latency и графики нагрузочного теста.

### Основные API

| Метод  | Путь                          | Назначение                                                   |
| ------ | ----------------------------- | ------------------------------------------------------------ |
| `POST` | `/api/predict`                | Одиночный прогноз по снимку инцидента                        |
| `POST` | `/api/predict/batch`          | Батч до 500 снимков                                          |
| `GET`  | `/api/queues`                 | Список replay-очередей                                       |
| `GET`  | `/api/queue/{queue_group_id}` | Ранжированная очередь, fallback и объяснения                 |
| `POST` | `/api/decisions`              | Решение диспетчера (`accept` / `override` / `manual_review`) |
| `GET`  | `/api/results`                | Офлайн-метрики и результаты нагрузочного теста               |
| `GET`  | `/api/model/info`             | Версия модели, признаки, пороги и параметры правил           |

Пример одиночного запроса:

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d "{\"snapshot\": {\"event_type\": \"pedestrian_proximity\", \"object_type\": \"reach_truck\", \"zone_type\": \"pedestrian_path\", \"zone_hazard_level\": \"high\", \"access_mode\": \"restricted\", \"speed_mps\": 8.5, \"nearest_object_distance\": 1.2, \"distance_to_zone_border\": -0.5, \"trajectory_change\": 0.7}}"
```

### Нагрузочный тест

Сервис должен быть запущен. Для стенда с 4 воркерами:

```bash
uvicorn service.app:app --host 127.0.0.1 --port 8010 --workers 4
python scripts/load_test.py --base-url http://127.0.0.1:8010 --iterations 20 --workers 4
```

Отчёты сохраняются в `reports/load_test/`:

- `load_test.json` — полные результаты;
- `load_test_summary.csv` — сводка по сценариям;
- `load_test_requests.csv` — сырые задержки запросов;
- PNG-графики latency и throughput.

Копия `load_test.json` и графики автоматически попадают в `service/artifacts/` и `service/static/charts/`, поэтому вкладка `/results` показывает их без дополнительной настройки.

### Docker

```bash
docker build -t industrial-event-ranker:1.0.0 .
docker run --rm -p 8000:8000 industrial-event-ranker:1.0.0

# или
docker compose up --build
```

При сборке образа очереди и офлайн-метрики пересобираются из `data/incidents_raw_1.csv`. Логи решений и прогнозов монтируются через volume `service/logs/`.

### Тесты

```bash
python -m unittest discover -s tests -v
```

Тесты проверяют контракт прогноза, согласованность batch/single, правила, признаки, очереди и офлайн-артефакты. Для тестов, использующих артефакты, сначала выполните `python scripts/build_service_artifacts.py`.

### Конфигурация

Основные переменные окружения:

| Переменная                | По умолчанию                                             | Назначение                     |
| ------------------------- | -------------------------------------------------------- | ------------------------------ |
| `IER_MODEL_BUNDLE_PATH`   | `reports/model_training/04_selected_model_bundle.joblib` | Bundle soft-voting модели      |
| `IER_RULE_PARAMS_PATH`    | `reports/baseline/03_rule_params.json`                   | Параметры проектных правил     |
| `IER_LOG_DIR`             | `service/logs`                                           | Каталог журналов               |
| `IER_MAX_BATCH_SIZE`      | `500`                                                    | Максимум снимков в батче       |
| `IER_FALLBACK_CONFIDENCE` | из `offline_results.json`                                | Порог уверенности для fallback |
| `WEB_CONCURRENCY`         | `4`                                                      | Число uvicorn-воркеров         |

Архитектура, API, SLA, безопасность, GDPR, стоимость и риски подробно описаны в разделе 4 документа [`docs/ml_system_design_doc.md`](docs/ml_system_design_doc.md).
