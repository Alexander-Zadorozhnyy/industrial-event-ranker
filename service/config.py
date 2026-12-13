"""Конфигурация inference-сервиса Industrial Event Ranker."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVICE_ROOT = PROJECT_ROOT / "service"
ARTIFACTS_DIR = Path(os.environ.get("IER_ARTIFACTS_DIR", SERVICE_ROOT / "artifacts"))
LOG_DIR = Path(os.environ.get("IER_LOG_DIR", SERVICE_ROOT / "logs"))
TEMPLATES_DIR = SERVICE_ROOT / "templates"
STATIC_DIR = SERVICE_ROOT / "static"

DATA_PATH = Path(os.environ.get("IER_DATA_PATH", PROJECT_ROOT / "data" / "incidents_raw_1.csv"))
MODEL_BUNDLE_PATH = Path(
    os.environ.get(
        "IER_MODEL_BUNDLE_PATH",
        PROJECT_ROOT / "reports" / "model_training" / "04_selected_model_bundle.joblib",
    )
)
RULE_PARAMS_PATH = Path(
    os.environ.get(
        "IER_RULE_PARAMS_PATH", PROJECT_ROOT / "reports" / "baseline" / "03_rule_params.json"
    )
)
TEST_SPLIT_PATH = Path(
    os.environ.get(
        "IER_TEST_SPLIT_PATH", PROJECT_ROOT / "reports" / "dataset_creation" / "02_test.csv"
    )
)
VALIDATION_SPLIT_PATH = Path(
    os.environ.get(
        "IER_VALIDATION_SPLIT_PATH",
        PROJECT_ROOT / "reports" / "dataset_creation" / "02_validation.csv",
    )
)
MODEL_TRAINING_SUMMARY_PATH = Path(
    os.environ.get(
        "IER_MODEL_TRAINING_SUMMARY_PATH",
        PROJECT_ROOT / "reports" / "model_training" / "04_model_training_summary.json",
    )
)
MODEL_COMPARISON_PATH = Path(
    os.environ.get(
        "IER_MODEL_COMPARISON_PATH",
        PROJECT_ROOT / "reports" / "model_training" / "04_model_comparison_metrics.csv",
    )
)
FEATURE_IMPORTANCE_PATH = Path(
    os.environ.get(
        "IER_FEATURE_IMPORTANCE_PATH",
        PROJECT_ROOT / "reports" / "model_training" / "04_feature_importance.csv",
    )
)

QUEUE_EVENTS_PATH = Path(
    os.environ.get("IER_QUEUE_EVENTS_PATH", ARTIFACTS_DIR / "queue_events.csv")
)
QUEUE_INDEX_PATH = Path(os.environ.get("IER_QUEUE_INDEX_PATH", ARTIFACTS_DIR / "queue_index.json"))
OFFLINE_RESULTS_PATH = Path(
    os.environ.get("IER_OFFLINE_RESULTS_PATH", ARTIFACTS_DIR / "offline_results.json")
)
LOAD_TEST_PATH = Path(os.environ.get("IER_LOAD_TEST_PATH", ARTIFACTS_DIR / "load_test.json"))
DECISIONS_LOG_PATH = Path(os.environ.get("IER_DECISIONS_LOG_PATH", LOG_DIR / "decisions.jsonl"))
PREDICTIONS_LOG_PATH = Path(
    os.environ.get("IER_PREDICTIONS_LOG_PATH", LOG_DIR / "predictions.jsonl")
)

# Порог уверенности для fallback. В build-скрипте пересчитывается на validation
# и сохраняется в offline_results.json; здесь — значение по умолчанию.
FALLBACK_CONFIDENCE_THRESHOLD = float(os.environ.get("IER_FALLBACK_CONFIDENCE", "0.5"))
# Доля validation-снимков, которые допускается отправить на ручной разбор по уверенности.
FALLBACK_REVIEW_QUANTILE = float(os.environ.get("IER_FALLBACK_REVIEW_QUANTILE", "0.05"))

MAX_BATCH_SIZE = int(os.environ.get("IER_MAX_BATCH_SIZE", "500"))
DEFAULT_QUEUE_LIMIT = int(os.environ.get("IER_DEFAULT_QUEUE_LIMIT", "40"))
