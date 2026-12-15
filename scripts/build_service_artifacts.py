"""Сборка артефактов inference-сервиса Industrial Event Ranker.

Скрипт делает три вещи:
1. Восстанавливает replay-очереди диспетчера из `data/incidents_raw_1.csv`.
2. Считает офлайн-метрики выбранной модели и проектных правил на test split.
3. Замеряет задержку inference и сохраняет всё в `service/artifacts/`.

Запуск из корня репозитория:
python scripts/build_service_artifacts.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Консоль Windows по умолчанию может быть в cp1252 — принудительно UTF-8.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

from service import config  # noqa: E402
from service.features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    PRIORITY_ORDER,
    prepare_model_frame,
)
from service.queue_builder import build_and_save, select_demo_queue  # noqa: E402
from service.runtime import ModelRuntime  # noqa: E402


# --------------------------------------------------------------------- helpers
def metrics(y_true, y_pred, sample_weight=None) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred, sample_weight=sample_weight)),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=PRIORITY_ORDER,
                average="macro",
                zero_division=0,
                sample_weight=sample_weight,
            )
        ),
        "precision_P1": float(
            precision_score(
                y_true,
                y_pred,
                labels=["P1"],
                average="macro",
                zero_division=0,
                sample_weight=sample_weight,
            )
        ),
        "recall_P1": float(
            recall_score(
                y_true,
                y_pred,
                labels=["P1"],
                average="macro",
                zero_division=0,
                sample_weight=sample_weight,
            )
        ),
        "f1_P1": float(
            f1_score(
                y_true,
                y_pred,
                labels=["P1"],
                average="macro",
                zero_division=0,
                sample_weight=sample_weight,
            )
        ),
    }


def per_class(y_true, y_pred) -> list[dict]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=PRIORITY_ORDER, zero_division=0
    )
    return [
        {
            "priority": priority,
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, priority in enumerate(PRIORITY_ORDER)
    ]


def confusion(y_true, y_pred) -> dict:
    matrix = confusion_matrix(y_true, y_pred, labels=PRIORITY_ORDER)
    return {
        "labels": list(PRIORITY_ORDER),
        "matrix": matrix.astype(int).tolist(),
    }


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def fallback_reason_bucket(reason: str) -> str:
    text = reason.lower()
    if "clock" in text:
        return "clock_skew"
    if "качеств" in text:
        return "data_quality"
    if "неизвестн" in text:
        return "unknown_category"
    if "низк" in text and "уверен" in text:
        return "low_confidence"
    if "safety" in text:
        return "rules_conflict"
    return "other"


def normalized_importance(raw: pd.DataFrame) -> dict[str, list[dict]]:
    """Приводит имена признаков к единому виду для сравнительной таблицы."""
    prefixes = ("num__", "cat__")
    cat_values = set()
    for column in CATEGORICAL_FEATURES:
        cat_values.add(column)

    def base_name(name: str) -> str:
        clean = str(name)
        for prefix in prefixes:
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
                break
        # cat__<feature>_<value>: оставляем только имя признака.
        for column in sorted(cat_values, key=len, reverse=True):
            if clean == column or clean.startswith(column + "_"):
                return column
        return clean

    result: dict[str, list[dict]] = {}
    for model_name, group in raw.groupby("model"):
        grouped: dict[str, float] = {}
        for _, row in group.iterrows():
            feature = base_name(row["feature"])
            grouped[feature] = grouped.get(feature, 0.0) + float(row["importance"])
        total = sum(grouped.values()) or 1.0
        items = sorted(grouped.items(), key=lambda item: item[1], reverse=True)
        result[str(model_name)] = [
            {"feature": feature, "importance": round(value / total, 6)} for feature, value in items
        ]
    return result


def dataset_profile(raw: pd.DataFrame, test: pd.DataFrame, queue_index: dict) -> dict:
    labeled = test[test["expert_priority_norm"].isin(PRIORITY_ORDER)]
    distribution = []
    for priority in PRIORITY_ORDER:
        part = labeled[labeled["expert_priority_norm"] == priority]
        distribution.append(
            {
                "priority": priority,
                "snapshots": int(len(part)),
                "incidents": int(part["incident_id"].nunique()),
            }
        )
    return {
        "raw_rows": int(len(raw)),
        "valid_snapshots": int(raw["snapshot_id"].nunique()),
        "unique_incidents": int(raw["incident_id"].nunique()),
        "queues": int(queue_index.get("n_queues", 0)),
        "queue_events": int(queue_index.get("n_queue_events", 0)),
        "test_rows": int(len(test)),
        "test_labeled_snapshots": int(len(labeled)),
        "test_unique_incidents": int(labeled["incident_id"].nunique()),
        "labeled_incidents": int(labeled["incident_id"].nunique()),
        "class_distribution": distribution,
        "queue_source": queue_index.get("source"),
    }


# ------------------------------------------------------------------------ main
def main() -> None:
    started = time.perf_counter()
    artifacts_dir = config.ARTIFACTS_DIR
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "charts").mkdir(parents=True, exist_ok=True)

    print("[1/6] Восстановление очередей из сырой выгрузки…")
    queue_payload = build_and_save(config.DATA_PATH, config.QUEUE_EVENTS_PATH, config.QUEUE_INDEX_PATH)
    raw = pd.read_csv(config.DATA_PATH)
    print(
        f"      очередей: {queue_payload['n_queues']}, "
        f"событий: {queue_payload['n_queue_events']}, "
        f"demo: {queue_payload['demo_queue_group_id']}"
    )

    print("[2/6] Загрузка модели и доменов категорий…")
    runtime = ModelRuntime()
    domains = {}
    train = pd.read_csv(ROOT / "reports" / "dataset_creation" / "02_train.csv")
    for column in CATEGORICAL_FEATURES:
        domains[column] = sorted(train[column].dropna().astype(str).unique().tolist())
    with open(artifacts_dir / "category_domains.json", "w", encoding="utf-8") as f:
        json.dump(domains, f, ensure_ascii=False, indent=2)
    runtime.category_domains = {key: set(value) for key, value in domains.items()}
    print(f"      модель: {runtime.selected_model_name}, порог P1={runtime.p1_threshold:.4f}")

    print("[3/6] Оценка на validation и выбор fallback-порога…")
    validation = pd.read_csv(config.VALIDATION_SPLIT_PATH)
    validation = validation[validation["expert_priority_norm"].isin(PRIORITY_ORDER)]
    val_frame = prepare_model_frame(validation)
    val_predictions = runtime.predict_frame(val_frame, raw_frame=validation, with_explanations=False)
    val_confidences = [item["confidence"] for item in val_predictions]
    fallback_threshold = round(float(np.quantile(val_confidences, config.FALLBACK_REVIEW_QUANTILE)), 4)
    runtime.fallback_confidence_threshold = fallback_threshold
    # Пересчитываем validation-предсказания уже с выбранным порогом.
    val_predictions = runtime.predict_frame(val_frame, raw_frame=validation, with_explanations=False)
    val_manual = sum(1 for item in val_predictions if item["manual_review"])
    print(
        f"      fallback confidence={fallback_threshold}, "
        f"validation review share={val_manual / max(len(val_predictions), 1):.3%}"
    )

    print("[4/6] Оценка выбранной модели и правил на test…")
    test = pd.read_csv(config.TEST_SPLIT_PATH)
    labeled = test[test["expert_priority_norm"].isin(PRIORITY_ORDER)].copy().reset_index(drop=True)
    test_frame = prepare_model_frame(labeled)
    predictions = runtime.predict_frame(test_frame, raw_frame=labeled, with_explanations=False)
    y_true = labeled["expert_priority_norm"].to_numpy()
    weights = labeled["sample_weight_incident"].to_numpy(dtype=float)
    model_pred = np.asarray([item["priority"] for item in predictions])
    rules_pred = np.asarray([item["rules"]["priority"] for item in predictions])
    confidences = np.asarray([item["confidence"] for item in predictions])

    comparison = {
        "snapshot": [
            {"model": "soft_vote_lgbm_catboost", **metrics(y_true, model_pred)},
            {"model": "rules_gridsearch", **metrics(y_true, rules_pred)},
        ],
        "incident_weighted": [
            {"model": "soft_vote_lgbm_catboost", **metrics(y_true, model_pred, weights)},
            {"model": "rules_gridsearch", **metrics(y_true, rules_pred, weights)},
        ],
        "validation": [
            {
                "model": "soft_vote_lgbm_catboost",
                **metrics(
                    validation["expert_priority_norm"].to_numpy(),
                    np.asarray([item["priority"] for item in val_predictions]),
                    validation["sample_weight_incident"].to_numpy(dtype=float),
                ),
            },
            {
                "model": "rules_gridsearch",
                **metrics(
                    validation["expert_priority_norm"].to_numpy(),
                    np.asarray([item["rules"]["priority"] for item in val_predictions]),
                    validation["sample_weight_incident"].to_numpy(dtype=float),
                ),
            },
        ],
    }
    evaluation = {
        "snapshot": {
            "model": metrics(y_true, model_pred),
            "rules": metrics(y_true, rules_pred),
        },
        "incident_weighted": {
            "model": metrics(y_true, model_pred, weights),
            "rules": metrics(y_true, rules_pred, weights),
        },
        "confusion": {
            "labels": list(PRIORITY_ORDER),
            "model": confusion(y_true, model_pred)["matrix"],
            "rules": confusion(y_true, rules_pred)["matrix"],
        },
        "per_class": {
            "model": per_class(y_true, model_pred),
            "rules": per_class(y_true, rules_pred),
        },
    }
    print(
        "      model macro F1={:.4f}, Recall(P1)={:.4f}; rules macro F1={:.4f}, Recall(P1)={:.4f}".format(
            evaluation["snapshot"]["model"]["macro_f1"],
            evaluation["snapshot"]["model"]["recall_P1"],
            evaluation["snapshot"]["rules"]["macro_f1"],
            evaluation["snapshot"]["rules"]["recall_P1"],
        )
    )

    print("[5/6] Замеры задержки…")
    latency_started = time.perf_counter()
    features_started = time.perf_counter()
    latency_frame = prepare_model_frame(labeled)
    feature_ms = (time.perf_counter() - features_started) * 1000.0
    latency_predictions = runtime.predict_frame(latency_frame, raw_frame=labeled, with_explanations=True)
    batch_total_ms = (time.perf_counter() - latency_started) * 1000.0
    timings = latency_predictions[0]["timings"] if latency_predictions else {}

    sample_count = min(30, len(labeled))
    sample_indices = np.linspace(0, len(labeled) - 1, sample_count).astype(int).tolist()
    single_times: list[float] = []
    for index in sample_indices:
        one = labeled.iloc[[index]]
        one_frame = prepare_model_frame(one)
        t0 = time.perf_counter()
        runtime.predict_frame(one_frame, raw_frame=one, with_explanations=True)
        single_times.append((time.perf_counter() - t0) * 1000.0)

    latency = {
        "sla_target_ms": 5000,
        "sla_ok": batch_total_ms <= 5000,
        "batch": {
            "rows": int(len(labeled)),
            "total_ms": round(batch_total_ms, 2),
            "per_row_ms": round(batch_total_ms / max(len(labeled), 1), 3),
            "feature_ms": round(feature_ms, 3),
            "model_ms": round(float(timings.get("model_ms", 0.0)), 3),
            "rules_ms": round(float(timings.get("rules_ms", 0.0)), 3),
            "explain_ms": round(float(timings.get("explain_ms", 0.0)), 3),
        },
        "single": {
            "samples": int(sample_count),
            "total_ms": round(float(sum(single_times)), 2),
            "mean_ms": round(float(np.mean(single_times)), 3),
            "p50_ms": round(percentile(single_times, 50), 3),
            "p95_ms": round(percentile(single_times, 95), 3),
            "max_ms": round(float(max(single_times)), 3),
        },
    }
    print(
        f"      batch {latency['batch']['total_ms']} мс "
        f"({latency['batch']['per_row_ms']} мс/снимок), "
        f"single p95 {latency['single']['p95_ms']} мс"
    )

    manual_predictions = [item for item in predictions if item["manual_review"]]
    reason_counts: dict[str, int] = {}
    for item in manual_predictions:
        for reason in item["fallback_reasons"]:
            bucket = fallback_reason_bucket(reason)
            reason_counts[bucket] = reason_counts.get(bucket, 0) + 1
    fallback = {
        "confidence_threshold": fallback_threshold,
        "quantile": config.FALLBACK_REVIEW_QUANTILE,
        "validation_total": int(len(val_predictions)),
        "validation_manual_review_count": int(val_manual),
        "validation_manual_review_share": round(val_manual / max(len(val_predictions), 1), 4),
        "test_total": int(len(predictions)),
        "test_manual_review_count": int(len(manual_predictions)),
        "test_manual_review_share": round(len(manual_predictions) / max(len(predictions), 1), 4),
        "test_reason_counts": reason_counts,
        "test_low_confidence_share": round(float(np.mean(confidences < fallback_threshold)), 4),
    }

    importance_raw = pd.read_csv(config.FEATURE_IMPORTANCE_PATH)
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "note": (
            "Офлайн-оценка на замороженном test split. Выбор модели и порога P1 "
            "выполнен на validation; test не использовался для настройки. "
            "Incident-weighted метрики дают каждому инциденту суммарный вес 1."
        ),
        "model_version": runtime.selected_model_name,
        "threshold": {
            "p1_threshold": round(float(runtime.p1_threshold), 6),
            "selection_status": runtime.bundle.get("selection_status"),
            "validation_recall_target": runtime.bundle.get("validation_recall_target"),
        },
        "dataset": dataset_profile(raw, test, queue_payload),
        "evaluation": evaluation,
        "comparison": comparison,
        "fallback": fallback,
        "latency": latency,
        "feature_importance": normalized_importance(importance_raw),
        "model": runtime.model_info(),
        "sources": {
            "data": str(config.DATA_PATH),
            "bundle": str(config.MODEL_BUNDLE_PATH),
            "rule_params": str(config.RULE_PARAMS_PATH),
            "test_split": str(config.TEST_SPLIT_PATH),
            "validation_split": str(config.VALIDATION_SPLIT_PATH),
            "feature_importance": str(config.FEATURE_IMPORTANCE_PATH),
        },
    }
    with open(config.OFFLINE_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[6/6] Готово за {time.perf_counter() - started:.1f} c → {config.OFFLINE_RESULTS_PATH}")
    print(f"      demo queue: {select_demo_queue(pd.DataFrame(queue_payload['queues']))}")


if __name__ == "__main__":
    main()
