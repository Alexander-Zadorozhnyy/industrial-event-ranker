"""FastAPI-приложение Industrial Event Ranker: inference API + интерфейс оператора."""

from __future__ import annotations

import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from . import config
from .features import prepare_model_frame, prepare_raw_snapshot
from .runtime import ModelRuntime
from .schemas import BatchPredictRequest, DecisionRequest
from .store import DecisionLog, QueueStore, ResultsStore, queue_display_name, rank_queue

RAW_NUMERIC_HINTS = {
    "speed_mps",
    "heading_deg",
    "acceleration",
    "trajectory_change",
    "distance_to_zone_border",
    "nearest_object_distance",
    "time_of_day",
    "day_of_week",
    "incident_duration_sec",
    "n_observations",
}


class RequestStats:
    """Лёгкие in-memory метрики запросов для панели оператора."""

    def __init__(self, window: int = 500):
        self.latencies: deque[float] = deque(maxlen=window)
        self.requests = 0
        self.errors = 0
        self.manual_review = 0

    def observe(self, latency_ms: float, manual_review: bool = False, error: bool = False) -> None:
        self.requests += 1
        self.errors += int(error)
        self.manual_review += int(manual_review)
        if not error:
            self.latencies.append(float(latency_ms))

    def snapshot(self) -> dict:
        values = np.asarray(self.latencies, dtype=float)
        if values.size == 0:
            stats = {"p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
        else:
            stats = {
                "p50_ms": round(float(np.percentile(values, 50)), 2),
                "p95_ms": round(float(np.percentile(values, 95)), 2),
                "p99_ms": round(float(np.percentile(values, 99)), 2),
                "max_ms": round(float(values.max()), 2),
            }
        return {
            "requests": self.requests,
            "errors": self.errors,
            "manual_review": self.manual_review,
            **stats,
            "window": len(values),
        }


runtime: ModelRuntime | None = None
queue_store = QueueStore()
results_store = ResultsStore()
decision_log = DecisionLog()
request_stats = RequestStats()
templates = Jinja2Templates(directory=str(config.TEMPLATES_DIR))


@asynccontextmanager
async def lifespan(app: FastAPI):
    global runtime
    runtime = ModelRuntime()
    runtime.load_fallback_threshold()
    yield


app = FastAPI(
    title="Industrial Event Ranker — inference service",
    version="1.0.0",
    description=(
        "Сервис приоритизации инцидентов логистического терминала: "
        "soft-voting LightGBM + CatBoost, проектные правила, SHAP-объяснения, "
        "fallback и журнал решений диспетчера."
    ),
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")


# --------------------------------------------------------------------------- io
def _payload_to_frames(payloads: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    started = time.perf_counter()
    frame = pd.DataFrame(payloads)
    if frame.empty:
        raise HTTPException(status_code=422, detail="Пустой список снимков")
    has_raw_inputs = any(col in frame.columns for col in RAW_NUMERIC_HINTS)
    if has_raw_inputs:
        raw = prepare_raw_snapshot(frame)
    else:
        raw = frame.copy()
        for col, default in [
            ("has_clock_skew", False),
            ("manual_review_required", False),
            ("quality_review_required", False),
        ]:
            if col not in raw.columns:
                raw[col] = default
    model_frame = prepare_model_frame(raw)
    feature_ms = (time.perf_counter() - started) * 1000.0
    return model_frame, raw, feature_ms


def _serialize_prediction(prediction: dict, source: dict[str, Any]) -> dict:
    meta_fields = [
        "incident_id",
        "snapshot_id",
        "snapshot_time",
        "queue_id",
        "queue_group_id",
        "dispatcher_session_id",
        "queue_refresh_time",
        "event_type",
        "object_type",
        "zone_id",
        "zone_type",
        "zone_hazard_level",
        "access_mode",
        "nearest_object_type",
        "nearest_object_distance",
        "speed_mps",
        "distance_to_zone_border",
        "trajectory_change",
        "x",
        "y",
        "expert_priority_norm",
        "historical_priority_norm",
        "manual_review_required",
        "has_conflicting_snapshot",
        "has_clock_skew",
    ]
    meta = {}
    for key in meta_fields:
        if key not in source:
            continue
        value = source[key]
        if isinstance(value, (pd.Timestamp, datetime)):
            value = value.isoformat()
        elif value is pd.NA or (isinstance(value, float) and np.isnan(value)):
            value = None
        elif isinstance(value, (np.integer, np.floating)):
            value = value.item()
        meta[key] = value
    return {"incident": meta, "prediction": prediction}


def _require_runtime() -> ModelRuntime:
    if runtime is None:  # pragma: no cover - защита на случай вызова без lifespan
        raise HTTPException(status_code=503, detail="Модель ещё загружается")
    return runtime


# ------------------------------------------------------------------------- api
@app.get("/health", include_in_schema=False)
@app.get("/api/health", tags=["service"])
def health() -> dict:
    return {
        "status": "ok",
        "service": "industrial-event-ranker",
        "model_loaded": runtime is not None,
        "timestamp": datetime.now(UTC).isoformat(),
    }


@app.get("/ready", include_in_schema=False)
@app.get("/api/ready", tags=["service"])
def ready() -> dict:
    model_ready = runtime is not None
    queue_ready = queue_store.events_path.exists()
    status = "ready" if model_ready and queue_ready else "not_ready"
    return {
        "status": status,
        "model_loaded": model_ready,
        "queue_artifacts": queue_ready,
        "offline_results": results_store.path.exists(),
    }


@app.get("/api/model/info", tags=["model"])
def model_info() -> dict:
    engine = _require_runtime()
    return {
        **engine.model_info(),
        "fallback_rules": [
            "clock skew",
            "проверка качества входных данных",
            "неизвестные категории",
            "низкая уверенность",
            "конфликт с safety-правилом",
        ],
        "model_family": "soft voting (LightGBM + CatBoost)",
    }


@app.post("/api/predict", tags=["inference"])
def predict(body: dict[str, Any] = Body(...), with_explanations: bool = Query(True)) -> dict:
    # Синхронный endpoint: FastAPI выполняет его в threadpool, поэтому
    # CPU-bound inference не блокирует event loop и параллельные запросы.
    engine = _require_runtime()
    started = time.perf_counter()
    payload = body.get("snapshot", body)
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Поле snapshot должно быть объектом")

    model_frame, raw_frame, feature_ms = _payload_to_frames([payload])
    prediction = engine.predict_frame(
        model_frame, raw_frame=raw_frame, with_explanations=with_explanations
    )[0]
    total_ms = (time.perf_counter() - started) * 1000.0
    request_stats.observe(total_ms, prediction["manual_review"])
    request_id = uuid.uuid4().hex
    timings = {
        **prediction["timings"],
        "feature_ms": round(feature_ms, 3),
        "request_total_ms": round(total_ms, 3),
    }
    response = {
        "request_id": request_id,
        "model_version": engine.selected_model_name,
        "prediction": prediction,
        "timings": timings,
    }
    _append_prediction_log(
        {
            "request_id": request_id,
            "endpoint": "/api/predict",
            "incident_id": payload.get("incident_id"),
            "snapshot_id": payload.get("snapshot_id"),
            "priority": prediction["priority"],
            "confidence": prediction["confidence"],
            "manual_review": prediction["manual_review"],
            "rules_priority": prediction["rules"]["priority"],
            "timings": timings,
        }
    )
    return response


@app.post("/api/predict/batch", tags=["inference"])
def predict_batch(payload: BatchPredictRequest) -> dict:
    engine = _require_runtime()
    if len(payload.snapshots) > config.MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=422,
            detail=f"Максимум {config.MAX_BATCH_SIZE} снимков в одном запросе",
        )
    started = time.perf_counter()
    model_frame, raw_frame, feature_ms = _payload_to_frames(payload.snapshots)
    predictions = engine.predict_frame(
        model_frame,
        raw_frame=raw_frame,
        with_explanations=payload.with_explanations,
    )
    total_ms = (time.perf_counter() - started) * 1000.0
    request_stats.observe(total_ms, any(item["manual_review"] for item in predictions))
    first_timings = predictions[0]["timings"] if predictions else {}
    return {
        "count": len(predictions),
        "model_version": engine.selected_model_name,
        "predictions": [
            _serialize_prediction(prediction, source)
            for prediction, source in zip(predictions, payload.snapshots, strict=False)
        ],
        "timings": {
            **{k: v for k, v in first_timings.items() if k != "total_ms"},
            "feature_ms": round(feature_ms, 3),
            "request_total_ms": round(total_ms, 3),
            "per_row_ms": round(total_ms / max(len(predictions), 1), 3),
        },
    }


@app.get("/api/queues", tags=["queues"])
def queues(
    limit: int = Query(80, ge=1, le=500),
    query: str | None = Query(None, max_length=120),
) -> dict:
    items = queue_store.list_queues(limit=limit, query=query)
    return {
        "count": len(items),
        "demo_queue_group_id": queue_store.demo_queue_group_id,
        "queues": items,
    }


@app.get("/api/queue/{queue_group_id}", tags=["queues"])
def get_queue(queue_group_id: str, with_explanations: bool = Query(True)) -> dict:
    engine = _require_runtime()
    started = time.perf_counter()
    events = queue_store.get_queue(queue_group_id)
    if not events:
        raise HTTPException(status_code=404, detail="Очередь не найдена")
    model_frame, raw_frame, feature_ms = _payload_to_frames(events)
    predictions = engine.predict_frame(
        model_frame, raw_frame=raw_frame, with_explanations=with_explanations
    )
    total_ms = (time.perf_counter() - started) * 1000.0
    items = [
        _serialize_prediction(prediction, source)
        for prediction, source in zip(predictions, events, strict=False)
    ]
    ranked = rank_queue(items)
    request_stats.observe(total_ms, bool(ranked["manual_review"]))
    summary = queue_store.queue_summary(queue_group_id)
    first_timings = predictions[0]["timings"] if predictions else {}
    return {
        "queue": {
            "queue_group_id": queue_group_id,
            "display_name": queue_display_name(summary),
            "summary": summary,
        },
        "ranked": ranked["ranked"],
        "manual_review": ranked["manual_review"],
        "counts": {
            "total": len(items),
            "ranked": len(ranked["ranked"]),
            "manual_review": len(ranked["manual_review"]),
            "p1": sum(1 for item in items if item["prediction"]["priority"] == "P1"),
        },
        "model_version": engine.selected_model_name,
        "timings": {
            **{k: v for k, v in first_timings.items() if k != "total_ms"},
            "feature_ms": round(feature_ms, 3),
            "request_total_ms": round(total_ms, 3),
            "per_row_ms": round(total_ms / max(len(items), 1), 3),
        },
    }


@app.post("/api/decisions", tags=["decisions"])
def create_decision(decision: DecisionRequest) -> dict:
    event = decision.model_dump()
    event["action"] = decision.action
    event["source"] = "operator_ui"
    return {"status": "logged", "decision": decision_log.append(event)}


@app.get("/api/decisions", tags=["decisions"])
def list_decisions(limit: int = Query(50, ge=1, le=500)) -> dict:
    return {
        "summary": decision_log.summary(),
        "decisions": decision_log.tail(limit=limit),
    }


@app.get("/api/requests/stats", tags=["service"])
def request_statistics() -> dict:
    return {**request_stats.snapshot(), "decisions": decision_log.summary()}


@app.get("/api/results", tags=["results"])
def results() -> dict:
    engine = _require_runtime()
    offline = results_store.offline()
    load_test = results_store.load_test()
    return {
        "model": engine.model_info(),
        "offline": offline,
        "load_test": load_test,
        "decisions": decision_log.summary(),
        "service": {
            "fallback_confidence_threshold": engine.fallback_confidence_threshold,
            "queue_events_path": str(queue_store.events_path),
            "queue_events_available": queue_store.events_path.exists(),
        },
    }


@app.get("/metrics", include_in_schema=False, response_class=PlainTextResponse)
def prometheus_metrics() -> str:
    stats = request_stats.snapshot()
    decisions = decision_log.summary()
    lines = [
        "# HELP ier_requests_total Total inference requests",
        "# TYPE ier_requests_total counter",
        f"ier_requests_total {stats['requests']}",
        "# HELP ier_request_errors_total Total failed requests",
        "# TYPE ier_request_errors_total counter",
        f"ier_request_errors_total {stats['errors']}",
        "# HELP ier_manual_review_total Requests with fallback",
        "# TYPE ier_manual_review_total counter",
        f"ier_manual_review_total {stats['manual_review']}",
        "# HELP ier_request_p95_ms P95 request latency in ms",
        "# TYPE ier_request_p95_ms gauge",
        f"ier_request_p95_ms {stats['p95_ms'] or 0}",
        "# HELP ier_decisions_total Logged dispatcher decisions",
        "# TYPE ier_decisions_total counter",
        f"ier_decisions_total {decisions['total']}",
        "# HELP ier_overrides_total Logged priority overrides",
        "# TYPE ier_overrides_total counter",
        f"ier_overrides_total {decisions['overrides']}",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- ui
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def operator_page(request: Request):
    return templates.TemplateResponse(
        request,
        "operator.html",
        {
            "demo_queue": queue_store.demo_queue_group_id,
            "model_name": runtime.selected_model_name if runtime else "загрузка…",
        },
    )


@app.get("/results", response_class=HTMLResponse, include_in_schema=False)
def results_page(request: Request):
    return templates.TemplateResponse(request, "results.html", {})


@app.exception_handler(404)
async def not_found(request: Request, exc: HTTPException):  # noqa: ARG001
    if request.url.path.startswith("/api/"):
        return JSONResponse(status_code=404, content={"detail": "Not found"})
    return templates.TemplateResponse(
        request, "operator.html", {"demo_queue": None}, status_code=404
    )


def _append_prediction_log(record: dict) -> None:
    if not config.PREDICTIONS_LOG_PATH:
        return
    try:
        config.PREDICTIONS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        import json

        with open(config.PREDICTIONS_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        # Логирование не должно ломать выдачу прогноза.
        pass


def run() -> None:  # pragma: no cover - CLI entrypoint
    import uvicorn

    uvicorn.run("service.app:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":  # pragma: no cover
    run()
