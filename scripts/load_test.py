"""Нагрузочный тест inference-сервиса Industrial Event Ranker.

Поднимает конкурентную нагрузку на запущенный uvicorn (stdlib urllib, без
дополнительных зависимостей), собирает задержки и пропускную способность,
строит графики и сохраняет отчёты:

reports/load_test/load_test.json
reports/load_test/load_test_requests.csv
reports/load_test/*.png
service/artifacts/load_test.json   (для вкладки «Результаты»)
service/static/charts/*.png        (графики для UI)

Пример:
\python scripts/load_test.py --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

from service import config  # noqa: E402

REPORT_DIR = ROOT / "reports" / "load_test"
CHART_DIR = config.STATIC_DIR / "charts"


# --------------------------------------------------------------------- helpers
def call(url: str, payload: dict | None, timeout: float = 30.0) -> dict:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            elapsed = (time.perf_counter() - started) * 1000.0
            parsed = json.loads(body) if body else {}
            return {"ok": True, "latency_ms": elapsed, "body": parsed, "status": response.status}
    except urllib.error.HTTPError as exc:  # сервер ответил ошибкой
        elapsed = (time.perf_counter() - started) * 1000.0
        text = exc.read().decode("utf-8", errors="replace")
        return {"ok": False, "latency_ms": elapsed, "status": exc.code, "error": text[:500]}
    except Exception as exc:  # noqa: BLE001 - сетевые ошибки тоже считаем
        elapsed = (time.perf_counter() - started) * 1000.0
        return {"ok": False, "latency_ms": elapsed, "status": None, "error": repr(exc)[:500]}


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q / 100.0 * len(ordered)) - 1))
    return float(ordered[index])


def summarize_latencies(values: list[float]) -> dict:
    if not values:
        return {"p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
    return {
        "p50_ms": round(statistics.median(values), 2),
        "p95_ms": round(percentile(values, 95), 2),
        "p99_ms": round(percentile(values, 99), 2),
        "max_ms": round(max(values), 2),
    }


# -------------------------------------------------------------------- payloads
def load_payloads(batch_size: int) -> tuple[dict, list[dict], str]:
    events = pd.read_csv(config.QUEUE_EVENTS_PATH)
    index_path = config.QUEUE_INDEX_PATH
    demo_queue = None
    if index_path.exists():
        with open(index_path, encoding="utf-8") as f:
            demo_queue = json.load(f).get("demo_queue_group_id")
    if not demo_queue:
        demo_queue = str(events["queue_group_id"].iloc[0])

    columns = [
        "incident_id",
        "snapshot_id",
        "snapshot_time",
        "queue_id",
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
        "heading_deg",
        "acceleration",
        "trajectory_change",
        "distance_to_zone_border",
        "secondary_object_distance",
        "event_source",
        "previous_incidents_count",
        "time_of_day",
        "day_of_week",
        "incident_duration_sec",
        "n_observations",
        "has_clock_skew",
        "x",
        "y",
    ]
    columns = [c for c in columns if c in events.columns]
    sample = events[columns].dropna(subset=["incident_id"]).reset_index(drop=True)
    sample = sample.where(pd.notna(sample), None)

    def clean(record: dict) -> dict:
        out = {}
        for key, value in record.items():
            if value is None:
                out[key] = None
            elif isinstance(value, float) and math.isnan(value):
                out[key] = None
            elif hasattr(value, "isoformat"):
                out[key] = value.isoformat()
            else:
                out[key] = value
        return out

    single = clean(sample.iloc[0].to_dict())
    batch_rows = [clean(row) for row in sample.head(batch_size).to_dict(orient="records")]
    return single, batch_rows, demo_queue


# -------------------------------------------------------------------- load test
def run_scenario(
    name: str,
    label: str,
    endpoint: str,
    request_factory: Callable[[int], tuple[str, dict | None]],
    concurrencies: list[int],
    iterations: int,
    warmup: int = 3,
) -> dict:
    results = []
    request_rows = []
    for concurrency in concurrencies:
        # Прогрев соединения и кэшей модели перед замером.
        for _ in range(warmup):
            call(*request_factory(0))

        latencies: list[float] = []
        errors = 0
        server_model: list[float] = []
        server_feature: list[float] = []
        server_total: list[float] = []
        lock = threading.Lock()

        def worker(worker_id: int) -> None:
            nonlocal errors
            for _ in range(iterations):
                url, payload = request_factory(worker_id)
                outcome = call(url, payload)
                with lock:
                    latencies.append(outcome["latency_ms"])
                    request_rows.append(
                        {
                            "scenario": name,
                            "concurrency": concurrency,
                            "ok": outcome["ok"],
                            "status": outcome["status"],
                            "latency_ms": round(outcome["latency_ms"], 3),
                        }
                    )
                    if not outcome["ok"]:
                        errors += 1
                        continue
                    body = outcome.get("body") or {}
                    timings = body.get("timings") or {}
                    if isinstance(timings.get("model_ms"), (int, float)):
                        server_model.append(float(timings["model_ms"]))
                    if isinstance(timings.get("feature_ms"), (int, float)):
                        server_feature.append(float(timings["feature_ms"]))
                    if isinstance(timings.get("request_total_ms"), (int, float)):
                        server_total.append(float(timings["request_total_ms"]))

        threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(concurrency)]
        started = time.perf_counter()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        wall = max(time.perf_counter() - started, 1e-9)

        row = {
            "concurrency": concurrency,
            "requests": len(latencies),
            "errors": errors,
            "rps": round(len(latencies) / wall, 3),
            "wall_seconds": round(wall, 3),
            **summarize_latencies(latencies),
            "model_ms_p50": round(statistics.median(server_model), 3) if server_model else None,
            "feature_ms_p50": round(statistics.median(server_feature), 3) if server_feature else None,
            "server_total_ms_p50": round(statistics.median(server_total), 3) if server_total else None,
        }
        results.append(row)
        print(
            f"  {name:>14} c={concurrency:<2} rps={row['rps']:>7} "
            f"p50={row['p50_ms']} p95={row['p95_ms']} err={errors}"
        )
    return {
        "id": name,
        "label": label,
        "endpoint": endpoint,
        "iterations_per_worker": iterations,
        "results": results,
        "requests": request_rows,
    }


# ---------------------------------------------------------------------- charts
def render_charts(scenario: dict) -> dict[str, str]:
    chart_paths: dict[str, str] = {}
    results = scenario["results"]
    if not results:
        return chart_paths
    concurrency = [row["concurrency"] for row in results]

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=140)
    for key, label, color in [
        ("p50_ms", "p50", "#2563eb"),
        ("p95_ms", "p95", "#ea8a0b"),
        ("p99_ms", "p99", "#dc2626"),
    ]:
        ax.plot(concurrency, [row[key] for row in results], marker="o", label=label, color=color)
    ax.set_title(f"{scenario['label']}: задержка от конкурентности")
    ax.set_xlabel("Параллельных клиентов")
    ax.set_ylabel("Задержка, мс")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    latency_path = REPORT_DIR / f"{scenario['id']}_latency.png"
    fig.savefig(latency_path)
    plt.close(fig)
    chart_paths["latency"] = latency_path.name

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=140)
    ax.bar([str(value) for value in concurrency], [row["rps"] for row in results], color="#0f766e")
    ax.set_title(f"{scenario['label']}: пропускная способность")
    ax.set_xlabel("Параллельных клиентов")
    ax.set_ylabel("Запросов в секунду")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    rps_path = REPORT_DIR / f"{scenario['id']}_throughput.png"
    fig.savefig(rps_path)
    plt.close(fig)
    chart_paths["throughput"] = rps_path.name
    return chart_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Нагрузочный тест Industrial Event Ranker")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--iterations", type=int, default=30, help="запросов на воркера")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="число процессов uvicorn, запущенных под нагрузкой (для отчёта)",
    )
    parser.add_argument("--concurrency", default="1,2,4,8", help="список уровней конкурентности")
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    health = call(f"{args.base_url}/api/health", None)
    if not health["ok"]:
        raise SystemExit(
            f"Сервис недоступен по {args.base_url}. Запустите "
            f"`uvicorn service.app:app --port 8000`. Ошибка: {health.get('error')}"
        )

    single, batch_rows, demo_queue = load_payloads(args.batch_size)
    concurrencies = [int(value) for value in args.concurrency.split(",") if value.strip()]
    print(f"Сервис доступен: {args.base_url}; demo queue: {demo_queue}")

    scenarios = []
    scenarios.append(
        run_scenario(
            name="predict_single",
            label="Одиночный прогноз",
            endpoint="/api/predict",
            request_factory=lambda _worker: (f"{args.base_url}/api/predict", single),
            concurrencies=concurrencies,
            iterations=args.iterations,
            warmup=max(3, args.workers * 2),
        )
    )
    scenarios.append(
        run_scenario(
            name=f"predict_batch_{args.batch_size}",
            label=f"Батч из {args.batch_size} снимков",
            endpoint="/api/predict/batch",
            request_factory=lambda _worker: (
                f"{args.base_url}/api/predict/batch",
                {"snapshots": batch_rows, "with_explanations": True},
            ),
            concurrencies=[value for value in concurrencies if value <= 4] or [1],
            iterations=max(10, args.iterations // 2),
            warmup=max(3, args.workers * 2),
        )
    )
    queue_path = urllib.parse.quote(demo_queue, safe="")
    scenarios.append(
        run_scenario(
            name="queue_fetch",
            label="Загрузка очереди оператора",
            endpoint=f"/api/queue/{queue_path}",
            request_factory=lambda _worker: (
                f"{args.base_url}/api/queue/{queue_path}?with_explanations=true",
                None,
            ),
            concurrencies=[value for value in concurrencies if value <= 4] or [1],
            iterations=max(10, args.iterations // 2),
            warmup=max(3, args.workers * 2),
        )
    )

    all_requests = []
    for scenario in scenarios:
        scenario["charts"] = render_charts(scenario)
        for row in scenario.pop("requests", []):
            all_requests.append({"label": scenario["label"], **row})

    all_rows = []
    for scenario in scenarios:
        for row in scenario["results"]:
            all_rows.append(
                {
                    "scenario": scenario["id"],
                    "label": scenario["label"],
                    **row,
                }
            )

    generated_at = datetime.now(UTC).isoformat()
    payload = {
        "generated_at": generated_at,
        "base_url": args.base_url,
        "host_note": (
            f"{platform.system()} {platform.release()}, Python {platform.python_version()}, "
            f"{os.cpu_count()} логических CPU, CPU inference, uvicorn workers={args.workers}."
        ),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "uvicorn_workers": args.workers,
        },
        "scenarios": scenarios,
    }
    report_path = REPORT_DIR / "load_test.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    summary_path = REPORT_DIR / "load_test_summary.csv"
    pd.DataFrame(all_rows).to_csv(summary_path, index=False)
    requests_path = REPORT_DIR / "load_test_requests.csv"
    pd.DataFrame(all_requests).to_csv(requests_path, index=False)

    # Графики копируем в static, чтобы их отдавал сервис.
    for scenario in scenarios:
        for filename in scenario["charts"].values():
            shutil.copyfile(REPORT_DIR / filename, CHART_DIR / filename)
        for chart_key, filename in scenario.get("charts", {}).items():
            scenario.setdefault("chart_urls", {})[chart_key] = f"/static/charts/{filename}"

    # Для ResultsStore: компактная копия без тяжёлых полей.
    service_payload = {
        **payload,
        "scenarios": [
            {
                **{k: v for k, v in scenario.items() if k != "requests"},
            }
            for scenario in scenarios
        ],
    }
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.LOAD_TEST_PATH, "w", encoding="utf-8") as f:
        json.dump(service_payload, f, ensure_ascii=False, indent=2)

    print(f"Отчёт: {report_path}")
    print(f"Сводка: {summary_path}")
    print(f"Копия для UI: {config.LOAD_TEST_PATH}")


if __name__ == "__main__":
    main()
