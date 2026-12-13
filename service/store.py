"""Хранилище артефактов, очередей и журналов решений."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from . import config
from .features import PRIORITY_ORDER
from .queue_builder import display_value, queue_events_payload, select_demo_queue

PRIORITY_RANK = {priority: index + 1 for index, priority in enumerate(PRIORITY_ORDER)}


class QueueStore:
    def __init__(self, events_path: Path | None = None, index_path: Path | None = None):
        self.events_path = events_path or config.QUEUE_EVENTS_PATH
        self.index_path = index_path or config.QUEUE_INDEX_PATH
        self._events: pd.DataFrame | None = None
        self._index: dict | None = None

    def _load(self) -> None:
        if self._events is not None:
            return
        if not self.events_path.exists():
            raise FileNotFoundError(
                f"Не найден {self.events_path}. Запустите "
                "`python scripts/build_service_artifacts.py`."
            )
        self._events = pd.read_csv(self.events_path)
        self._events["snapshot_time"] = pd.to_datetime(
            self._events["snapshot_time"], errors="coerce", utc=True
        )
        if self.index_path.exists():
            with open(self.index_path, encoding="utf-8") as f:
                self._index = json.load(f)
        else:
            self._index = self._build_index()

    def _build_index(self) -> dict:
        assert self._events is not None
        grouped = (
            self._events.groupby("queue_group_id", dropna=False)
            .agg(
                n_incidents=("incident_id", "nunique"),
                n_p1=("expert_priority_norm", lambda s: int((s == "P1").sum())),
                n_manual_flags=("manual_review_required", "sum"),
                n_conflicts=("has_conflicting_snapshot", "sum"),
                queue_refresh_time=("queue_refresh_time", "first"),
                dispatcher_session_id=("dispatcher_session_id", "first"),
            )
            .reset_index()
            .sort_values(["n_incidents", "n_p1"], ascending=[False, False])
        )
        grouped["has_p1"] = grouped["n_p1"] > 0
        return {
            "demo_queue_group_id": select_demo_queue(grouped),
            "queues": json.loads(grouped.to_json(orient="records", date_format="iso")),
        }

    @property
    def events(self) -> pd.DataFrame:
        self._load()
        assert self._events is not None
        return self._events

    @property
    def index(self) -> dict:
        self._load()
        assert self._index is not None
        return self._index

    def list_queues(self, limit: int = 40, query: str | None = None) -> list[dict]:
        queues = list(self.index.get("queues", []))
        if query:
            q = query.strip().lower()
            queues = [
                item
                for item in queues
                if q in str(item.get("queue_group_id", "")).lower()
                or q in str(item.get("dispatcher_session_id", "")).lower()
            ]
        queues.sort(
            key=lambda item: (item.get("n_incidents", 0), item.get("n_p1", 0)), reverse=True
        )
        return queues[:limit]

    @property
    def demo_queue_group_id(self) -> str | None:
        value = self.index.get("demo_queue_group_id")
        if value:
            return str(value)
        queues = self.list_queues(limit=1)
        return str(queues[0]["queue_group_id"]) if queues else None

    def get_queue(self, queue_group_id: str) -> list[dict]:
        return queue_events_payload(self.events, queue_group_id)

    def queue_summary(self, queue_group_id: str) -> dict | None:
        for item in self.index.get("queues", []):
            if str(item.get("queue_group_id")) == str(queue_group_id):
                return item
        return None

    def all_queue_ids(self) -> list[str]:
        return [str(item["queue_group_id"]) for item in self.index.get("queues", [])]


class DecisionLog:
    def __init__(self, path: Path | None = None):
        self.path = path or config.DECISIONS_LOG_PATH
        self._lock = threading.Lock()

    def append(self, record: dict) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "logged_at": datetime.now(UTC).isoformat(),
            **record,
        }
        line = json.dumps(payload, ensure_ascii=False)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        return payload

    def tail(self, limit: int = 50) -> list[dict]:
        if not self.path.exists():
            return []
        limit = max(1, min(int(limit), 1000))
        with self._lock:
            with open(self.path, encoding="utf-8") as f:
                lines = f.readlines()[-limit:]
        records = []
        for line in lines:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return list(reversed(records))

    def summary(self) -> dict:
        records = self.tail(limit=1000)
        total = len(records)
        overrides = sum(1 for item in records if item.get("action") == "override")
        accepted = sum(1 for item in records if item.get("action") == "accept")
        manual = sum(1 for item in records if item.get("action") == "manual_review")
        return {
            "total": total,
            "accepted": accepted,
            "overrides": overrides,
            "manual_review": manual,
            "override_rate": round(overrides / total, 4) if total else 0.0,
            "last_logged_at": records[0]["logged_at"] if records else None,
        }


class ResultsStore:
    def __init__(self, path: Path | None = None, load_test_path: Path | None = None):
        self.path = path or config.OFFLINE_RESULTS_PATH
        self.load_test_path = load_test_path or config.LOAD_TEST_PATH

    def offline(self) -> dict:
        if not self.path.exists():
            return {"available": False, "message": "Артефакты оценки ещё не собраны."}
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        data["available"] = True
        return data

    def load_test(self) -> dict:
        if not self.load_test_path.exists():
            return {"available": False, "message": "Нагрузочный тест ещё не запускался."}
        with open(self.load_test_path, encoding="utf-8") as f:
            data = json.load(f)
        data["available"] = True
        return data


def rank_queue(records: list[dict]) -> dict:
    """Сортировка по приоритету и уверенности; fallback — отдельный блок."""
    confirmed = []
    fallback = []
    for item in records:
        prediction = item["prediction"]
        row = {
            **item,
            "_priority_rank": PRIORITY_RANK.get(prediction["priority"], 99),
        }
        if prediction["manual_review"]:
            fallback.append(row)
        else:
            confirmed.append(row)
    confirmed.sort(
        key=lambda row: (
            row["_priority_rank"],
            -float(row["prediction"]["confidence"]),
            -float(row["prediction"]["p1_score"]),
        )
    )
    fallback.sort(
        key=lambda row: (
            -float(row["prediction"]["p1_score"]),
            row["_priority_rank"],
        )
    )
    for position, row in enumerate(confirmed, start=1):
        row["rank"] = position
    for position, row in enumerate(fallback, start=1):
        row["fallback_rank"] = position
    for row in confirmed + fallback:
        row.pop("_priority_rank", None)
    return {"ranked": confirmed, "manual_review": fallback}


def queue_display_name(summary: dict | None) -> str:
    if not summary:
        return "Неизвестная очередь"
    refresh = display_value(summary.get("queue_refresh_time"))
    return (
        f"{summary.get('queue_id', '?')} · {refresh} · {summary.get('dispatcher_session_id', '?')}"
    )
