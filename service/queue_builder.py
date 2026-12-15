"""Сборка replay-очередей для операторского интерфейса из сырой выгрузки."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import (
    DATETIME_COLUMNS,
    FEATURES,
    NUMERIC_RAW,
    QUEUE_KEYS,
    add_asof_features,
    normalize_categories,
    normalize_priority,
)


def build_queue_events(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = raw.copy()
    for col in DATETIME_COLUMNS:
        df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
    for col in NUMERIC_RAW:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = normalize_categories(df)
    df["expert_priority_norm"] = df["expert_priority"].map(normalize_priority)
    df["historical_priority_norm"] = df["historical_priority"].map(normalize_priority)

    dedup = df.drop_duplicates().copy()
    clock_skew_mask = (
        dedup["has_clock_skew"]
        .astype("string")
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "да"])
    )
    valid_time = dedup.loc[~clock_skew_mask].copy()

    key = ["incident_id", "snapshot_time"]
    non_key = [c for c in valid_time.columns if c not in key]
    key_nunique = valid_time.groupby(key, dropna=False)[non_key].nunique(dropna=False)
    conflict_mask_by_group = key_nunique.gt(1).any(axis=1)
    conflict_keys = pd.DataFrame(
        list(conflict_mask_by_group[conflict_mask_by_group].index), columns=key
    )
    conflict_keys["has_conflicting_snapshot"] = True

    queue_source = valid_time.loc[
        valid_time["snapshot_time"].notna()
        & valid_time["incident_end_time"].notna()
        & (valid_time["snapshot_time"] <= valid_time["incident_end_time"])
    ].copy()
    queue_source = add_asof_features(queue_source)
    queue_source = queue_source.merge(conflict_keys, on=key, how="left")
    queue_source["has_conflicting_snapshot"] = (
        queue_source["has_conflicting_snapshot"].fillna(False).astype(bool)
    )

    queue_events = (
        queue_source.sort_values(["snapshot_time", "incident_id", "snapshot_id"])
        .drop_duplicates(QUEUE_KEYS + ["incident_id"], keep="first")
        .copy()
    )
    queue_events["queue_group_id"] = queue_events[QUEUE_KEYS].astype(str).agg("|".join, axis=1)
    queue_events["is_expert_labeled"] = queue_events["expert_priority_norm"].isin(
        ["P1", "P2", "P3", "P4"]
    )
    queue_events["is_historical_labeled"] = queue_events["historical_priority_norm"].isin(
        ["P1", "P2", "P3", "P4"]
    )

    queue_index = (
        queue_events.groupby("queue_group_id", dropna=False)
        .agg(
            n_incidents=("incident_id", "nunique"),
            n_expert_labeled=("is_expert_labeled", "sum"),
            n_p1=("expert_priority_norm", lambda s: int((s == "P1").sum())),
            n_manual_flags=("manual_review_required", "sum"),
            n_conflicts=("has_conflicting_snapshot", "sum"),
            queue_refresh_time=("queue_refresh_time", "first"),
            dispatcher_session_id=("dispatcher_session_id", "first"),
            queue_id=("queue_id", "first"),
        )
        .reset_index()
    )
    queue_index["has_p1"] = queue_index["n_p1"] > 0
    queue_index = queue_index.sort_values(
        ["n_incidents", "n_p1"], ascending=[False, False]
    ).reset_index(drop=True)
    return queue_events, queue_index


def select_demo_queue(queue_index: pd.DataFrame) -> str | None:
    if queue_index.empty:
        return None
    # Для демонстрации: достаточно длинная очередь, где есть критический P1.
    candidates = queue_index[(queue_index["n_incidents"] >= 8) & (queue_index["has_p1"])]
    if candidates.empty:
        candidates = queue_index[queue_index["has_p1"]]
    if candidates.empty:
        candidates = queue_index
    best = candidates.sort_values(
        ["n_incidents", "n_p1", "n_manual_flags"], ascending=[False, False, False]
    ).iloc[0]
    return str(best["queue_group_id"])


def build_and_save(raw_path: Path, queue_events_path: Path, queue_index_path: Path) -> dict:
    raw = pd.read_csv(raw_path)
    queue_events, queue_index = build_queue_events(raw)
    queue_events_path.parent.mkdir(parents=True, exist_ok=True)
    queue_events.to_csv(queue_events_path, index=False)
    demo_queue = select_demo_queue(queue_index)
    payload = {
        "source": str(raw_path),
        "n_rows_raw": int(len(raw)),
        "n_queue_events": int(len(queue_events)),
        "n_queues": int(len(queue_index)),
        "demo_queue_group_id": demo_queue,
        "queues": json.loads(queue_index.to_json(orient="records", date_format="iso")),
    }
    with open(queue_index_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def display_value(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and np.isnan(value):
        return "—"
    if pd.isna(value):
        return "—"
    return str(value)


def queue_events_payload(queue_events: pd.DataFrame, queue_group_id: str) -> list[dict]:
    part = queue_events[queue_events["queue_group_id"] == queue_group_id].copy()
    if part.empty:
        return []
    keep = [
        *QUEUE_KEYS,
        "queue_group_id",
        "incident_id",
        "snapshot_id",
        "snapshot_time",
        "incident_start_time",
        "incident_end_time",
        "event_type",
        "object_type",
        "zone_id",
        "zone_type",
        "zone_hazard_level",
        "access_mode",
        "nearest_object_type",
        "nearest_object_distance",
        "nearest_object_distance_model",
        "speed_mps",
        "speed_mps_model",
        "distance_to_zone_border",
        "trajectory_change",
        "acceleration",
        "x",
        "y",
        "expert_priority_norm",
        "historical_priority_norm",
        "has_clock_skew",
        "manual_review_required",
        "has_conflicting_snapshot",
        *FEATURES,
    ]
    keep = list(dict.fromkeys(keep))
    part = part[[c for c in keep if c in part.columns]]
    part = part.sort_values(["snapshot_time", "incident_id"])
    records = part.to_dict(orient="records")
    for record in records:
        for key, value in list(record.items()):
            if isinstance(value, pd.Timestamp):
                record[key] = value.isoformat()
            elif value is pd.NA or (isinstance(value, float) and np.isnan(value)):
                record[key] = None
    return records
