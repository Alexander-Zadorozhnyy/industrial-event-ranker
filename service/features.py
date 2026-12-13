"""
Feature engineering, повторяющий подготовку данных из ноутбуков.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "x",
    "y",
    "speed_mps_model",
    "heading_sin",
    "heading_cos",
    "acceleration_model",
    "trajectory_change",
    "distance_to_zone_border",
    "nearest_object_distance_model",
    "previous_incidents_count",
    "time_of_day_sin",
    "time_of_day_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "incident_duration_sec",
    "n_observations",
    "speed_outlier_flag",
    "acceleration_outlier_flag",
    "negative_nearest_distance_flag",
]
CATEGORICAL_FEATURES = [
    "event_type",
    "object_type",
    "zone_id",
    "zone_type",
    "zone_hazard_level",
    "access_mode",
    "nearest_object_type",
    "event_source",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
QUEUE_KEYS = ["dispatcher_session_id", "queue_id", "queue_refresh_time"]
PRIORITY_ORDER = ["P1", "P2", "P3", "P4"]
PRIORITY_TO_GRADE = {"P1": 4, "P2": 3, "P3": 2, "P4": 1}

DATETIME_COLUMNS = [
    "snapshot_time",
    "queue_refresh_time",
    "incident_start_time",
    "incident_end_time",
]
NUMERIC_RAW = [
    "x",
    "y",
    "speed_mps",
    "heading_deg",
    "acceleration",
    "trajectory_change",
    "distance_to_zone_border",
    "nearest_object_distance",
    "secondary_object_distance",
    "previous_incidents_count",
    "time_of_day",
    "day_of_week",
    "incident_duration_sec",
    "n_observations",
]


def normalize_priority(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().upper().replace(" ", "")
    m = re.fullmatch(r"P?([1-4])", s)
    return f"P{m.group(1)}" if m else np.nan


def normalize_category(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower()
    s = re.sub(r"[\s\-/]+", "_", s)
    s = re.sub(r"[^\wа-яё_]+", "", s, flags=re.IGNORECASE)
    return re.sub(r"_+", "_", s).strip("_") or np.nan


def normalize_categories(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    aliases = {
        "object_type": {"rt": "reach_truck", "ped": "pedestrian"},
        "zone_type": {
            "ped_path": "pedestrian_path",
            "restricted_zone": "restricted",
            "maintenance_area": "maintenance",
        },
    }
    for col in CATEGORICAL_FEATURES:
        if col in frame.columns:
            frame[col + "_raw"] = frame[col]
            frame[col] = frame[col].map(normalize_category)
            if col in aliases:
                frame[col] = frame[col].replace(aliases[col])
    return frame


def add_asof_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Признаки, доступные на момент snapshot_time, и флаги качества входа."""
    frame = frame.copy()
    if "heading_deg" in frame:
        rad = np.deg2rad(pd.to_numeric(frame["heading_deg"], errors="coerce") % 360)
        frame["heading_sin"] = np.sin(rad)
        frame["heading_cos"] = np.cos(rad)
    if "time_of_day" in frame:
        tod = pd.to_numeric(frame["time_of_day"], errors="coerce")
        frame["time_of_day_sin"] = np.sin(2 * np.pi * tod / 24)
        frame["time_of_day_cos"] = np.cos(2 * np.pi * tod / 24)
    if "day_of_week" in frame:
        dow = pd.to_numeric(frame["day_of_week"], errors="coerce")
        frame["day_of_week_sin"] = np.sin(2 * np.pi * dow / 7)
        frame["day_of_week_cos"] = np.cos(2 * np.pi * dow / 7)

    for col in ["speed_mps", "acceleration", "nearest_object_distance"]:
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    speed_bad = frame.get("speed_mps", pd.Series(np.nan, index=frame.index)).gt(50)
    accel_bad = frame.get("acceleration", pd.Series(np.nan, index=frame.index)).abs().gt(10)
    distance_bad = frame.get("nearest_object_distance", pd.Series(np.nan, index=frame.index)).lt(0)
    frame["speed_outlier_flag"] = speed_bad.astype(int)
    frame["acceleration_outlier_flag"] = accel_bad.astype(int)
    frame["negative_nearest_distance_flag"] = distance_bad.astype(int)
    frame["quality_review_required"] = (speed_bad | accel_bad | distance_bad).astype(bool)
    frame["speed_mps_model"] = frame.get("speed_mps", pd.Series(np.nan, index=frame.index)).mask(speed_bad)
    frame["acceleration_model"] = frame.get("acceleration", pd.Series(np.nan, index=frame.index)).mask(accel_bad)
    frame["nearest_object_distance_model"] = frame.get(
        "nearest_object_distance", pd.Series(np.nan, index=frame.index)
    ).mask(distance_bad)

    core = [c for c in ["speed_mps_model", "distance_to_zone_border", "nearest_object_distance_model"] if c in frame]
    all_core_missing = frame[core].isna().all(axis=1) if core else pd.Series(True, index=frame.index)
    missing_event_context = (
        frame.get("event_type", pd.Series(np.nan, index=frame.index)).isna()
        | frame.get("zone_type", pd.Series(np.nan, index=frame.index)).isna()
    )
    frame["manual_review_required"] = frame["quality_review_required"] | all_core_missing | missing_event_context
    return frame


def prepare_model_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Приводит произвольный вход к матрице признаков в порядке обучения."""
    out = frame.copy()
    for col in NUMERIC_FEATURES:
        if col not in out:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        if col not in out:
            out[col] = np.nan
        # object + np.nan вместо pandas string/pd.NA: sklearn SimpleImputer
        # внутри обученного пайплайна ожидает object-колонки.
        out[col] = out[col].astype("object")
        out[col] = out[col].where(out[col].notna(), np.nan)
    return out[FEATURES]


def prepare_catboost_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = prepare_model_frame(frame)
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].where(out[col].notna(), "__MISSING__").astype(str)
    return out


def prepare_raw_snapshot(frame: pd.DataFrame) -> pd.DataFrame:
    """Полный preprocessing сырого снимка: типы, категории, as-of признаки."""
    out = frame.copy()
    for col in DATETIME_COLUMNS:
        if col in out:
            out[col] = pd.to_datetime(out[col], errors="coerce", utc=True)
    for col in NUMERIC_RAW:
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out = normalize_categories(out)
    out["expert_priority_norm"] = out.get("expert_priority", pd.Series(pd.NA, index=out.index)).map(normalize_priority)
    out["historical_priority_norm"] = out.get("historical_priority", pd.Series(pd.NA, index=out.index)).map(
        normalize_priority
    )
    return add_asof_features(out)
