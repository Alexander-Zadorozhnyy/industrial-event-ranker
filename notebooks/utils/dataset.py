import os
import re
from pathlib import Path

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
GRADE_TO_PRIORITY = {v: k for k, v in PRIORITY_TO_GRADE.items()}


# Normalization and feature engineering


def find_source_csv(root):
    env_path = os.environ.get("INCIDENTS_CSV")
    candidates = []
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.extend(
        [
            root / "data" / "incidents_raw_1.csv",
            root / "data" / "incidents_raw.csv",
            root.parent / "data" / "incidents_raw_1.csv",
            root.parent / "data" / "incidents_raw.csv",
            Path.cwd() / "data" / "incidents_raw_1.csv",
            Path.cwd().parent / "data" / "incidents_raw_1.csv",
        ]
    )
    for path in candidates:
        if path.exists() and path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        "Не найден incidents_raw_1.csv. Положите CSV в <PROJECT_ROOT>/data/ "
        "или задайте переменную окружения INCIDENTS_CSV с полным путём.\n"
        f"PROJECT_ROOT={root}"
    )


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


def normalize_categories(frame):
    frame = frame.copy()
    aliases = {
        "object_type": {"rt": "reach_truck", "ped": "pedestrian"},
        "zone_type": {
            "ped_path": "pedestrian_path",
            "restricted_zone": "restricted",
            "maintenance_area": "maintenance",
        },
    }
    cat_cols = [
        "event_type",
        "object_type",
        "zone_id",
        "zone_type",
        "zone_hazard_level",
        "access_mode",
        "nearest_object_type",
        "event_source",
    ]
    for col in cat_cols:
        if col in frame.columns:
            frame[col + "_raw"] = frame[col]
            frame[col] = frame[col].map(normalize_category)
            if col in aliases:
                frame[col] = frame[col].replace(aliases[col])
    return frame


def add_asof_features(frame):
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
    # Подозрительные измерения не обрезаются: сохраняются исходные поля и флаги,
    # а в отдельные модельные копии переводятся в пропуск.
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
    frame["speed_mps_model"] = frame.get("speed_mps", pd.Series(np.nan, index=frame.index)).mask(
        speed_bad
    )
    frame["acceleration_model"] = frame.get(
        "acceleration", pd.Series(np.nan, index=frame.index)
    ).mask(accel_bad)
    frame["nearest_object_distance_model"] = frame.get(
        "nearest_object_distance", pd.Series(np.nan, index=frame.index)
    ).mask(distance_bad)
    core = [
        c
        for c in ["speed_mps_model", "distance_to_zone_border", "nearest_object_distance_model"]
        if c in frame
    ]
    if core:
        all_core_missing = frame[core].isna().all(axis=1)
    else:
        all_core_missing = pd.Series(True, index=frame.index)
    missing_event_context = (
        frame.get("event_type", pd.Series(np.nan, index=frame.index)).isna()
        | frame.get("zone_type", pd.Series(np.nan, index=frame.index)).isna()
    )
    frame["manual_review_required"] = (
        frame["quality_review_required"] | all_core_missing | missing_event_context
    )
    return frame


# Building dataset


def incident_weights(frame):
    return (1.0 / frame.groupby("incident_id")["incident_id"].transform("size")).to_numpy(
        dtype=float
    )


def labeled_part(frame):
    return frame.loc[frame["expert_priority_norm"].isin(PRIORITY_ORDER)].copy()


def get_dataset(dataset_dir: Path):
    train_df = pd.read_csv(dataset_dir / "02_train.csv")
    valid_df = pd.read_csv(dataset_dir / "02_validation.csv")
    test_df = pd.read_csv(dataset_dir / "02_test.csv")
    queue_df = pd.read_csv(dataset_dir / "02_queue_events_all.csv")

    train_l, valid_l, test_l = map(labeled_part, [train_df, valid_df, test_df])
    for name, part in [("train", train_l), ("validation", valid_l), ("test", test_l)]:
        if part.empty:
            raise ValueError(f"В {name} отсутствуют экспертно размеченные строки.")
        missing = sorted(set(FEATURES) - set(part.columns))
        if missing:
            raise ValueError(f"В {name} отсутствуют признаки: {missing}")

    X_train = train_l[FEATURES].copy()
    y_train = train_l["expert_priority_norm"].astype(str)
    groups_train = train_l["incident_id"].astype(str)
    X_valid = valid_l[FEATURES].copy()
    y_valid = valid_l["expert_priority_norm"].astype(str)
    X_test = test_l[FEATURES].copy()
    y_test = test_l["expert_priority_norm"].astype(str)

    weights_train = incident_weights(train_l)
    weights_valid = incident_weights(valid_l)
    weights_test = incident_weights(test_l)
    weight_by_train_index = pd.Series(weights_train, index=X_train.index)

    return {
        "train": (train_l, X_train, y_train, groups_train, weights_train),
        "validation": (valid_l, X_valid, y_valid, weights_valid),
        "test": (test_l, X_test, y_test, weights_test),
        "queue": queue_df,
        "weight_by_train_index": weight_by_train_index,
    }
