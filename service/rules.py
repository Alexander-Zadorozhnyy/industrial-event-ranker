"""Проектный rule-based baseline (WeightedRuleClassifier).

Правила синхронизированы с `notebooks/03_baseline.ipynb`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import PRIORITY_ORDER


def _series(frame, name, default=np.nan):
    if name in frame.columns:
        return frame[name]
    return pd.Series(default, index=frame.index)


def rule_signals(X: pd.DataFrame) -> pd.DataFrame:
    x = X.copy()
    event = _series(x, "event_type", "").fillna("").astype(str).str.lower()
    obj = _series(x, "object_type", "").fillna("").astype(str).str.lower()
    zone = _series(x, "zone_type", "").fillna("").astype(str).str.lower()
    hazard = _series(x, "zone_hazard_level", "").fillna("").astype(str).str.lower()
    access = _series(x, "access_mode", "").fillna("").astype(str).str.lower()
    nearest_type = _series(x, "nearest_object_type", "").fillna("").astype(str).str.lower()
    speed = pd.to_numeric(_series(x, "speed_mps_model", _series(x, "speed_mps")), errors="coerce")
    near = pd.to_numeric(
        _series(x, "nearest_object_distance_model", _series(x, "nearest_object_distance")),
        errors="coerce",
    )
    border = pd.to_numeric(_series(x, "distance_to_zone_border"), errors="coerce")
    trajectory = pd.to_numeric(_series(x, "trajectory_change"), errors="coerce")
    acceleration = pd.to_numeric(_series(x, "acceleration_model", _series(x, "acceleration")), errors="coerce")

    s = pd.DataFrame(index=x.index)
    s["pedestrian_event"] = event.eq("pedestrian_proximity").astype(float)
    s["restricted_breach"] = event.eq("restricted_zone_breach").astype(float)
    s["zone_intrusion"] = event.eq("zone_intrusion").astype(float)
    s["vehicle_in_pedestrian_zone"] = (
        event.eq("pedestrian_zone_vehicle") | ((zone == "pedestrian_path") & (obj != "pedestrian"))
    ).astype(float)
    s["nearest_pedestrian"] = nearest_type.eq("pedestrian").astype(float)
    s["high_hazard"] = hazard.eq("high").astype(float)
    s["medium_hazard"] = hazard.eq("medium").astype(float)
    s["restricted_access"] = access.isin(["restricted", "authorized_only", "closed", "no_access"]).astype(float)
    s["inside_or_breaching_border"] = border.le(0).fillna(False).astype(float)
    s["near_zone_border"] = border.between(0, 2, inclusive="both").fillna(False).astype(float)
    s["very_near_object"] = near.le(3).fillna(False).astype(float)
    s["near_object"] = near.between(3, 5, inclusive="right").fillna(False).astype(float)
    s["high_speed"] = speed.ge(8).fillna(False).astype(float)
    s["very_high_speed"] = speed.ge(12).fillna(False).astype(float)
    s["sharp_trajectory_change"] = trajectory.ge(0.65).fillna(False).astype(float)
    s["high_acceleration"] = acceleration.abs().ge(2).fillna(False).astype(float)
    s["unusual_trajectory_event"] = event.isin(["unusual_trajectory", "zone_behavior_deviation"]).astype(float)
    return s


class WeightedRuleClassifier:
    """Взвешенные проектные правила с порогами P1/P2/P3."""

    SIGNAL_LABELS = {
        "pedestrian_event": "событие «пешеход рядом с техникой»",
        "restricted_breach": "нарушение запретной зоны",
        "zone_intrusion": "вторжение в зону",
        "vehicle_in_pedestrian_zone": "техника в пешеходной зоне",
        "nearest_pedestrian_near": "пешеход в непосредственной близости",
        "near_object": "объект рядом (3–5 м)",
        "high_hazard": "зона высокого риска",
        "medium_hazard": "зона среднего риска",
        "restricted_access": "ограниченный режим доступа",
        "inside_or_breaching_border": "объект на границе/внутри зоны",
        "near_zone_border": "объект у границы зоны (≤2 м)",
        "high_speed": "высокая скорость (≥8 м/с)",
        "very_high_speed": "очень высокая скорость (≥12 м/с)",
        "sharp_trajectory_change": "резкое изменение траектории",
        "high_acceleration": "высокое ускорение",
        "unusual_trajectory_event": "необычная траектория / отклонение поведения",
    }

    def __init__(
        self,
        w_pedestrian=3.5,
        w_restricted=2.0,
        w_intrusion=1.5,
        w_near_person=2.0,
        w_speed=0.75,
        w_trajectory=0.75,
        w_hazard=1.25,
        w_access=1.0,
        p1_cut=7.0,
        p2_cut=4.5,
        p3_cut=2.0,
    ):
        self.w_pedestrian = w_pedestrian
        self.w_restricted = w_restricted
        self.w_intrusion = w_intrusion
        self.w_near_person = w_near_person
        self.w_speed = w_speed
        self.w_trajectory = w_trajectory
        self.w_hazard = w_hazard
        self.w_access = w_access
        self.p1_cut = p1_cut
        self.p2_cut = p2_cut
        self.p3_cut = p3_cut
        self.classes_ = np.asarray(PRIORITY_ORDER)

    @classmethod
    def from_json(cls, path: Path) -> WeightedRuleClassifier:
        params = {}
        if path.exists():
            with open(path, encoding="utf-8") as f:
                params = json.load(f)
        allowed = {
            "w_pedestrian",
            "w_restricted",
            "w_intrusion",
            "w_near_person",
            "w_speed",
            "w_trajectory",
            "w_hazard",
            "w_access",
            "p1_cut",
            "p2_cut",
            "p3_cut",
        }
        return cls(**{k: float(v) for k, v in params.items() if k in allowed})

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        s = rule_signals(X)
        near_person = s["nearest_pedestrian"] * s["very_near_object"]
        return pd.DataFrame(
            {
                "pedestrian_event": self.w_pedestrian * s["pedestrian_event"],
                "restricted_breach": self.w_restricted * s["restricted_breach"],
                "zone_intrusion": self.w_intrusion * s["zone_intrusion"],
                "vehicle_in_pedestrian_zone": 1.8 * s["vehicle_in_pedestrian_zone"],
                "nearest_pedestrian_near": self.w_near_person * (near_person + 0.6 * s["very_near_object"]),
                "high_hazard": self.w_hazard * s["high_hazard"],
                "medium_hazard": 0.5 * self.w_hazard * s["medium_hazard"],
                "restricted_access": self.w_access * s["restricted_access"],
                "inside_or_breaching_border": 1.25 * s["inside_or_breaching_border"],
                "near_zone_border": 0.5 * s["near_zone_border"],
                "high_speed": self.w_speed * s["high_speed"],
                "very_high_speed": 0.5 * self.w_speed * s["very_high_speed"],
                "sharp_trajectory_change": self.w_trajectory * s["sharp_trajectory_change"],
                "high_acceleration": 0.5 * self.w_trajectory * s["high_acceleration"],
                "unusual_trajectory_event": 0.4 * s["unusual_trajectory_event"],
            },
            index=X.index,
        )

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        return self.contributions(X).sum(axis=1).to_numpy(dtype=float)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        score = self.decision_function(X)
        return np.select(
            [score >= self.p1_cut, score >= self.p2_cut, score >= self.p3_cut],
            ["P1", "P2", "P3"],
            default="P4",
        ).astype(str)

    def explain_row(self, contrib: pd.Series, top_k: int = 3) -> list[dict]:
        positive = contrib[contrib > 0].sort_values(ascending=False).head(top_k)
        return [
            {
                "rule": self.SIGNAL_LABELS.get(name, name),
                "signal": name,
                "contribution": round(float(value), 3),
            }
            for name, value in positive.items()
        ]

    def explain(self, X: pd.DataFrame, row_position: int = 0, top_k: int = 3):
        return self.explain_row(self.contributions(X).iloc[row_position], top_k=top_k)
