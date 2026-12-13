"""Загрузка моделей и inference: soft-voting LightGBM + CatBoost, правила, SHAP, fallback."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PRIORITY_ORDER,
    prepare_catboost_frame,
    prepare_model_frame,
)
from .rules import WeightedRuleClassifier


def aligned_probabilities(estimator, X: pd.DataFrame) -> np.ndarray:
    raw = estimator.predict_proba(X)
    classes = (
        list(estimator.classes_)
        if hasattr(estimator, "classes_")
        else list(estimator.named_steps["model"].classes_)
    )
    out = np.zeros((len(X), len(PRIORITY_ORDER)), dtype=float)
    for j, cls in enumerate(PRIORITY_ORDER):
        if cls in classes:
            out[:, j] = raw[:, classes.index(cls)]
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)


def apply_p1_threshold(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    non_p1 = np.asarray(PRIORITY_ORDER[1:])[np.argmax(probabilities[:, 1:], axis=1)].astype(object)
    non_p1[probabilities[:, 0] >= threshold] = "P1"
    return non_p1.astype(str)


class ModelRuntime:
    """Единая точка inference для API и UI."""

    def __init__(self, bundle_path: Path | None = None, rule_params_path: Path | None = None):
        self.bundle_path = bundle_path or config.MODEL_BUNDLE_PATH
        self.rule_params_path = rule_params_path or config.RULE_PARAMS_PATH
        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Не найден bundle модели: {self.bundle_path}")

        self.bundle = joblib.load(self.bundle_path)
        self.selected_model_name = self.bundle["selected_model_name"]
        self.models: dict = self.bundle["models"]
        self.features: list[str] = list(self.bundle["features"])
        self.numeric_features: list[str] = list(
            self.bundle.get("numeric_features", NUMERIC_FEATURES)
        )
        self.categorical_features: list[str] = list(
            self.bundle.get("categorical_features", CATEGORICAL_FEATURES)
        )
        self.p1_threshold = float(self.bundle["p1_threshold"])
        self.priority_order = list(self.bundle.get("priority_order", PRIORITY_ORDER))
        self.rules = WeightedRuleClassifier.from_json(self.rule_params_path)
        self.fallback_confidence_threshold = config.FALLBACK_CONFIDENCE_THRESHOLD
        self.category_domains = self._load_category_domains()

        self._preprocessor = self.models["lightgbm"].named_steps["preprocessor"]
        self._lgbm_estimator = self.models["lightgbm"].named_steps["model"]
        self._lgbm_classes = list(self._lgbm_estimator.classes_)
        self._feature_names = list(self._preprocessor.get_feature_names_out())

        # Прогрев: первый вызов sklearn/LightGBM заметно медленнее.
        warm = pd.DataFrame(
            [{c: (0.0 if c in self.numeric_features else "warmup") for c in self.features}]
        )
        self._predict_proba(warm)
        self._explain_vectors(warm)

    # ------------------------------------------------------------------ data
    def _load_category_domains(self) -> dict[str, set[str]]:
        domains_path = config.ARTIFACTS_DIR / "category_domains.json"
        if domains_path.exists():
            with open(domains_path, encoding="utf-8") as f:
                raw = json.load(f)
            return {col: set(values) for col, values in raw.items()}
        train_path = config.PROJECT_ROOT / "reports" / "dataset_creation" / "02_train.csv"
        if train_path.exists():
            train = pd.read_csv(train_path, usecols=self.categorical_features)
            return {
                col: set(train[col].dropna().astype(str).unique())
                for col in self.categorical_features
            }
        return {}

    def load_fallback_threshold(self, offline_results_path: Path | None = None) -> None:
        path = offline_results_path or config.OFFLINE_RESULTS_PATH
        if path.exists():
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
            value = payload.get("fallback", {}).get("confidence_threshold")
            if value is not None:
                self.fallback_confidence_threshold = float(value)

    # ------------------------------------------------------------- inference
    def _predict_proba(self, model_frame: pd.DataFrame) -> np.ndarray:
        lgbm_proba = aligned_probabilities(self.models["lightgbm"], model_frame)
        cat_proba = aligned_probabilities(
            self.models["catboost"], prepare_catboost_frame(model_frame)
        )
        return 0.5 * lgbm_proba + 0.5 * cat_proba

    def _explain_vectors(self, model_frame: pd.DataFrame) -> list[list[np.ndarray]]:
        """SHAP-вклады LightGBM-компонента ансамбля: [строка][класс] -> вектор признаков."""
        if model_frame.empty:
            return []
        transformed = self._preprocessor.transform(model_frame)
        contributions = self._lgbm_estimator.booster_.predict(transformed, pred_contrib=True)
        if not isinstance(contributions, list):
            contributions = [contributions]
        if len(contributions) != len(self._lgbm_classes):
            return []
        n_features = len(self._feature_names)
        dense = [
            np.asarray(item.todense() if hasattr(item, "todense") else item)
            for item in contributions
        ]
        return [
            [dense[class_idx][row_idx][:n_features] for class_idx in range(len(dense))]
            for row_idx in range(len(model_frame))
        ]

    def _map_feature(self, name: str) -> tuple[str, str] | None:
        if name.startswith("num__"):
            rest = name[len("num__") :]
            if rest.startswith("missingindicator_"):
                base = rest[len("missingindicator_") :]
                return base, f"{base} (пропуск)"
            for feature in sorted(self.numeric_features, key=len, reverse=True):
                if rest == feature:
                    return feature, feature
                if rest.startswith(feature + "_"):
                    return feature, f"{feature} (пропуск)"
            return rest, rest
        if name.startswith("cat__"):
            rest = name[len("cat__") :]
            for feature in sorted(self.categorical_features, key=len, reverse=True):
                if rest == feature:
                    return feature, feature
                if rest.startswith(feature + "_"):
                    value = rest[len(feature) + 1 :]
                    return feature, f"{feature}={value}"
            return rest, rest
        return None

    def _top_explanations(self, vector: np.ndarray, top_k: int = 3) -> list[dict]:
        by_feature: dict[str, dict] = {}
        for col_idx, value in enumerate(vector):
            mapped = self._map_feature(self._feature_names[col_idx])
            if mapped is None:
                continue
            feature, display = mapped
            entry = by_feature.setdefault(
                feature, {"feature": feature, "display": display, "value": 0.0, "_max": 0.0}
            )
            entry["value"] += float(value)
            if abs(float(value)) > entry["_max"]:
                entry["_max"] = abs(float(value))
                entry["display"] = display
        ranked = sorted(by_feature.values(), key=lambda item: abs(item["value"]), reverse=True)
        return [
            {
                "feature": entry["feature"],
                "display": entry["display"],
                "contribution": round(entry["value"], 6),
                "direction": "increase" if entry["value"] >= 0 else "decrease",
            }
            for entry in ranked[:top_k]
        ]

    def predict_frame(
        self,
        model_frame: pd.DataFrame,
        raw_frame: pd.DataFrame | None = None,
        with_explanations: bool = True,
        with_rules: bool = True,
    ) -> list[dict]:
        """Возвращает по одному словарю результата на строку model_frame (FEATURES)."""
        started = time.perf_counter()
        frame = prepare_model_frame(model_frame)

        t0 = time.perf_counter()
        probabilities = self._predict_proba(frame)
        model_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        priorities = apply_p1_threshold(probabilities, self.p1_threshold)
        if with_rules:
            rule_contributions = self.rules.contributions(frame)
            rule_scores = rule_contributions.sum(axis=1).to_numpy(dtype=float)
            rule_priorities = np.select(
                [
                    rule_scores >= self.rules.p1_cut,
                    rule_scores >= self.rules.p2_cut,
                    rule_scores >= self.rules.p3_cut,
                ],
                ["P1", "P2", "P3"],
                default="P4",
            ).astype(str)
        else:
            rule_contributions = None
            rule_scores = np.zeros(len(frame))
            rule_priorities = np.array(["P4"] * len(frame))
        rules_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        explanation_vectors = (
            self._explain_vectors(frame) if with_explanations else [[] for _ in range(len(frame))]
        )
        explain_ms = (time.perf_counter() - t0) * 1000.0

        quality = raw_frame if raw_frame is not None else frame
        results: list[dict] = []
        for i in range(len(frame)):
            probability_map = {
                cls: float(probabilities[i, j]) for j, cls in enumerate(PRIORITY_ORDER)
            }
            predicted = str(priorities[i])
            confidence = float(probabilities[i, PRIORITY_ORDER.index(predicted)])
            fallback_reasons: list[str] = []
            unknown: dict[str, str] = {}

            row = quality.iloc[i]
            clock_skew = row.get("has_clock_skew")
            if isinstance(clock_skew, str):
                clock_skew = clock_skew.strip().lower() in {"true", "1", "yes", "да"}
            if pd.notna(clock_skew) and bool(clock_skew):
                fallback_reasons.append("clock skew: нарушена синхронизация времени снимка")
            if bool(row.get("manual_review_required", False)):
                fallback_reasons.append("проверка качества входных данных (пропуски/аномалии)")
            for col in self.categorical_features:
                value = row.get(col)
                if pd.isna(value):
                    continue
                known = self.category_domains.get(col)
                if known is not None and str(value) not in known:
                    unknown[col] = str(value)
            if unknown:
                fallback_reasons.append(
                    "неизвестные категории: " + ", ".join(f"{k}={v}" for k, v in unknown.items())
                )
            if confidence < self.fallback_confidence_threshold:
                fallback_reasons.append(
                    "низкая уверенность модели "
                    f"({confidence:.2f} < {self.fallback_confidence_threshold:.2f})"
                )
            rule_priority = str(rule_priorities[i])
            if rule_priority == "P1" and predicted != "P1":
                fallback_reasons.append(
                    f"конфликт с safety-правилом: правила требуют P1, модель предлагает {predicted}"
                )

            row_explanations: list[dict] = []
            if explanation_vectors and explanation_vectors[i]:
                class_idx = (
                    self._lgbm_classes.index(predicted) if predicted in self._lgbm_classes else 0
                )
                row_explanations = self._top_explanations(explanation_vectors[i][class_idx])

            results.append(
                {
                    "priority": predicted,
                    "probabilities": {k: round(v, 6) for k, v in probability_map.items()},
                    "confidence": round(confidence, 6),
                    "p1_score": round(float(probabilities[i, 0]), 6),
                    "manual_review": bool(fallback_reasons),
                    "fallback_reasons": fallback_reasons,
                    "unknown_categories": unknown,
                    "explanations": row_explanations,
                    "rules": {
                        "priority": rule_priority,
                        "score": round(float(rule_scores[i]), 4),
                        "explanations": self.rules.explain_row(rule_contributions.iloc[i], top_k=3)
                        if rule_contributions is not None
                        else [],
                        "conflict": rule_priority == "P1" and predicted != "P1",
                    },
                    "timings": {
                        "model_ms": round(model_ms, 3),
                        "rules_ms": round(rules_ms, 3),
                        "explain_ms": round(explain_ms, 3),
                        "total_ms": round((time.perf_counter() - started) * 1000.0, 3),
                    },
                }
            )
        return results

    def predict_snapshot(
        self, model_frame: pd.DataFrame, raw_frame: pd.DataFrame | None = None
    ) -> dict:
        return self.predict_frame(model_frame, raw_frame=raw_frame, with_explanations=True)[0]

    def model_info(self) -> dict:
        rule_params = {
            key: value
            for key, value in vars(self.rules).items()
            if key not in {"classes_"} and isinstance(value, (int, float))
        }
        return {
            "selected_model": self.selected_model_name,
            "ensemble_members": ["lightgbm", "catboost"],
            "ensemble_weights": [0.5, 0.5],
            "p1_threshold": round(self.p1_threshold, 6),
            "fallback_confidence_threshold": round(self.fallback_confidence_threshold, 6),
            "features": self.features,
            "numeric_features": self.numeric_features,
            "categorical_features": self.categorical_features,
            "priority_order": self.priority_order,
            "bundle_path": str(self.bundle_path),
            "bundle_size_mb": round(self.bundle_path.stat().st_size / 1e6, 2),
            "rule_params": rule_params,
        }
