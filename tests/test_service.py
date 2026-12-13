"""Тесты inference-сервиса Industrial Event Ranker.

Запуск (без pytest, только stdlib):

    python -m unittest discover -s tests -v

Часть тестов использует собранные артефакты service/artifacts. Если их нет,
сначала выполните `python scripts/build_service_artifacts.py`.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from service import config
from service.features import FEATURES, PRIORITY_ORDER, prepare_model_frame
from service.queue_builder import build_queue_events
from service.rules import WeightedRuleClassifier
from service.runtime import ModelRuntime


def _rule_frame(rows: list[dict]) -> pd.DataFrame:
    base = {
        "event_type": "zone_intrusion",
        "object_type": "reach_truck",
        "zone_type": "storage",
        "zone_hazard_level": "low",
        "access_mode": "open",
        "nearest_object_type": "static_object",
        "speed_mps_model": 1.0,
        "nearest_object_distance_model": 20.0,
        "distance_to_zone_border": 10.0,
        "trajectory_change": 0.0,
        "acceleration_model": 0.0,
    }
    return pd.DataFrame([{**base, **row} for row in rows])


class RuleClassifierTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = WeightedRuleClassifier.from_json(config.RULE_PARAMS_PATH)

    def test_high_risk_event_is_p1(self) -> None:
        frame = _rule_frame(
            [
                {
                    "event_type": "pedestrian_proximity",
                    "zone_type": "pedestrian_path",
                    "zone_hazard_level": "high",
                    "access_mode": "restricted",
                    "nearest_object_type": "pedestrian",
                    "nearest_object_distance_model": 1.2,
                    "distance_to_zone_border": -0.5,
                    "speed_mps_model": 12.0,
                    "trajectory_change": 0.8,
                }
            ]
        )
        self.assertEqual(self.rules.predict(frame)[0], "P1")
        explanations = self.rules.explain(frame, 0)
        self.assertTrue(explanations)
        self.assertGreater(explanations[0]["contribution"], 0)

    def test_low_risk_event_is_p4(self) -> None:
        frame = _rule_frame([{"event_type": "other"}])
        self.assertEqual(self.rules.predict(frame)[0], "P4")
        self.assertEqual(self.rules.explain(frame, 0), [])

    def test_scores_are_monotonic(self) -> None:
        frame = _rule_frame(
            [
                {},
                {
                    "event_type": "zone_intrusion",
                    "nearest_object_distance_model": 4.0,
                    "speed_mps_model": 8.5,
                },
                {
                    "event_type": "restricted_zone_breach",
                    "zone_hazard_level": "high",
                    "nearest_object_distance_model": 2.0,
                    "distance_to_zone_border": 0.0,
                },
            ]
        )
        scores = self.rules.decision_function(frame)
        self.assertLess(scores[0], scores[1])
        self.assertLess(scores[1], scores[2])


class FeaturePreparationTest(unittest.TestCase):
    def test_model_frame_has_training_columns(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "event_type": "zone_intrusion",
                    "object_type": "reach_truck",
                    "speed_mps_model": 3.2,
                }
            ]
        )
        prepared = prepare_model_frame(frame)
        self.assertEqual(list(prepared.columns), FEATURES)
        self.assertEqual(prepared["speed_mps_model"].iloc[0], 3.2)
        self.assertEqual(prepared["event_type"].dtype, object)


class QueueBuilderTest(unittest.TestCase):
    def test_queue_events_are_unique_per_queue_and_incident(self) -> None:
        raw = pd.read_csv(config.DATA_PATH, nrows=600)
        events, index = build_queue_events(raw)
        if events.empty:
            self.skipTest("В сэмпле нет валидных снимков с очередью")
        self.assertIn("queue_group_id", events.columns)
        duplicated = events.duplicated(["queue_group_id", "incident_id"]).sum()
        self.assertEqual(int(duplicated), 0)
        self.assertTrue(events["manual_review_required"].dtype == bool)
        self.assertIn("n_incidents", index.columns)
        self.assertTrue((index["n_incidents"] >= 1).all())


class RuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.runtime = ModelRuntime()
        cls.runtime.load_fallback_threshold()
        test = pd.read_csv(config.TEST_SPLIT_PATH)
        test = test[test["expert_priority_norm"].isin(PRIORITY_ORDER)].reset_index(drop=True)
        cls.rows = test.head(3)

    def test_prediction_contract(self) -> None:
        frame = prepare_model_frame(self.rows)
        results = self.runtime.predict_frame(frame, raw_frame=self.rows)
        self.assertEqual(len(results), 3)
        for result in results:
            self.assertIn(result["priority"], PRIORITY_ORDER)
            self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=4)
            self.assertIn("rules", result)
            self.assertIn("timings", result)
            self.assertLessEqual(len(result["explanations"]), 3)
            self.assertIn(result["manual_review"], {True, False})

    def test_batch_probabilities_match_single(self) -> None:
        frame = prepare_model_frame(self.rows)
        batch = self.runtime.predict_frame(frame, raw_frame=self.rows, with_explanations=False)
        single = self.runtime.predict_frame(
            frame.iloc[[0]], raw_frame=self.rows.iloc[[0]], with_explanations=False
        )
        self.assertEqual(batch[0]["priority"], single[0]["priority"])
        for priority in PRIORITY_ORDER:
            self.assertAlmostEqual(
                batch[0]["probabilities"][priority],
                single[0]["probabilities"][priority],
                places=5,
            )

    def test_model_info(self) -> None:
        info = self.runtime.model_info()
        self.assertEqual(info["selected_model"], "soft_vote_lgbm_catboost")
        self.assertEqual(info["ensemble_weights"], [0.5, 0.5])
        self.assertEqual(len(info["features"]), len(FEATURES))
        self.assertGreater(info["bundle_size_mb"], 0)


class OfflineArtifactsTest(unittest.TestCase):
    def test_offline_results_are_consistent(self) -> None:
        path: Path = config.OFFLINE_RESULTS_PATH
        if not path.exists():
            self.skipTest("Сначала запустите scripts/build_service_artifacts.py")
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        evaluation = payload["evaluation"]
        model = evaluation["snapshot"]["model"]
        self.assertGreaterEqual(model["recall_P1"], 0.9)
        self.assertGreater(model["macro_f1"], 0.7)
        self.assertGreaterEqual(len(evaluation["confusion"]["model"]), 4)
        self.assertEqual(
            len(evaluation["confusion"]["model"]),
            len(evaluation["confusion"]["model"][0]),
        )
        fallback = payload["fallback"]
        self.assertGreaterEqual(fallback["confidence_threshold"], 0.0)
        self.assertLessEqual(fallback["confidence_threshold"], 1.0)
        self.assertTrue(0.0 <= fallback["test_manual_review_share"] <= 1.0)
        self.assertIn("latency", payload)
        self.assertLess(payload["latency"]["batch"]["per_row_ms"], 100)


if __name__ == "__main__":
    unittest.main()
