import numpy as np
import pandas as pd
from utils.dataset import PRIORITY_ORDER
from utils.metrics import metric_values


def aligned_probabilities(estimator, X):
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


def apply_p1_threshold(probabilities, threshold):
    # Порог выделяет P1; если он не достигнут, выбирается лучший класс из P2/P3/P4.
    non_p1 = np.asarray(PRIORITY_ORDER[1:])[np.argmax(probabilities[:, 1:], axis=1)].astype(object)
    non_p1[probabilities[:, 0] >= threshold] = "P1"
    return non_p1.astype(str)


def choose_p1_threshold(probabilities, y_true, incident_weight, min_recall=0.90):
    thresholds = np.unique(
        np.r_[
            0.0,
            np.quantile(probabilities[:, 0], np.linspace(0, 1, 201)),
            np.arange(0.01, 1.0, 0.01),
            1.0,
        ]
    )
    rows = []
    for threshold in thresholds:
        pred = apply_p1_threshold(probabilities, float(threshold))
        m = metric_values(y_true, pred, sample_weight=incident_weight)
        rows.append({"threshold": float(threshold), **m})
    table = pd.DataFrame(rows)
    feasible = table[table["recall_P1"] >= min_recall]
    if not feasible.empty:
        best = feasible.sort_values(
            ["macro_f1", "precision_P1", "threshold"], ascending=[False, False, False]
        ).iloc[0]
        status = "recall_constraint_met"
    else:
        best = table.sort_values(
            ["recall_P1", "macro_f1", "precision_P1"], ascending=[False, False, False]
        ).iloc[0]
        status = "recall_constraint_not_met"
    return float(best["threshold"]), status, table
