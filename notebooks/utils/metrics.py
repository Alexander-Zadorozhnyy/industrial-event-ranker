from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from utils.dataset import PRIORITY_ORDER


def metric_values(y_true, y_pred, sample_weight=None, suffix=""):
    return {
        f"accuracy{suffix}": accuracy_score(y_true, y_pred, sample_weight=sample_weight),
        f"macro_f1{suffix}": f1_score(
            y_true,
            y_pred,
            labels=PRIORITY_ORDER,
            average="macro",
            zero_division=0,
            sample_weight=sample_weight,
        ),
        f"precision_P1{suffix}": precision_score(
            y_true,
            y_pred,
            labels=["P1"],
            average="macro",
            zero_division=0,
            sample_weight=sample_weight,
        ),
        f"recall_P1{suffix}": recall_score(
            y_true,
            y_pred,
            labels=["P1"],
            average="macro",
            zero_division=0,
            sample_weight=sample_weight,
        ),
        f"f1_P1{suffix}": f1_score(
            y_true,
            y_pred,
            labels=["P1"],
            average="macro",
            zero_division=0,
            sample_weight=sample_weight,
        ),
    }


def full_metric_row(model_name, split_name, y_true, y_pred, incident_weight):
    row = {"model": model_name, "split": split_name}
    row.update(metric_values(y_true, y_pred, suffix="_snapshot"))
    row.update(
        metric_values(y_true, y_pred, sample_weight=incident_weight, suffix="_incident_weighted")
    )
    return row


def group_weighted_safety_score(weight_by_train_index, estimator, X_cv, y_cv, sample_weight=None):
    # Индексы X_cv сохраняются sklearn при GroupKFold; каждый incident_id имеет суммарный вес 1.
    w = weight_by_train_index.reindex(X_cv.index).to_numpy(dtype=float)
    pred = estimator.predict(X_cv)
    recall_p1 = recall_score(
        y_cv, pred, labels=["P1"], average="macro", zero_division=0, sample_weight=w
    )
    macro_f1 = f1_score(
        y_cv, pred, labels=PRIORITY_ORDER, average="macro", zero_division=0, sample_weight=w
    )
    # Safety важнее accuracy; macro-F1 удерживает качество остальных классов.
    return 0.70 * recall_p1 + 0.30 * macro_f1
