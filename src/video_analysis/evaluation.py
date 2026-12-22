"""Held-out binary classification evaluation with explicit grouping and split provenance.

Input is a predictions table with one row per clip::

    clip_id,group_id,split,label,score

The decision threshold is selected on the ``validation`` split only and then applied
unchanged to the ``test`` split, so test labels never influence model selection.
"""

from typing import Any, Final, TypedDict

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

PREDICTION_COLUMNS: Final = ("clip_id", "group_id", "split", "label", "score")
EVALUATION_SPLITS: Final = ("validation", "test")
THRESHOLD_GRID: Final = np.linspace(0.05, 0.95, 19)
SELECTION_RULE: Final = "maximize validation F1; tie break by precision and proximity to 0.5"


class ThresholdMetrics(TypedDict):
    """Confusion counts and scores for one decision threshold."""

    threshold: float
    clips: int
    tn: int
    fp: int
    fn: int
    tp: int
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    average_precision: float | None


def validate_predictions(data: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of ``data`` restricted to the prediction columns.

    Raises:
        ValueError: If columns are missing, values are missing, clip IDs repeat, a split
            other than validation/test appears, a group spans both splits, labels are not
            binary or scores are not probabilities.
    """
    required = set(PREDICTION_COLUMNS)
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    cleaned = data[sorted(required)].copy()
    if cleaned.isna().any().any() or cleaned["clip_id"].duplicated().any():
        raise ValueError("Missing values or duplicate clip IDs")
    if not cleaned["split"].isin(EVALUATION_SPLITS).all():
        raise ValueError("Only validation/test splits are allowed")
    if (cleaned.groupby("group_id")["split"].nunique() > 1).any():
        raise ValueError("Group leakage across splits")
    cleaned["label"] = pd.to_numeric(cleaned["label"], errors="raise")
    cleaned["score"] = pd.to_numeric(cleaned["score"], errors="raise")
    if not cleaned["label"].isin([0, 1]).all() or not cleaned["score"].between(0, 1).all():
        raise ValueError("Labels must be binary; scores must be probabilities in [0,1]")
    return cleaned


def metrics(labels: npt.ArrayLike, scores: npt.ArrayLike, threshold: float) -> ThresholdMetrics:
    """Compute confusion counts, precision/recall/F1 and ranking metrics at ``threshold``.

    ROC AUC and average precision are ``None`` when only one class is present.
    """
    y_true = np.asarray(labels)
    y_score = np.asarray(scores)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    both_classes = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_score)) if both_classes else None
    average_precision = float(average_precision_score(y_true, y_score)) if both_classes else None
    return {
        "threshold": float(threshold),
        "clips": len(y_true),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": roc_auc,
        "average_precision": average_precision,
    }


def _selection_key(candidate: ThresholdMetrics) -> tuple[float, float, float]:
    return (
        candidate["f1"],
        candidate["precision"],
        -abs(candidate["threshold"] - 0.5),
    )


def evaluate(data: pd.DataFrame) -> dict[str, Any]:
    """Select a threshold on validation predictions and report test metrics at it.

    Returns:
        Mapping with the selection rule, chosen validation metrics, test metrics and the
        full validation sweep.

    Raises:
        ValueError: If predictions are invalid or either split lacks one of the classes.
    """
    cleaned = validate_predictions(data)
    validation = cleaned[cleaned["split"] == "validation"]
    test = cleaned[cleaned["split"] == "test"]
    for split in (validation, test):
        if split["label"].nunique() != 2:
            raise ValueError("Both splits need examples of both classes")
    sweep = [
        metrics(validation["label"], validation["score"], float(threshold))
        for threshold in THRESHOLD_GRID
    ]
    chosen = max(sweep, key=_selection_key)
    return {
        "selection": SELECTION_RULE,
        "validation": chosen,
        "test": metrics(test["label"], test["score"], chosen["threshold"]),
        "validation_sweep": sweep,
    }
