import pandas as pd
import pytest

from video_analysis.evaluation import (
    SELECTION_RULE,
    THRESHOLD_GRID,
    evaluate,
    metrics,
    validate_predictions,
)
from video_analysis.inference import sample_indices


def _frame(**columns: list[object]) -> pd.DataFrame:
    return pd.DataFrame(columns)


# ---------------------------------------------------------------- original behaviour


def test_holdout() -> None:
    data = _frame(
        clip_id=["a", "b", "c", "d"],
        group_id=["a", "b", "c", "d"],
        split=["validation", "validation", "test", "test"],
        label=[0, 1, 0, 1],
        score=[0.1, 0.9, 0.2, 0.8],
    )
    result = evaluate(data)
    assert result["test"]["f1"] == 1


def test_leakage() -> None:
    data = _frame(
        clip_id=["a", "b"],
        group_id=["same", "same"],
        split=["validation", "test"],
        label=[0, 1],
        score=[0.2, 0.8],
    )
    with pytest.raises(ValueError, match="leakage"):
        evaluate(data)


def test_short_clip() -> None:
    indices = sample_indices(2)
    assert len(indices) == 20
    assert (indices[0], indices[-1]) == (0, 1)


# ---------------------------------------------------------------- threshold selection


def test_report_structure(predictions: pd.DataFrame) -> None:
    result = evaluate(predictions)
    assert result["selection"] == SELECTION_RULE
    assert len(result["validation_sweep"]) == len(THRESHOLD_GRID) == 19
    assert result["test"]["threshold"] == result["validation"]["threshold"]
    test = result["test"]
    assert test["clips"] == 4
    assert test["tn"] + test["fp"] + test["fn"] + test["tp"] == 4


def test_threshold_tie_breaks_towards_half() -> None:
    data = _frame(
        clip_id=["a", "b", "c", "d"],
        group_id=["a", "b", "c", "d"],
        split=["validation", "validation", "test", "test"],
        label=[0, 1, 0, 1],
        score=[0.01, 0.99, 0.3, 0.7],
    )
    assert evaluate(data)["validation"]["threshold"] == pytest.approx(0.5)


def test_threshold_ignores_test_labels(predictions: pd.DataFrame) -> None:
    flipped = predictions.copy()
    is_test = flipped["split"] == "test"
    flipped.loc[is_test, "label"] = 1 - flipped.loc[is_test, "label"]
    original = evaluate(predictions)["validation"]["threshold"]
    assert evaluate(flipped)["validation"]["threshold"] == original


def test_selected_threshold_maximises_validation_f1(predictions: pd.DataFrame) -> None:
    result = evaluate(predictions)
    best_f1 = max(row["f1"] for row in result["validation_sweep"])
    assert result["validation"]["f1"] == best_f1


# ---------------------------------------------------------------- metrics


def test_metrics_counts() -> None:
    result = metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], threshold=0.5)
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (1, 1, 1, 1)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["roc_auc"] == pytest.approx(0.75)


def test_metrics_single_class_has_no_ranking_scores() -> None:
    result = metrics([1, 1], [0.2, 0.9], threshold=0.5)
    assert result["roc_auc"] is None
    assert result["average_precision"] is None
    assert result["tp"] == 1


def test_metrics_no_positive_predictions() -> None:
    result = metrics([0, 1], [0.1, 0.2], threshold=0.9)
    assert result["precision"] == 0.0
    assert result["f1"] == 0.0


# ---------------------------------------------------------------- validation errors


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("split", ["train", "validation", "test", "test"], "Only validation/test"),
        ("label", [0, 2, 0, 1], "binary"),
        ("score", [0.1, 1.5, 0.2, 0.8], "probabilities"),
        ("score", [0.1, None, 0.2, 0.8], "Missing values"),
        ("clip_id", ["a", "a", "c", "d"], "duplicate"),
    ],
)
def test_validate_predictions_rejects(column: str, value: list[object], message: str) -> None:
    data = _frame(
        clip_id=["a", "b", "c", "d"],
        group_id=["a", "b", "c", "d"],
        split=["validation", "validation", "test", "test"],
        label=[0, 1, 0, 1],
        score=[0.1, 0.9, 0.2, 0.8],
    )
    data[column] = value
    with pytest.raises(ValueError, match=message):
        validate_predictions(data)


def test_missing_columns() -> None:
    with pytest.raises(ValueError, match="Missing columns"):
        validate_predictions(_frame(clip_id=["a"], score=[0.5]))


def test_non_numeric_scores() -> None:
    data = _frame(
        clip_id=["a"],
        group_id=["a"],
        split=["test"],
        label=[1],
        score=["high"],
    )
    with pytest.raises(ValueError):
        validate_predictions(data)


def test_extra_columns_are_dropped(predictions: pd.DataFrame) -> None:
    cleaned = validate_predictions(predictions.assign(extra=1))
    assert "extra" not in cleaned.columns


@pytest.mark.parametrize("split", ["validation", "test"])
def test_each_split_needs_both_classes(predictions: pd.DataFrame, split: str) -> None:
    data = predictions.copy()
    data.loc[data["split"] == split, "label"] = 1
    with pytest.raises(ValueError, match="Both splits"):
        evaluate(data)


def test_missing_split(predictions: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Both splits"):
        evaluate(predictions[predictions["split"] == "validation"])
