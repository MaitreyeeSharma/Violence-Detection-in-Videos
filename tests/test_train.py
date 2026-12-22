"""Training helpers that do not require TensorFlow."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from video_analysis.config import Config, DataConfig, ModelConfig, PathsConfig
from video_analysis.evaluation import PREDICTION_COLUMNS, evaluate
from video_analysis.features import feature_cache_path
from video_analysis.train import load_split, predictions_frame, write_predictions

FRAMES = 3
DIM = 5


def _manifest() -> pd.DataFrame:
    rows = {
        "clip_id": ["v/a", "v/b", "n/c", "n/d"],
        "group_id": ["ga", "gb", "gc", "gd"],
        "label": [1, 1, 0, 0],
        "label_name": ["violence", "violence", "non_violence", "non_violence"],
        "path": ["v/a.mp4", "v/b.mp4", "n/c.mp4", "n/d.mp4"],
        "split": ["train", "validation", "train", "validation"],
    }
    return pd.DataFrame(rows)


def _config(features_dir: Path) -> Config:
    return Config(
        paths=PathsConfig(features_dir=features_dir),
        data=DataConfig(frames_per_clip=FRAMES),
        model=ModelConfig(feature_dim=DIM),
    )


def test_load_split(tmp_path: Path) -> None:
    for index, clip_id in enumerate(_manifest()["clip_id"]):
        path = feature_cache_path(tmp_path, clip_id)
        np.save(path, np.full((FRAMES, DIM), index, dtype=np.float32))
    split = load_split(_manifest(), "validation", _config(tmp_path))
    assert list(split.rows["clip_id"]) == ["v/b", "n/d"]
    assert split.features.shape == (2, FRAMES, DIM)
    assert split.features[1, 0, 0] == 3
    np.testing.assert_array_equal(split.labels, [1.0, 0.0])
    assert split.labels.dtype == np.float32


def test_load_split_empty(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'test' is empty"):
        load_split(_manifest(), "test", _config(tmp_path))


def test_predictions_frame_schema() -> None:
    rows = _manifest().iloc[:2]
    frame = predictions_frame(rows, np.array([[0.2], [1.0000001]]), "validation")
    assert list(frame.columns) == list(PREDICTION_COLUMNS)
    assert frame["split"].tolist() == ["validation", "validation"]
    assert frame["score"].max() <= 1.0
    assert frame["label"].tolist() == [1, 1]


def test_predictions_frame_length_mismatch() -> None:
    with pytest.raises(ValueError, match="3 scores for 2 clips"):
        predictions_frame(_manifest().iloc[:2], [0.1, 0.2, 0.3], "test")


def test_written_predictions_are_evaluable(tmp_path: Path) -> None:
    manifest = _manifest().assign(split=["validation", "validation", "test", "test"])
    manifest["label"] = [1, 0, 1, 0]
    validation = predictions_frame(manifest.iloc[:2], [0.9, 0.1], "validation")
    test = predictions_frame(manifest.iloc[2:], [0.8, 0.3], "test")
    path = tmp_path / "out" / "predictions.csv"
    combined = write_predictions([validation, test], path)
    assert len(combined) == 4
    result = evaluate(pd.read_csv(path))
    assert result["test"]["f1"] == 1.0
