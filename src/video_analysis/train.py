"""Seeded classifier training on cached VGG16 features.

Training uses the ``train`` split, early stopping and checkpoint selection use the
``validation`` split, and the ``test`` split is only scored once at the end. Predictions
for validation and test are written in the format consumed by
:func:`video_analysis.evaluation.evaluate`, so threshold selection happens downstream on
validation data only.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from video_analysis.config import Config
from video_analysis.data import load_manifest
from video_analysis.evaluation import PREDICTION_COLUMNS, validate_predictions
from video_analysis.features import load_features

LOGGER = logging.getLogger(__name__)

CLASSIFIER_FILENAME: Final = "classifier.keras"
PREDICTIONS_FILENAME: Final = "predictions.csv"
HISTORY_FILENAME: Final = "training_log.csv"
RESOLVED_CONFIG_FILENAME: Final = "config.json"
TENSORBOARD_DIRNAME: Final = "tensorboard"


@dataclass(frozen=True)
class TrainingArtifacts:
    """Paths written by :func:`run_training`."""

    classifier: Path
    predictions: Path
    history: Path
    config: Path


@dataclass(frozen=True)
class SplitData:
    """Features, labels and manifest rows of one split."""

    rows: pd.DataFrame
    features: npt.NDArray[np.float32]
    labels: npt.NDArray[np.float32]


def load_split(manifest: pd.DataFrame, split: str, config: Config) -> SplitData:
    """Load cached features and labels for ``split``.

    Raises:
        ValueError: If the split is empty.
        FileNotFoundError: If features for a clip are missing.
    """
    rows = manifest[manifest["split"] == split].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"Split {split!r} is empty; rebuild the manifest")
    features = load_features(
        rows,
        config.paths.features_dir,
        config.data.frames_per_clip,
        config.model.feature_dim,
    )
    labels = rows["label"].to_numpy(dtype=np.float32)
    LOGGER.info("Loaded %s: %d clips, %d positive", split, len(rows), int(labels.sum()))
    return SplitData(rows=rows, features=features, labels=labels)


def predictions_frame(rows: pd.DataFrame, scores: npt.ArrayLike, split: str) -> pd.DataFrame:
    """Build an evaluation-ready predictions table for one split.

    Raises:
        ValueError: If the number of scores does not match the number of rows.
    """
    flat = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(flat) != len(rows):
        raise ValueError(f"Got {len(flat)} scores for {len(rows)} clips in split {split!r}")
    columns: dict[str, object] = {
        "clip_id": rows["clip_id"].to_numpy(),
        "group_id": rows["group_id"].to_numpy(),
        "split": split,
        "label": rows["label"].astype(int).to_numpy(),
        "score": np.clip(flat, 0.0, 1.0),
    }
    return pd.DataFrame(columns).loc[:, list(PREDICTION_COLUMNS)]


def write_predictions(frames: list[pd.DataFrame], path: Path) -> pd.DataFrame:
    """Concatenate, validate and write prediction tables; return the combined table."""
    combined = pd.concat(frames, ignore_index=True)
    validate_predictions(combined)
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(path, index=False)
    LOGGER.info("Wrote %d predictions to %s", len(combined), path)
    return combined


def run_training(config: Config) -> TrainingArtifacts:  # pragma: no cover - needs TensorFlow
    """Train the classifier described by ``config`` and score validation and test clips."""
    from tensorflow import keras

    from video_analysis.model import build_classifier

    keras.utils.set_random_seed(config.seed)
    manifest = load_manifest(config.paths.manifest)
    train = load_split(manifest, "train", config)
    validation = load_split(manifest, "validation", config)
    test = load_split(manifest, "test", config)

    models_dir = config.paths.models_dir
    outputs_dir = config.paths.outputs_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    artifacts = TrainingArtifacts(
        classifier=models_dir / CLASSIFIER_FILENAME,
        predictions=outputs_dir / PREDICTIONS_FILENAME,
        history=outputs_dir / HISTORY_FILENAME,
        config=outputs_dir / RESOLVED_CONFIG_FILENAME,
    )
    artifacts.config.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")

    model = build_classifier(
        config.model,
        config.data.frames_per_clip,
        learning_rate=config.training.learning_rate,
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.training.early_stopping_patience,
            restore_best_weights=True,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(artifacts.classifier),
            monitor="val_loss",
            save_best_only=True,
        ),
        keras.callbacks.CSVLogger(str(artifacts.history)),
        keras.callbacks.TensorBoard(log_dir=str(outputs_dir / TENSORBOARD_DIRNAME)),
    ]
    LOGGER.info("Training for up to %d epochs", config.training.epochs)
    model.fit(
        train.features,
        train.labels,
        validation_data=(validation.features, validation.labels),
        epochs=config.training.epochs,
        batch_size=config.training.batch_size,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )

    batch_size = config.training.batch_size
    scored = [
        predictions_frame(split.rows, model.predict(split.features, batch_size=batch_size), name)
        for name, split in (("validation", validation), ("test", test))
    ]
    write_predictions(scored, artifacts.predictions)
    LOGGER.info("Best classifier saved to %s", artifacts.classifier)
    return artifacts
