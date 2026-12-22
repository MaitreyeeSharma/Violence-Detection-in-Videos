"""VGG16 ``fc2`` feature extraction with a per-clip ``.npy`` cache.

Each clip is decoded into ``frames_per_clip`` frames, preprocessed, passed through the
ImageNet-pretrained VGG16 up to its second fully connected layer (``fc2``, 4096 units)
and stored as ``<features_dir>/<clip_id with '/' replaced by '__'>.npy``.

TensorFlow is only imported by :func:`build_feature_extractor`; the caching and loading
logic accepts any callable extractor so it can be tested without TensorFlow.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from video_analysis.frames import preprocess_frames, read_frames

LOGGER = logging.getLogger(__name__)

FEATURE_LAYER: Final = "fc2"
FEATURE_DIM: Final = 4096

#: Maps a batch of preprocessed frames ``(n, H, W, 3)`` to features ``(n, feature_dim)``.
FeatureExtractor = Callable[[npt.NDArray[np.float32]], npt.ArrayLike]
#: Reads ``count`` RGB frames of side ``image_size`` from a video path.
FrameReader = Callable[[Path, int, int], npt.NDArray[np.float32]]


@dataclass(frozen=True)
class ExtractionSummary:
    """Counts reported by :func:`extract_features`."""

    extracted: int
    skipped: int


def build_feature_extractor(weights: str | None = "imagenet") -> Any:  # pragma: no cover
    """Return a Keras model mapping 224x224 RGB frames to VGG16 ``fc2`` activations.

    ``weights=None`` builds a randomly initialised network (useful for shape tests).
    """
    from tensorflow import keras

    base = keras.applications.VGG16(include_top=True, weights=weights)
    return keras.Model(
        inputs=base.input,
        outputs=base.get_layer(FEATURE_LAYER).output,
        name="vgg16_fc2",
    )


def keras_extractor(model: Any, batch_size: int) -> FeatureExtractor:  # pragma: no cover
    """Wrap a Keras model's ``predict`` as a :data:`FeatureExtractor`."""

    def extract(batch: npt.NDArray[np.float32]) -> npt.ArrayLike:
        return np.asarray(model.predict(batch, batch_size=batch_size, verbose=0))

    return extract


def feature_cache_path(features_dir: Path, clip_id: str) -> Path:
    """Return the cache file for ``clip_id`` (path separators are flattened to ``__``)."""
    if not clip_id or clip_id.startswith("/") or ".." in clip_id.split("/"):
        raise ValueError(f"Invalid clip ID: {clip_id!r}")
    return features_dir / f"{clip_id.replace('/', '__')}.npy"


def validate_features(
    features: npt.ArrayLike,
    frames_per_clip: int,
    feature_dim: int,
    source: str = "features",
) -> npt.NDArray[np.float32]:
    """Return ``features`` as float32 after checking shape and finiteness.

    Raises:
        ValueError: If the shape is not ``(frames_per_clip, feature_dim)`` or values are
            not finite.
    """
    array = np.asarray(features, dtype=np.float32)
    expected = (frames_per_clip, feature_dim)
    if array.shape != expected:
        raise ValueError(f"Expected {source} of shape {expected}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite values in {source}")
    return array


def _save_atomic(path: Path, array: npt.NDArray[np.float32]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array)
    temporary.replace(path)


def extract_features(
    manifest: pd.DataFrame,
    raw_dir: Path,
    features_dir: Path,
    *,
    extractor: FeatureExtractor,
    frames_per_clip: int,
    image_size: int,
    feature_dim: int = FEATURE_DIM,
    preprocessing: str = "vgg16",
    frame_reader: FrameReader = read_frames,
    overwrite: bool = False,
) -> ExtractionSummary:
    """Extract and cache features for every clip in ``manifest``.

    Existing cache files are reused unless ``overwrite`` is set, which makes the step
    resumable after an interruption.

    Raises:
        ValueError: If a clip cannot be decoded or yields features of the wrong shape.
    """
    extracted = skipped = 0
    total = len(manifest)
    for position, row in enumerate(manifest.itertuples(index=False), start=1):
        clip_id = str(row.clip_id)
        target = feature_cache_path(features_dir, clip_id)
        if target.is_file() and not overwrite:
            skipped += 1
            continue
        try:
            frames = frame_reader(raw_dir / str(row.path), frames_per_clip, image_size)
            features = extractor(preprocess_frames(frames, preprocessing))
            array = validate_features(features, frames_per_clip, feature_dim, f"clip {clip_id}")
        except ValueError as exc:
            raise ValueError(f"Feature extraction failed for clip {clip_id!r}: {exc}") from exc
        _save_atomic(target, array)
        extracted += 1
        if position % 50 == 0 or position == total:
            LOGGER.info("Processed %d/%d clips", position, total)
    LOGGER.info("Feature extraction done: %d extracted, %d cached", extracted, skipped)
    return ExtractionSummary(extracted=extracted, skipped=skipped)


def load_features(
    manifest: pd.DataFrame,
    features_dir: Path,
    frames_per_clip: int,
    feature_dim: int = FEATURE_DIM,
) -> npt.NDArray[np.float32]:
    """Stack cached features for ``manifest`` rows into ``(n_clips, frames, feature_dim)``.

    Raises:
        FileNotFoundError: If a clip has not been extracted yet.
        ValueError: If ``manifest`` is empty or a cached array has the wrong shape.
    """
    if manifest.empty:
        raise ValueError("Cannot load features for an empty manifest")
    arrays: list[npt.NDArray[np.float32]] = []
    for clip_id in manifest["clip_id"].astype(str):
        path = feature_cache_path(features_dir, clip_id)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing features for clip {clip_id!r} ({path}); run `vdetect extract-features`"
            )
        arrays.append(validate_features(np.load(path), frames_per_clip, feature_dim, str(path)))
    return np.stack(arrays).astype(np.float32)
