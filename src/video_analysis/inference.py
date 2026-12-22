"""Score a single clip with user-supplied trained checkpoints (none are bundled)."""

import logging
from pathlib import Path

import numpy as np
import numpy.typing as npt

from video_analysis.features import FEATURE_DIM, validate_features
from video_analysis.frames import (
    DEFAULT_FRAMES_PER_CLIP,
    DEFAULT_IMAGE_SIZE,
    preprocess_frames,
    read_frames,
    sample_indices,
)

LOGGER = logging.getLogger(__name__)

__all__ = ["predict", "read_frames", "sample_indices", "validate_probability"]


def validate_probability(output: npt.ArrayLike) -> float:
    """Return the single sigmoid probability in ``output``.

    Raises:
        ValueError: If ``output`` does not hold exactly one finite value in ``[0, 1]``.
    """
    result = np.asarray(output, dtype=np.float64).reshape(-1)
    if len(result) != 1 or not np.isfinite(result[0]) or not 0 <= result[0] <= 1:
        raise ValueError("Expected single sigmoid probability")
    return float(result[0])


def predict(  # pragma: no cover - needs TensorFlow + OpenCV; see tests/test_tf_model.py
    video: Path | str,
    feature_checkpoint: Path | str | None,
    classifier_checkpoint: Path | str,
    *,
    frames_per_clip: int = DEFAULT_FRAMES_PER_CLIP,
    image_size: int = DEFAULT_IMAGE_SIZE,
    feature_dim: int = FEATURE_DIM,
    preprocessing: str = "vgg16",
) -> float:
    """Return the violence probability for ``video``.

    Args:
        video: Path to a local clip.
        feature_checkpoint: Saved feature extractor (frames -> ``fc2`` features). If
            ``None``, the ImageNet VGG16 ``fc2`` extractor used for training is built.
        classifier_checkpoint: Saved classifier produced by ``vdetect train``.
        frames_per_clip: Must match training.
        image_size: Must match training.
        feature_dim: Must match training.
        preprocessing: Must match training (``vgg16`` or ``rescale``).

    Raises:
        FileNotFoundError: If a checkpoint path does not exist.
        ValueError: If features or the output have an unexpected shape or range.
    """
    from tensorflow import keras

    from video_analysis.features import build_feature_extractor

    checkpoints = [classifier_checkpoint]
    if feature_checkpoint is not None:
        checkpoints.append(feature_checkpoint)
    for checkpoint in checkpoints:
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"Supply local trained model checkpoints: {checkpoint}")

    if feature_checkpoint is None:
        extractor = build_feature_extractor()
    else:
        extractor = keras.models.load_model(feature_checkpoint, compile=False)
    classifier = keras.models.load_model(classifier_checkpoint, compile=False)

    frames = preprocess_frames(read_frames(video, frames_per_clip, image_size), preprocessing)
    features = validate_features(
        extractor.predict(frames, verbose=0),
        frames_per_clip,
        feature_dim,
        "VGG16 fc2 features",
    )
    probability = validate_probability(classifier.predict(features[None, ...], verbose=0))
    LOGGER.info("Scored %s: %.4f", video, probability)
    return probability
