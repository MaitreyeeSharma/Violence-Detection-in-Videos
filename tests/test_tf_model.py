"""Model and TensorFlow-dependent checks. Run with ``pytest -m tf`` (train extra)."""

from pathlib import Path

import numpy as np
import pytest

from video_analysis.config import ModelConfig
from video_analysis.features import FEATURE_DIM, build_feature_extractor
from video_analysis.frames import preprocess_frames
from video_analysis.inference import validate_probability
from video_analysis.model import OUTPUT_NAME, build_classifier

tf = pytest.importorskip("tensorflow")

pytestmark = pytest.mark.tf

FRAMES = 20


@pytest.fixture(autouse=True)
def _seed() -> None:
    tf.keras.utils.set_random_seed(0)


def _random_features(batch: int, frames: int = FRAMES, dim: int = FEATURE_DIM) -> np.ndarray:
    return np.random.default_rng(0).standard_normal((batch, frames, dim)).astype(np.float32)


def test_forward_pass_shape_and_range() -> None:
    model = build_classifier(ModelConfig(), FRAMES, learning_rate=1e-3)
    outputs = np.asarray(model.predict(_random_features(2), verbose=0))
    assert outputs.shape == (2, 1)
    assert np.all((outputs >= 0) & (outputs <= 1))


def test_layer_stack_matches_original_notebook() -> None:
    model = build_classifier(ModelConfig(), FRAMES)
    assert model.input_shape == (None, FRAMES, FEATURE_DIM)
    assert model.get_layer("lstm").units == 512
    assert model.get_layer("dense").units == 1024
    assert model.get_layer("bottleneck").units == 50
    assert model.get_layer(OUTPUT_NAME).units == 1
    layer_names = [layer.name for layer in model.layers]
    assert "dropout" not in layer_names


def test_optional_dropout_layer() -> None:
    model = build_classifier(ModelConfig(dropout=0.3), FRAMES)
    assert model.get_layer("dropout").rate == pytest.approx(0.3)


def test_one_training_step_and_save_round_trip(tmp_path: Path) -> None:
    config = ModelConfig(lstm_units=8, dense_units=16, bottleneck_units=4, feature_dim=32)
    model = build_classifier(config, frames_per_clip=5, learning_rate=1e-3)
    features = _random_features(8, frames=5, dim=32)
    labels = np.array([0, 1] * 4, dtype=np.float32)
    history = model.fit(features, labels, epochs=1, batch_size=4, verbose=0)
    assert np.isfinite(history.history["loss"][0])

    path = tmp_path / "classifier.keras"
    model.save(str(path))
    restored = tf.keras.models.load_model(str(path), compile=False)
    np.testing.assert_allclose(
        restored.predict(features, verbose=0),
        model.predict(features, verbose=0),
        rtol=1e-5,
        atol=1e-6,
    )
    validate_probability(restored.predict(features[:1], verbose=0))


def test_numpy_preprocessing_matches_keras() -> None:
    frames = np.random.default_rng(1).uniform(0, 255, (2, 8, 8, 3)).astype(np.float32)
    expected = tf.keras.applications.vgg16.preprocess_input(frames.copy())
    np.testing.assert_allclose(preprocess_frames(frames, "vgg16"), expected, rtol=1e-5, atol=1e-3)


def test_feature_extractor_outputs_fc2() -> None:
    extractor = build_feature_extractor(weights=None)
    assert extractor.output_shape == (None, FEATURE_DIM)
    frames = np.zeros((1, 224, 224, 3), dtype=np.float32)
    assert np.asarray(extractor.predict(frames, verbose=0)).shape == (1, FEATURE_DIM)
