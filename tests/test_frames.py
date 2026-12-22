import numpy as np
import pytest

from video_analysis.frames import IMAGENET_BGR_MEAN, preprocess_frames, sample_indices


@pytest.mark.parametrize(
    ("frame_count", "count", "expected"),
    [
        (2, 20, [0] * 10 + [1] * 10),
        (1, 5, [0, 0, 0, 0, 0]),
        (20, 20, list(range(20))),
        (30, 5, [0, 7, 14, 22, 29]),
        (100, 2, [0, 99]),
        (7, 1, [0]),
    ],
)
def test_sample_indices_values(frame_count: int, count: int, expected: list[int]) -> None:
    np.testing.assert_array_equal(sample_indices(frame_count, count), expected)


@pytest.mark.parametrize("frame_count", [1, 2, 19, 20, 21, 500, 10_000])
def test_sample_indices_cover_whole_clip(frame_count: int) -> None:
    indices = sample_indices(frame_count)
    assert len(indices) == 20
    assert indices[0] == 0
    assert indices[-1] == frame_count - 1
    assert np.all(np.diff(indices) >= 0)
    assert indices.dtype == np.int64


def test_short_clip_repeats_frames() -> None:
    indices = sample_indices(2)
    assert len(indices) == 20
    assert (indices[0], indices[-1]) == (0, 1)


@pytest.mark.parametrize(("frame_count", "count"), [(0, 20), (-1, 20), (10, 0), (10, -3)])
def test_sample_indices_rejects_invalid(frame_count: int, count: int) -> None:
    with pytest.raises(ValueError, match="Video must contain frames"):
        sample_indices(frame_count, count)


def test_preprocess_vgg16_flips_channels_and_subtracts_mean() -> None:
    frames = np.zeros((2, 4, 4, 3), dtype=np.float32)
    frames[..., 0] = 255.0  # pure red in RGB
    result = preprocess_frames(frames, "vgg16")
    assert result.shape == frames.shape
    assert result.dtype == np.float32
    expected_pixel = np.array([0.0, 0.0, 255.0], dtype=np.float32) - IMAGENET_BGR_MEAN
    np.testing.assert_allclose(result[1, 2, 3], expected_pixel, rtol=1e-6)


def test_preprocess_does_not_mutate_input() -> None:
    frames = np.full((1, 2, 2, 3), 10.0, dtype=np.float32)
    preprocess_frames(frames, "vgg16")
    assert np.all(frames == 10.0)


def test_preprocess_rescale() -> None:
    frames = np.full((1, 2, 2, 3), 255, dtype=np.uint8)
    result = preprocess_frames(frames, "rescale")
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, 1.0)


def test_preprocess_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Unknown preprocessing mode"):
        preprocess_frames(np.zeros((1, 2, 2, 3)), "imagenet")


@pytest.mark.parametrize("shape", [(4, 4), (1, 4, 4, 1), (1, 4, 4, 4)])
def test_preprocess_rejects_non_rgb(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="RGB"):
        preprocess_frames(np.zeros(shape), "vgg16")
