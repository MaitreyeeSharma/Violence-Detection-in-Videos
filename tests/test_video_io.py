"""Frame decoding against a small synthetic video (skipped without OpenCV)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from video_analysis.features import extract_features, load_features
from video_analysis.frames import read_frames

cv2 = pytest.importorskip("cv2")

pytestmark = pytest.mark.video

N_FRAMES = 30
WIDTH, HEIGHT = 64, 48
GRAY_STEP = 8


def _write_video(path: Path, n_frames: int = N_FRAMES) -> Path:
    """Write an MJPG AVI whose frame ``i`` is uniformly gray with value ``i * GRAY_STEP``."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (WIDTH, HEIGHT))
    assert writer.isOpened(), "OpenCV could not open an MJPG writer"
    try:
        for index in range(n_frames):
            writer.write(np.full((HEIGHT, WIDTH, 3), index * GRAY_STEP, dtype=np.uint8))
    finally:
        writer.release()
    return path


def test_read_frames_samples_evenly_and_resizes(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "clip.avi")
    frames = read_frames(video, count=5, image_size=32)
    assert frames.shape == (5, 32, 32, 3)
    assert frames.dtype == np.float32
    # sample_indices(30, 5) == [0, 7, 14, 22, 29]
    expected = np.array([0, 7, 14, 22, 29]) * GRAY_STEP
    np.testing.assert_allclose(frames.mean(axis=(1, 2, 3)), expected, atol=6)


def test_read_frames_short_video_repeats_frames(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "short.avi", n_frames=3)
    frames = read_frames(video, count=20, image_size=16)
    assert frames.shape == (20, 16, 16, 3)
    np.testing.assert_allclose(frames[0], frames[1], atol=1)


def test_read_frames_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Cannot open video"):
        read_frames(tmp_path / "missing.avi")


def test_extract_features_end_to_end_with_real_frames(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    (raw_dir / "violence").mkdir(parents=True)
    _write_video(raw_dir / "violence" / "clip.avi")
    manifest = pd.DataFrame({"clip_id": ["violence/clip"], "path": ["violence/clip.avi"]})

    def mean_extractor(batch: np.ndarray) -> np.ndarray:
        return batch.mean(axis=(1, 2)).repeat(2, axis=1)

    summary = extract_features(
        manifest,
        raw_dir,
        tmp_path / "features",
        extractor=mean_extractor,
        frames_per_clip=4,
        image_size=16,
        feature_dim=6,
        preprocessing="rescale",
    )
    assert summary.extracted == 1
    features = load_features(manifest, tmp_path / "features", frames_per_clip=4, feature_dim=6)
    assert features.shape == (1, 4, 6)
    assert np.all((features >= 0) & (features <= 1))
