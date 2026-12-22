from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from video_analysis.features import (
    ExtractionSummary,
    FeatureExtractor,
    extract_features,
    feature_cache_path,
    load_features,
    validate_features,
)

FRAMES = 4
DIM = 8
SIZE = 6


def _manifest() -> pd.DataFrame:
    rows = {
        "clip_id": ["violence/g1/a", "non_violence/b"],
        "path": ["violence/g1/a.mp4", "non_violence/b.mp4"],
    }
    return pd.DataFrame(rows)


class FakeReader:
    """Frame reader that records calls and returns constant frames."""

    def __init__(self) -> None:
        self.calls: list[Path] = []

    def __call__(self, video: Path, count: int, image_size: int) -> np.ndarray:
        self.calls.append(video)
        return np.full((count, image_size, image_size, 3), 128.0, dtype=np.float32)


def fake_extractor(batch: np.ndarray) -> np.ndarray:
    return np.ones((batch.shape[0], DIM), dtype=np.float32) * batch.mean()


def _extract(
    tmp_path: Path,
    reader: FakeReader,
    extractor: FeatureExtractor = fake_extractor,
    overwrite: bool = False,
) -> ExtractionSummary:
    return extract_features(
        _manifest(),
        tmp_path / "raw",
        tmp_path / "features",
        extractor=extractor,
        frames_per_clip=FRAMES,
        image_size=SIZE,
        feature_dim=DIM,
        preprocessing="rescale",
        frame_reader=reader,
        overwrite=overwrite,
    )


def test_feature_cache_path_flattens_separators(tmp_path: Path) -> None:
    path = feature_cache_path(tmp_path, "violence/g1/a")
    assert path == tmp_path / "violence__g1__a.npy"


@pytest.mark.parametrize("clip_id", ["", "/abs", "violence/../x"])
def test_feature_cache_path_rejects_unsafe_ids(tmp_path: Path, clip_id: str) -> None:
    with pytest.raises(ValueError, match="Invalid clip ID"):
        feature_cache_path(tmp_path, clip_id)


def test_validate_features() -> None:
    array = validate_features(np.zeros((FRAMES, DIM), dtype=np.float64), FRAMES, DIM)
    assert array.dtype == np.float32
    with pytest.raises(ValueError, match="shape"):
        validate_features(np.zeros((FRAMES + 1, DIM)), FRAMES, DIM)
    with pytest.raises(ValueError, match="Non-finite"):
        validate_features(np.full((FRAMES, DIM), np.nan), FRAMES, DIM)


def test_extract_writes_cache_and_is_resumable(tmp_path: Path) -> None:
    reader = FakeReader()
    summary = _extract(tmp_path, reader)
    assert summary.extracted == 2
    assert summary.skipped == 0
    assert reader.calls == [
        tmp_path / "raw" / "violence/g1/a.mp4",
        tmp_path / "raw" / "non_violence/b.mp4",
    ]
    cached = np.load(tmp_path / "features" / "violence__g1__a.npy")
    assert cached.shape == (FRAMES, DIM)
    np.testing.assert_allclose(cached, 128.0 / 255.0, rtol=1e-5)
    assert not list((tmp_path / "features").glob("*.tmp"))

    second = _extract(tmp_path, reader)
    assert (second.extracted, second.skipped) == (0, 2)
    assert len(reader.calls) == 2

    third = _extract(tmp_path, reader, overwrite=True)
    assert third.extracted == 2


def test_extract_rejects_wrong_feature_shape(tmp_path: Path) -> None:
    def bad_extractor(batch: np.ndarray) -> np.ndarray:
        return np.ones((batch.shape[0], DIM + 1))

    with pytest.raises(ValueError, match="violence/g1/a"):
        _extract(tmp_path, FakeReader(), extractor=bad_extractor)
    assert not (tmp_path / "features" / "violence__g1__a.npy").exists()


def test_load_features_stacks_in_manifest_order(tmp_path: Path) -> None:
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    np.save(features_dir / "violence__g1__a.npy", np.zeros((FRAMES, DIM)))
    np.save(features_dir / "non_violence__b.npy", np.ones((FRAMES, DIM)))
    stacked = load_features(_manifest(), features_dir, FRAMES, DIM)
    assert stacked.shape == (2, FRAMES, DIM)
    assert stacked.dtype == np.float32
    assert stacked[0].sum() == 0
    assert stacked[1].sum() == FRAMES * DIM


def test_load_features_missing_clip(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="extract-features"):
        load_features(_manifest(), tmp_path, FRAMES, DIM)


def test_load_features_empty_manifest(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        load_features(_manifest().iloc[0:0], tmp_path, FRAMES, DIM)
