from pathlib import Path

import pandas as pd
import pytest

from video_analysis.data import (
    MANIFEST_COLUMNS,
    SPLITS,
    _split_counts,
    assign_splits,
    build_manifest,
    discover_clips,
    load_manifest,
    validate_manifest,
    write_manifest,
)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _build(raw_dir: Path, seed: int = 42) -> pd.DataFrame:
    return build_manifest(raw_dir, validation_fraction=0.1, test_fraction=0.2, seed=seed)


# ---------------------------------------------------------------- discovery


def test_discover_clips_labels_and_groups(raw_dir: Path) -> None:
    clips = discover_clips(raw_dir)
    assert len(clips) == 40
    assert set(clips["label"]) == {0, 1}
    row = clips[clips["clip_id"] == "violence/v03/clip1"].iloc[0]
    assert row["group_id"] == "v03"
    assert row["label"] == 1
    assert row["label_name"] == "violence"
    assert row["path"] == "violence/v03/clip1.mp4"
    assert clips["clip_id"].is_unique


def test_flat_files_are_their_own_group(tmp_path: Path) -> None:
    _touch(tmp_path / "violence" / "fi001.avi")
    _touch(tmp_path / "non_violence" / "no001.AVI")
    _touch(tmp_path / "non_violence" / "notes.txt")
    clips = discover_clips(tmp_path)
    assert sorted(clips["clip_id"]) == ["non_violence/no001", "violence/fi001"]
    assert (clips["group_id"] == clips["clip_id"]).all()


def test_group_regex_groups_by_filename_prefix(tmp_path: Path) -> None:
    _touch(tmp_path / "violence" / "cam1_0001.mp4")
    _touch(tmp_path / "non_violence" / "cam1_0002.mp4")
    _touch(tmp_path / "non_violence" / "other.mp4")
    clips = discover_clips(tmp_path, group_regex=r"^(?P<group>cam\d+)_")
    groups = dict(zip(clips["clip_id"], clips["group_id"], strict=True))
    assert groups["violence/cam1_0001"] == "cam1"
    assert groups["non_violence/cam1_0002"] == "cam1"
    assert groups["non_violence/other"] == "non_violence/other"


def test_missing_class_folder(tmp_path: Path) -> None:
    _touch(tmp_path / "violence" / "a.mp4")
    with pytest.raises(FileNotFoundError, match="non_violence"):
        discover_clips(tmp_path)


def test_no_videos(tmp_path: Path) -> None:
    (tmp_path / "violence").mkdir()
    (tmp_path / "non_violence").mkdir()
    with pytest.raises(ValueError, match="No videos"):
        discover_clips(tmp_path)


def test_duplicate_clip_ids(tmp_path: Path) -> None:
    _touch(tmp_path / "violence" / "a.mp4")
    _touch(tmp_path / "violence" / "a.avi")
    _touch(tmp_path / "non_violence" / "b.mp4")
    with pytest.raises(ValueError, match="unique"):
        discover_clips(tmp_path)


# ---------------------------------------------------------------- splitting


@pytest.mark.parametrize(
    ("n_groups", "validation_fraction", "test_fraction", "expected"),
    [
        (10, 0.1, 0.2, (1, 2)),
        (3, 0.1, 0.2, (1, 1)),
        (2, 0.1, 0.2, (0, 0)),
        (1, 0.1, 0.2, (0, 0)),
        (5, 0.4, 0.4, (2, 2)),
        (4, 0.4, 0.4, (1, 2)),
    ],
)
def test_split_counts(
    n_groups: int,
    validation_fraction: float,
    test_fraction: float,
    expected: tuple[int, int],
) -> None:
    n_validation, n_test = _split_counts(n_groups, validation_fraction, test_fraction)
    assert (n_validation, n_test) == expected
    assert n_validation + n_test <= max(n_groups - 1, 0)


def test_split_has_no_group_leakage(raw_dir: Path) -> None:
    manifest = _build(raw_dir)
    assert manifest.groupby("group_id")["split"].nunique().max() == 1
    assert list(manifest.columns) == list(MANIFEST_COLUMNS)


def test_split_is_deterministic(raw_dir: Path) -> None:
    pd.testing.assert_frame_equal(_build(raw_dir, seed=7), _build(raw_dir, seed=7))


def test_split_depends_on_seed(raw_dir: Path) -> None:
    first = _build(raw_dir, seed=1).set_index("clip_id")["split"]
    second = _build(raw_dir, seed=2).set_index("clip_id")["split"]
    assert not first.equals(second)


def test_split_is_stratified_by_group_label(raw_dir: Path) -> None:
    manifest = _build(raw_dir)
    for split in SPLITS:
        subset = manifest[manifest["split"] == split]
        assert set(subset["label"]) == {0, 1}, split
    groups = manifest.drop_duplicates("group_id")
    counts = groups.groupby(["split", "label"]).size()
    # 10 groups per class: 7 train, 1 validation, 2 test.
    assert counts[("train", 0)] == counts[("train", 1)] == 7
    assert counts[("validation", 0)] == counts[("validation", 1)] == 1
    assert counts[("test", 0)] == counts[("test", 1)] == 2


def test_mixed_label_group_stays_together() -> None:
    data = {
        "clip_id": [f"c{i}" for i in range(8)],
        "group_id": ["shared", "shared", "g1", "g2", "g3", "g4", "g5", "g6"],
        "label": [1, 0, 1, 1, 0, 0, 1, 0],
    }
    clips = pd.DataFrame(data)
    result = assign_splits(clips, validation_fraction=0.25, test_fraction=0.25, seed=0)
    assert result.loc[result["group_id"] == "shared", "split"].nunique() == 1
    assert set(result["split"]) == set(SPLITS)


def test_too_few_groups_raises(tmp_path: Path) -> None:
    _touch(tmp_path / "violence" / "a.mp4")
    _touch(tmp_path / "non_violence" / "b.mp4")
    with pytest.raises(ValueError, match="empty"):
        _build(tmp_path)


# ---------------------------------------------------------------- persistence


def test_manifest_round_trip(raw_dir: Path, tmp_path: Path) -> None:
    manifest = _build(raw_dir)
    path = tmp_path / "out" / "manifest.csv"
    write_manifest(manifest, path)
    loaded = load_manifest(path)
    pd.testing.assert_frame_equal(loaded, manifest, check_dtype=False)


def test_load_manifest_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="vdetect manifest"):
        load_manifest(tmp_path / "missing.csv")


def _valid_manifest() -> pd.DataFrame:
    rows = {
        "clip_id": ["a", "b", "c"],
        "group_id": ["g1", "g2", "g3"],
        "label": [0, 1, 0],
        "label_name": ["non_violence", "violence", "non_violence"],
        "path": ["non_violence/a.mp4", "violence/b.mp4", "non_violence/c.mp4"],
        "split": ["train", "validation", "test"],
    }
    return pd.DataFrame(rows)


def test_validate_manifest_accepts_valid() -> None:
    validate_manifest(_valid_manifest())


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("label", [0, 2, 0], "0 or 1"),
        ("split", ["train", "holdout", "test"], "splits"),
        ("clip_id", ["a", "a", "c"], "duplicate"),
        ("group_id", ["g1", "g1", "g3"], "leakage"),
        ("path", ["x", None, "z"], "missing values"),
    ],
)
def test_validate_manifest_rejects(column: str, value: list[object], message: str) -> None:
    manifest = _valid_manifest()
    manifest[column] = value
    with pytest.raises(ValueError, match=message):
        validate_manifest(manifest)


def test_validate_manifest_missing_column() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        validate_manifest(_valid_manifest().drop(columns=["group_id"]))
