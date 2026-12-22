"""Shared fixtures. No fixture here requires OpenCV or TensorFlow."""

from pathlib import Path

import pandas as pd
import pytest

GROUPS_PER_CLASS = 10
CLIPS_PER_GROUP = 2


def _make_raw_dataset(root: Path, groups_per_class: int = GROUPS_PER_CLASS) -> Path:
    """Create ``root/raw/{violence,non_violence}/<group>/<clip>.mp4`` placeholder files."""
    raw_dir = root / "raw"
    for label_name, prefix in (("violence", "v"), ("non_violence", "n")):
        for group in range(groups_per_class):
            group_dir = raw_dir / label_name / f"{prefix}{group:02d}"
            group_dir.mkdir(parents=True)
            for clip in range(CLIPS_PER_GROUP):
                (group_dir / f"clip{clip}.mp4").write_bytes(b"")
    return raw_dir


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """Raw data folder with 10 source groups of 2 clips per class."""
    return _make_raw_dataset(tmp_path)


@pytest.fixture
def predictions() -> pd.DataFrame:
    """Valid predictions with both classes in validation and test."""
    data = {
        "clip_id": ["a", "b", "c", "d", "e", "f", "g", "h"],
        "group_id": ["ga", "gb", "gc", "gd", "ge", "gf", "gg", "gh"],
        "split": ["validation"] * 4 + ["test"] * 4,
        "label": [0, 0, 1, 1, 0, 0, 1, 1],
        "score": [0.1, 0.4, 0.35, 0.9, 0.2, 0.6, 0.7, 0.8],
    }
    return pd.DataFrame(data)
