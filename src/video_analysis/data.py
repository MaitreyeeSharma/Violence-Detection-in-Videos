"""Dataset manifest construction and deterministic, group-aware splitting.

A manifest is a CSV with one row per clip::

    clip_id,group_id,label,label_name,path,split

``path`` is relative to the raw data directory. ``group_id`` identifies the source
recording; all clips of a group are assigned to the same split so near-duplicate footage
cannot leak from training into validation or test.
"""

import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from video_analysis.config import DEFAULT_VIDEO_EXTENSIONS

LOGGER = logging.getLogger(__name__)

#: Class folder name -> binary label. ``1`` is the positive (violence) class.
LABELS: Final = {"non_violence": 0, "violence": 1}
SPLITS: Final = ("train", "validation", "test")
MANIFEST_COLUMNS: Final = ("clip_id", "group_id", "label", "label_name", "path", "split")


def _is_video(path: Path, allowed_extensions: set[str]) -> bool:
    return path.is_file() and path.suffix.lower() in allowed_extensions


def _group_for(relative_to_class: Path, clip_id: str, pattern: re.Pattern[str] | None) -> str:
    """Derive the source group of a clip (sub-folder, then regex, then the clip itself)."""
    if len(relative_to_class.parts) > 1:
        return relative_to_class.parts[0]
    if pattern is not None:
        match = pattern.search(relative_to_class.stem)
        if match is not None and match.group("group"):
            return match.group("group")
    return clip_id


def discover_clips(
    raw_dir: Path,
    extensions: Iterable[str] = DEFAULT_VIDEO_EXTENSIONS,
    group_regex: str | None = None,
) -> pd.DataFrame:
    """Scan ``raw_dir/{violence,non_violence}`` for videos and return an unsplit manifest.

    Raises:
        FileNotFoundError: If a class folder is missing.
        ValueError: If no videos are found or two files map to the same clip ID.
    """
    allowed = {extension.lower() for extension in extensions}
    pattern = re.compile(group_regex) if group_regex else None
    rows: list[dict[str, object]] = []
    for label_name, label in LABELS.items():
        class_dir = raw_dir / label_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        videos = sorted(path for path in class_dir.rglob("*") if _is_video(path, allowed))
        LOGGER.info("Found %d %s clips in %s", len(videos), label_name, class_dir)
        for video in videos:
            relative = video.relative_to(raw_dir)
            clip_id = relative.with_suffix("").as_posix()
            row = {
                "clip_id": clip_id,
                "group_id": _group_for(video.relative_to(class_dir), clip_id, pattern),
                "label": label,
                "label_name": label_name,
                "path": relative.as_posix(),
            }
            rows.append(row)
    if not rows:
        raise ValueError(f"No videos with extensions {sorted(allowed)} found under {raw_dir}")
    manifest = pd.DataFrame(rows)
    duplicated = manifest.loc[manifest["clip_id"].duplicated(), "clip_id"].tolist()
    if duplicated:
        raise ValueError(f"Clip IDs must be unique; duplicates: {duplicated[:5]}")
    return manifest


def _split_counts(
    n_groups: int,
    validation_fraction: float,
    test_fraction: float,
) -> tuple[int, int]:
    """Return ``(n_validation, n_test)`` group counts, keeping at least one training group."""
    n_test = round(n_groups * test_fraction)
    n_validation = round(n_groups * validation_fraction)
    if n_groups >= 3:
        n_test = max(n_test, 1)
        n_validation = max(n_validation, 1)
    max_holdout = max(n_groups - 1, 0)
    while n_validation + n_test > max_holdout:
        if n_validation >= n_test and n_validation > 0:
            n_validation -= 1
        else:
            n_test -= 1
    return n_validation, n_test


def assign_splits(
    manifest: pd.DataFrame,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Assign every group to ``train``, ``validation`` or ``test``.

    Groups are stratified by their majority label and shuffled with a seeded generator
    after sorting, so the result depends only on the group IDs, labels and ``seed``.

    Raises:
        ValueError: If any split would end up empty.
    """
    group_labels = manifest.groupby("group_id")["label"].mean().ge(0.5).astype(int)
    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}
    for stratum in sorted(group_labels.unique()):
        groups = sorted(group_labels.index[group_labels == stratum])
        order = rng.permutation(len(groups))
        shuffled = [groups[i] for i in order]
        n_validation, n_test = _split_counts(len(shuffled), validation_fraction, test_fraction)
        n_holdout = n_validation + n_test
        for group in shuffled[:n_test]:
            assignment[group] = "test"
        for group in shuffled[n_test:n_holdout]:
            assignment[group] = "validation"
        for group in shuffled[n_holdout:]:
            assignment[group] = "train"

    result = manifest.copy()
    result["split"] = result["group_id"].map(assignment)
    counts = result["split"].value_counts()
    empty = [split for split in SPLITS if counts.get(split, 0) == 0]
    if empty:
        raise ValueError(
            f"Splits {empty} are empty; add more source groups "
            "(at least 3 per class are needed for train/validation/test)"
        )
    for split in SPLITS:
        subset = result[result["split"] == split]
        LOGGER.info(
            "%-10s clips=%d groups=%d positives=%d",
            split,
            len(subset),
            subset["group_id"].nunique(),
            int(subset["label"].sum()),
        )
    return result


def build_manifest(
    raw_dir: Path,
    *,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
    extensions: Iterable[str] = DEFAULT_VIDEO_EXTENSIONS,
    group_regex: str | None = None,
) -> pd.DataFrame:
    """Discover clips under ``raw_dir`` and assign group-aware splits."""
    clips = discover_clips(raw_dir, extensions=extensions, group_regex=group_regex)
    manifest = assign_splits(clips, validation_fraction, test_fraction, seed)
    validate_manifest(manifest)
    return manifest.loc[:, list(MANIFEST_COLUMNS)]


def validate_manifest(manifest: pd.DataFrame) -> None:
    """Check schema, labels, splits, clip uniqueness and absence of group leakage.

    Raises:
        ValueError: On the first violated invariant.
    """
    missing = set(MANIFEST_COLUMNS) - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if manifest.loc[:, list(MANIFEST_COLUMNS)].isna().any().any():
        raise ValueError("Manifest contains missing values")
    if manifest["clip_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate clip IDs")
    if not manifest["label"].isin([0, 1]).all():
        raise ValueError("Manifest labels must be 0 or 1")
    if not manifest["split"].isin(SPLITS).all():
        raise ValueError(f"Manifest splits must be one of {SPLITS}")
    if (manifest.groupby("group_id")["split"].nunique() > 1).any():
        raise ValueError("Group leakage across splits")


def write_manifest(manifest: pd.DataFrame, path: Path) -> None:
    """Validate and write a manifest CSV, creating parent folders as needed."""
    validate_manifest(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False)
    LOGGER.info("Wrote manifest with %d clips to %s", len(manifest), path)


def load_manifest(path: Path) -> pd.DataFrame:
    """Read and validate a manifest CSV.

    Raises:
        FileNotFoundError: If the manifest does not exist.
        ValueError: If the manifest is invalid.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}; run `vdetect manifest` first")
    manifest = pd.read_csv(
        path,
        dtype={"clip_id": str, "group_id": str, "label_name": str, "path": str, "split": str},
    )
    validate_manifest(manifest)
    return manifest
