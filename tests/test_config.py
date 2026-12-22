import json
from pathlib import Path
from typing import Any

import pytest

from video_analysis.config import Config, config_from_dict, load_config

DEFAULT_YAML = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_default_yaml_matches_builtin_defaults() -> None:
    assert load_config(DEFAULT_YAML) == Config()


def test_defaults_follow_original_notebook() -> None:
    config = load_config(None)
    assert config.data.frames_per_clip == 20
    assert config.data.image_size == 224
    assert config.model.feature_dim == 4096
    assert config.model.lstm_units == 512
    assert config.model.dense_units == 1024
    assert config.model.bottleneck_units == 50


def test_partial_override(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "seed: 7\n"
        "paths:\n  features_dir: /tmp/features\n"
        "data:\n  frames_per_clip: 10\n  video_extensions: ['.MP4']\n"
        "training:\n  epochs: 3\n",
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.seed == 7
    assert config.paths.features_dir == Path("/tmp/features")
    assert config.paths.raw_dir == Path("data/raw")
    assert config.data.frames_per_clip == 10
    assert config.data.video_extensions == (".mp4",)
    assert config.training.epochs == 3
    assert config.training.batch_size == 500


def test_empty_file_gives_defaults(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    assert load_config(path) == Config()


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


@pytest.mark.parametrize("text", ["seed: [1, 2", "- just\n- a list\n"])
def test_invalid_yaml_or_root(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"sede": 1}, "Unknown top-level"),
        ({"model": {"lstm_unit": 3}}, "Unknown keys"),
        ({"model": [1, 2]}, "must be a mapping"),
        ({"paths": {"raw_dir": 5}}, "path string"),
        ({"seed": -1}, "seed"),
        ({"seed": True}, "seed"),
        ({"data": {"frames_per_clip": 0}}, "frames_per_clip"),
        ({"data": {"image_size": "224"}}, "image_size"),
        ({"data": {"preprocessing": "imagenet"}}, "preprocessing"),
        ({"data": {"validation_fraction": 0}}, "validation_fraction"),
        ({"data": {"test_fraction": 1.5}}, "test_fraction"),
        ({"data": {"validation_fraction": 0.5, "test_fraction": 0.5}}, "below 1"),
        ({"data": {"group_regex": "("}}, "valid regex"),
        ({"data": {"group_regex": "^(cam\\d+)"}}, "named group"),
        ({"data": {"video_extensions": "mp4"}}, "list"),
        ({"data": {"video_extensions": []}}, "empty"),
        ({"data": {"video_extensions": ["mp4"]}}, "start with"),
        ({"model": {"dropout": 1.0}}, "dropout"),
        ({"model": {"dropout": "high"}}, "number"),
        ({"training": {"learning_rate": 0}}, "learning_rate"),
        ({"training": {"batch_size": 1.5}}, "batch_size"),
        ({"training": {"early_stopping_patience": 0}}, "early_stopping_patience"),
    ],
)
def test_invalid_values(raw: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        config_from_dict(raw)


def test_to_dict_is_json_serialisable() -> None:
    payload = Config().to_dict()
    restored = json.loads(json.dumps(payload))
    assert restored["paths"]["raw_dir"] == "data/raw"
    assert restored["data"]["video_extensions"] == [".mp4", ".avi", ".mov", ".mkv"]
    assert config_from_dict(restored) == Config()
