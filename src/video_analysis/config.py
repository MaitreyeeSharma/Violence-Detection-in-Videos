"""Typed, validated run configuration loaded from YAML.

All sections and keys are optional. Defaults mirror ``configs/default.yaml`` and the
architecture of the original training notebook. Unknown keys are rejected so that typos
fail loudly instead of being silently ignored.
"""

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Final

import yaml

LOGGER = logging.getLogger(__name__)

PREPROCESSING_MODES: Final = ("vgg16", "rescale")
DEFAULT_VIDEO_EXTENSIONS: Final = (".mp4", ".avi", ".mov", ".mkv")
_SECTIONS: Final = ("paths", "data", "model", "training")


def _require_positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return float(value)


def _require_open_fraction(name: str, value: object) -> None:
    number = _require_number(name, value)
    if not 0 < number < 1:
        raise ValueError(f"{name} must be in (0, 1), got {value!r}")


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem locations for data, artifacts and run outputs."""

    raw_dir: Path = Path("data/raw")
    manifest: Path = Path("data/manifest.csv")
    features_dir: Path = Path("data/features")
    models_dir: Path = Path("models")
    outputs_dir: Path = Path("outputs")


@dataclass(frozen=True)
class DataConfig:
    """Frame sampling, preprocessing and dataset split settings."""

    frames_per_clip: int = 20
    image_size: int = 224
    preprocessing: str = "vgg16"
    validation_fraction: float = 0.1
    test_fraction: float = 0.2
    group_regex: str | None = None
    video_extensions: tuple[str, ...] = DEFAULT_VIDEO_EXTENSIONS

    def __post_init__(self) -> None:
        _require_positive_int("data.frames_per_clip", self.frames_per_clip)
        _require_positive_int("data.image_size", self.image_size)
        if self.preprocessing not in PREPROCESSING_MODES:
            modes = " or ".join(PREPROCESSING_MODES)
            raise ValueError(f"data.preprocessing must be {modes}, got {self.preprocessing!r}")
        _require_open_fraction("data.validation_fraction", self.validation_fraction)
        _require_open_fraction("data.test_fraction", self.test_fraction)
        if self.validation_fraction + self.test_fraction >= 1:
            raise ValueError("data.validation_fraction + data.test_fraction must be below 1")
        if self.group_regex is not None:
            try:
                pattern = re.compile(self.group_regex)
            except re.error as exc:
                raise ValueError(f"data.group_regex is not a valid regex: {exc}") from exc
            if "group" not in pattern.groupindex:
                raise ValueError("data.group_regex must define a named group '(?P<group>...)'")
        if not self.video_extensions:
            raise ValueError("data.video_extensions must not be empty")
        for extension in self.video_extensions:
            if not isinstance(extension, str) or not extension.startswith("."):
                raise ValueError(f"Video extensions must start with '.', got {extension!r}")


@dataclass(frozen=True)
class ModelConfig:
    """LSTM classifier hyper-parameters (see ``video_analysis.model``)."""

    feature_dim: int = 4096
    lstm_units: int = 512
    dense_units: int = 1024
    bottleneck_units: int = 50
    dropout: float = 0.0

    def __post_init__(self) -> None:
        _require_positive_int("model.feature_dim", self.feature_dim)
        _require_positive_int("model.lstm_units", self.lstm_units)
        _require_positive_int("model.dense_units", self.dense_units)
        _require_positive_int("model.bottleneck_units", self.bottleneck_units)
        dropout = _require_number("model.dropout", self.dropout)
        if not 0 <= dropout < 1:
            raise ValueError(f"model.dropout must be in [0, 1), got {self.dropout!r}")


@dataclass(frozen=True)
class TrainingConfig:
    """Optimisation settings for feature extraction and classifier training."""

    learning_rate: float = 0.001
    batch_size: int = 500
    epochs: int = 200
    early_stopping_patience: int = 20
    feature_batch_size: int = 32

    def __post_init__(self) -> None:
        if _require_number("training.learning_rate", self.learning_rate) <= 0:
            raise ValueError(f"training.learning_rate must be > 0, got {self.learning_rate!r}")
        _require_positive_int("training.batch_size", self.batch_size)
        _require_positive_int("training.epochs", self.epochs)
        _require_positive_int("training.early_stopping_patience", self.early_stopping_patience)
        _require_positive_int("training.feature_batch_size", self.feature_batch_size)


@dataclass(frozen=True)
class Config:
    """Complete run configuration."""

    seed: int = 42
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {self.seed!r}")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML-serialisable representation of the configuration."""
        result = _to_plain(asdict(self))
        assert isinstance(result, dict)
        return result


def _to_plain(value: Any) -> Any:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {key: _to_plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_to_plain(item) for item in value]
    return value


def _field_names(cls: type[Any]) -> set[str]:
    return {item.name for item in fields(cls)}


def _section(raw: Mapping[str, Any], name: str, cls: type[Any]) -> dict[str, Any]:
    value = raw.get(name)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"Config section '{name}' must be a mapping")
    unknown = set(value) - _field_names(cls)
    if unknown:
        raise ValueError(f"Unknown keys in config section '{name}': {sorted(unknown)}")
    return dict(value)


def config_from_dict(raw: Mapping[str, Any]) -> Config:
    """Build and validate a :class:`Config` from a parsed YAML mapping.

    Raises:
        ValueError: If the mapping has unknown keys or invalid values.
    """
    if not isinstance(raw, Mapping):
        raise ValueError("Config root must be a mapping")
    unknown = set(raw) - {"seed", *_SECTIONS}
    if unknown:
        raise ValueError(f"Unknown top-level config keys: {sorted(unknown)}")

    paths_raw = _section(raw, "paths", PathsConfig)
    for key, value in paths_raw.items():
        if not isinstance(value, str | Path):
            raise ValueError(f"paths.{key} must be a path string, got {value!r}")
    paths = PathsConfig(**{key: Path(value) for key, value in paths_raw.items()})

    data_raw = _section(raw, "data", DataConfig)
    if "video_extensions" in data_raw:
        extensions = data_raw["video_extensions"]
        if isinstance(extensions, str) or not isinstance(extensions, Sequence):
            raise ValueError("data.video_extensions must be a list of extensions")
        data_raw["video_extensions"] = tuple(str(item).lower() for item in extensions)

    kwargs: dict[str, Any] = {
        "paths": paths,
        "data": DataConfig(**data_raw),
        "model": ModelConfig(**_section(raw, "model", ModelConfig)),
        "training": TrainingConfig(**_section(raw, "training", TrainingConfig)),
    }
    if "seed" in raw:
        kwargs["seed"] = raw["seed"]
    return Config(**kwargs)


def load_config(path: Path | str | None = None) -> Config:
    """Load a configuration file, or return the built-in defaults when ``path`` is None.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file is not valid YAML or fails validation.
    """
    if path is None:
        LOGGER.debug("No config file given; using built-in defaults")
        return Config()
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {config_path}: {exc}") from exc
    LOGGER.debug("Loaded config from %s", config_path)
    return config_from_dict(raw if raw is not None else {})
