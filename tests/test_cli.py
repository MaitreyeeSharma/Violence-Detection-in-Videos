import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from video_analysis import __version__, features, inference, train
from video_analysis.cli import build_parser, main
from video_analysis.features import ExtractionSummary
from video_analysis.train import TrainingArtifacts


def _write_config(tmp_path: Path, raw_dir: Path) -> Path:
    config = tmp_path / "config.yaml"
    config.write_text(
        "paths:\n"
        f"  raw_dir: {raw_dir.as_posix()}\n"
        f"  manifest: {(tmp_path / 'manifest.csv').as_posix()}\n"
        f"  features_dir: {(tmp_path / 'features').as_posix()}\n"
        f"  models_dir: {(tmp_path / 'models').as_posix()}\n"
        f"  outputs_dir: {(tmp_path / 'outputs').as_posix()}\n",
        encoding="utf-8",
    )
    return config


# ---------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    ("argv", "command"),
    [
        (["manifest"], "manifest"),
        (["manifest", "--raw-dir", "x", "--output", "m.csv"], "manifest"),
        (["extract-features", "--overwrite"], "extract-features"),
        (["train", "--config", "c.yaml"], "train"),
        (["evaluate", "p.csv"], "evaluate"),
        (["predict", "v.mp4", "--classifier", "c.keras", "--threshold", "0.4"], "predict"),
    ],
)
def test_parser_accepts_commands(argv: list[str], command: str) -> None:
    args = build_parser().parse_args(argv)
    assert args.command == command
    assert callable(args.handler)


def test_parser_types() -> None:
    argv = ["predict", "v.mp4", "--classifier", "c.keras", "--threshold", "0.25", "-c", "x.yaml"]
    args = build_parser().parse_args(argv)
    assert args.video == Path("v.mp4")
    assert args.threshold == 0.25
    assert args.config == Path("x.yaml")
    assert args.features_model is None


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["unknown"],
        ["evaluate"],
        ["predict", "v.mp4", "--threshold", "0.5"],
        ["predict", "v.mp4", "--classifier", "c.keras", "--threshold", "1.5"],
        ["predict", "v.mp4", "--classifier", "c.keras", "--threshold", "abc"],
        ["--log-level", "LOUD", "manifest"],
    ],
)
def test_parser_rejects_invalid(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(argv)
    assert excinfo.value.code == 2


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--version"])
    assert __version__ in capsys.readouterr().out


# ---------------------------------------------------------------- commands


def test_manifest_command(
    tmp_path: Path,
    raw_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = _write_config(tmp_path, raw_dir)
    assert main(["manifest", "--config", str(config)]) == 0
    manifest = pd.read_csv(tmp_path / "manifest.csv")
    assert len(manifest) == 40
    summary = json.loads(capsys.readouterr().out)
    assert summary["splits"]["test"]["groups"] == 4


def test_manifest_command_reports_errors(tmp_path: Path) -> None:
    assert main(["manifest", "--raw-dir", str(tmp_path / "missing")]) == 1


def test_evaluate_command(
    tmp_path: Path,
    predictions: pd.DataFrame,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "predictions.csv"
    predictions.to_csv(source, index=False)
    output = tmp_path / "reports" / "evaluation.json"
    assert main(["evaluate", str(source), "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert set(report) == {"selection", "validation", "test", "validation_sweep"}
    assert json.loads(capsys.readouterr().out) == report["test"]


def test_evaluate_command_missing_file(tmp_path: Path) -> None:
    assert main(["evaluate", str(tmp_path / "missing.csv")]) == 1


def test_evaluate_command_invalid_predictions(
    tmp_path: Path,
    predictions: pd.DataFrame,
) -> None:
    source = tmp_path / "predictions.csv"
    predictions.assign(split="train").to_csv(source, index=False)
    assert main(["evaluate", str(source), "--output", str(tmp_path / "e.json")]) == 1


def test_extract_features_command(
    tmp_path: Path,
    raw_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _write_config(tmp_path, raw_dir)
    assert main(["manifest", "--config", str(config)]) == 0
    calls: dict[str, Any] = {}

    def fake_extract(manifest: pd.DataFrame, *args: Any, **kwargs: Any) -> ExtractionSummary:
        calls["clips"] = len(manifest)
        calls.update(kwargs)
        return ExtractionSummary(extracted=len(manifest), skipped=0)

    monkeypatch.setattr(features, "build_feature_extractor", lambda: "model")
    monkeypatch.setattr(features, "keras_extractor", lambda model, batch_size: "extractor")
    monkeypatch.setattr(features, "extract_features", fake_extract)
    assert main(["extract-features", "--config", str(config), "--overwrite"]) == 0
    assert calls["clips"] == 40
    assert calls["extractor"] == "extractor"
    assert calls["overwrite"] is True
    assert calls["frames_per_clip"] == 20


def test_train_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifacts = TrainingArtifacts(
        classifier=tmp_path / "classifier.keras",
        predictions=tmp_path / "predictions.csv",
        history=tmp_path / "training_log.csv",
        config=tmp_path / "config.json",
    )
    monkeypatch.setattr(train, "run_training", lambda config: artifacts)
    assert main(["train"]) == 0
    assert "classifier.keras" in capsys.readouterr().out


def test_predict_command(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    received: dict[str, Any] = {}

    def fake_predict(video: Path, features_model: Any, classifier: Path, **kwargs: Any) -> float:
        received.update(kwargs, video=video, classifier=classifier)
        return 0.8

    monkeypatch.setattr(inference, "predict", fake_predict)
    argv = ["predict", "clip.mp4", "--classifier", "c.keras", "--threshold", "0.6"]
    assert main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["positive"] is True
    assert result["score"] == 0.8
    assert received["classifier"] == Path("c.keras")
    assert received["preprocessing"] == "vgg16"


def test_predict_command_missing_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: Any, **kwargs: Any) -> float:
        raise FileNotFoundError("Supply local trained model checkpoints")

    monkeypatch.setattr(inference, "predict", missing)
    argv = ["predict", "clip.mp4", "--classifier", "c.keras", "--threshold", "0.6"]
    assert main(argv) == 1
