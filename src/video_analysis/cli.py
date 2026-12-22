"""Command-line interface: ``vdetect <command> [options]``.

Pipeline order: ``manifest`` -> ``extract-features`` -> ``train`` -> ``evaluate``, with
``predict`` for scoring individual clips. Heavy dependencies are imported inside the
command handlers, so ``vdetect manifest`` and ``vdetect evaluate`` work without OpenCV
or TensorFlow installed.
"""

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

from video_analysis import __version__
from video_analysis.config import load_config

LOGGER = logging.getLogger("video_analysis")

LOG_LEVELS: Final = ("DEBUG", "INFO", "WARNING", "ERROR")
DEFAULT_EVALUATION_OUTPUT: Final = Path("outputs/evaluation.json")
RESEARCH_NOTE: Final = "Research prototype; human review required"

Handler = Callable[[argparse.Namespace], int]


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, default=str))


def _probability(value: str) -> float:
    """Argparse type for a decision threshold in ``[0, 1]``."""
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from exc
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {number}")
    return number


def _cmd_manifest(args: argparse.Namespace) -> int:
    from video_analysis.data import build_manifest, write_manifest

    config = load_config(args.config)
    raw_dir = args.raw_dir or config.paths.raw_dir
    output = args.output or config.paths.manifest
    manifest = build_manifest(
        raw_dir,
        validation_fraction=config.data.validation_fraction,
        test_fraction=config.data.test_fraction,
        seed=config.seed,
        extensions=config.data.video_extensions,
        group_regex=config.data.group_regex,
    )
    write_manifest(manifest, output)
    summary = {
        split: {
            "clips": int(len(rows)),
            "groups": int(rows["group_id"].nunique()),
            "positives": int(rows["label"].sum()),
        }
        for split, rows in manifest.groupby("split")
    }
    _print_json({"manifest": output, "splits": summary})
    return 0


def _cmd_extract_features(args: argparse.Namespace) -> int:
    from video_analysis import features
    from video_analysis.data import load_manifest

    config = load_config(args.config)
    manifest = load_manifest(config.paths.manifest)
    model = features.build_feature_extractor()
    summary = features.extract_features(
        manifest,
        config.paths.raw_dir,
        config.paths.features_dir,
        extractor=features.keras_extractor(model, config.training.feature_batch_size),
        frames_per_clip=config.data.frames_per_clip,
        image_size=config.data.image_size,
        feature_dim=config.model.feature_dim,
        preprocessing=config.data.preprocessing,
        overwrite=args.overwrite,
    )
    _print_json({"features_dir": config.paths.features_dir, **asdict(summary)})
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from video_analysis import train

    artifacts = train.run_training(load_config(args.config))
    _print_json(asdict(artifacts))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    import pandas as pd

    from video_analysis.evaluation import evaluate

    if not args.predictions.is_file():
        raise FileNotFoundError(f"Predictions file not found: {args.predictions}")
    result = evaluate(pd.read_csv(args.predictions))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    LOGGER.info("Wrote evaluation report to %s", args.output)
    _print_json(result["test"])
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    from video_analysis import inference

    config = load_config(args.config)
    score = inference.predict(
        args.video,
        args.features_model,
        args.classifier,
        frames_per_clip=config.data.frames_per_clip,
        image_size=config.data.image_size,
        feature_dim=config.model.feature_dim,
        preprocessing=config.data.preprocessing,
    )
    result = {
        "video": args.video,
        "score": score,
        "threshold": args.threshold,
        "positive": score >= args.threshold,
        "note": RESEARCH_NOTE,
    }
    _print_json(result)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the ``vdetect`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="vdetect",
        description="VGG16 + LSTM violence classification pipeline.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--log-level", choices=LOG_LEVELS, default="INFO")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    config_option = argparse.ArgumentParser(add_help=False)
    config_option.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="YAML config file (default: built-in values, identical to configs/default.yaml)",
    )

    manifest = subparsers.add_parser(
        "manifest",
        parents=[config_option],
        help="scan raw videos and write a group-aware train/validation/test manifest",
    )
    manifest.add_argument("--raw-dir", type=Path, default=None, help="override paths.raw_dir")
    manifest.add_argument("--output", type=Path, default=None, help="override paths.manifest")
    manifest.set_defaults(handler=_cmd_manifest)

    extract = subparsers.add_parser(
        "extract-features",
        parents=[config_option],
        help="cache VGG16 fc2 features for every manifest clip (needs video + train extras)",
    )
    extract.add_argument("--overwrite", action="store_true", help="recompute cached features")
    extract.set_defaults(handler=_cmd_extract_features)

    train = subparsers.add_parser(
        "train",
        parents=[config_option],
        help="train the LSTM classifier and write validation/test predictions",
    )
    train.set_defaults(handler=_cmd_train)

    evaluate = subparsers.add_parser(
        "evaluate",
        help="select a threshold on validation predictions and report test metrics",
    )
    evaluate.add_argument("predictions", type=Path, help="CSV written by `vdetect train`")
    evaluate.add_argument("--output", type=Path, default=DEFAULT_EVALUATION_OUTPUT)
    evaluate.set_defaults(handler=_cmd_evaluate)

    predict = subparsers.add_parser(
        "predict",
        parents=[config_option],
        help="score one local clip with trained checkpoints",
    )
    predict.add_argument("video", type=Path)
    predict.add_argument("--classifier", type=Path, required=True, help="classifier .keras file")
    predict.add_argument(
        "--features-model",
        type=Path,
        default=None,
        help="saved feature extractor (default: ImageNet VGG16 fc2, as used in training)",
    )
    predict.add_argument(
        "--threshold",
        type=_probability,
        required=True,
        help="decision threshold, e.g. the validation-selected value from `vdetect evaluate`",
    )
    predict.set_defaults(handler=_cmd_predict)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``vdetect`` console script. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    handler: Handler = args.handler
    try:
        return handler(args)
    except (FileNotFoundError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1
