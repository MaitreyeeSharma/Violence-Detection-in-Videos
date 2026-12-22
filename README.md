# Violence Detection in Videos

## Problem

Reviewers need to understand how many clips a violence classifier misses and how often it flags ordinary footage. A single accuracy score hides that trade-off.

See the [system architecture](#architecture) for the main pipeline.

## Threshold review

Compare decision thresholds on labeled validation clips. Use 1 for violence and 0 for non-violence. Keep the test set separate.

![Threshold review running locally with fictional input](review/preview.png)

Download the repository and open [review/index.html](review/index.html) locally. Expand **Edit input records**, change the example JSON and select **Apply changes**. Filter the table to export just the visible rows. This standalone tool processes up to 500 records in memory and has no live connection to the main application.

Run `node review/analysis.test.cjs` from the repository root to check the calculations and input validation with Node.js 22.

## Project overview

**A reproducible CNN-LSTM pipeline that classifies short video clips as violent or non-violent.**

[![CI](https://github.com/MaitreyeeSharma/Violence-Detection-in-Videos/actions/workflows/ci.yml/badge.svg)](https://github.com/MaitreyeeSharma/Violence-Detection-in-Videos/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-%E2%89%A52.16-orange)

## Overview

Reviewing hours of footage for violent incidents is slow, and research models that try to help are often hard to reproduce. This project turns a research notebook into a clean, testable pipeline. Each clip is reduced to 20 evenly spaced frames, each frame is described by an ImageNet-pretrained VGG16 network, and an LSTM reads that sequence to output a probability of violence. It is meant for engineers and researchers who want a reproducible video-classification baseline they can train and evaluate on their own data.

**Highlights**

- **End-to-end CLI.** One `vdetect` command takes you from a folder of videos to a trained model and held-out metrics in five steps.
- **Leakage-safe evaluation.** Clips from the same recording never cross train, validation and test; the threshold is chosen on validation only.
- **Resumable feature cache.** VGG16 features are stored per clip as `.npy`, so interrupted runs pick up where they stopped.
- **Config-driven and validated.** All settings live in one YAML file; unknown keys and invalid values are rejected.
- **Tested without a GPU.** 156 tests run without TensorFlow, a dataset or weights (about 99% coverage); a separate CI job tests the Keras model.
- **Container-ready.** A CPU Docker image bundles OpenCV, TensorFlow and the CLI.

## Table of contents

- [Tech stack](#tech-stack)
- [Architecture](#architecture)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Testing and quality](#testing-and-quality)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Changelog](#changelog)

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 / 3.12 |
| Deep learning | TensorFlow / Keras >= 2.16 (VGG16, LSTM) |
| Video decoding | OpenCV (`opencv-python-headless`) |
| Data and metrics | NumPy, pandas, scikit-learn |
| Configuration | YAML (PyYAML) with typed dataclasses |
| Quality | pytest, pytest-cov, ruff, mypy, pre-commit |
| Delivery | Docker (CPU image), GitHub Actions |

## Architecture

```mermaid
flowchart LR
    A[Video clip] --> B[Sample 20 frames<br/>evenly]
    B --> C[Resize 224x224<br/>VGG16 preprocessing]
    C --> D[VGG16 fc2<br/>20 x 4096]
    D --> E[(Per-clip .npy cache)]
    E --> F[LSTM 512]
    F --> G[Dense 1024 ReLU]
    G --> H[Dense 50 sigmoid]
    H --> I[Dense 1 sigmoid<br/>P violence]
    I --> J[Validation-selected<br/>threshold]
```

**How it works**

1. **Manifest.** Videos are scanned from `data/raw/violence/` and `data/raw/non_violence/`, given a `group_id`, and split by group into train, validation and test.
2. **Frames.** 20 frame indices are spread evenly over each clip (short clips repeat frames), converted from BGR to RGB, resized to 224x224 and preprocessed for VGG16.
3. **Features.** VGG16's `fc2` layer turns each frame into a 4096-d vector, giving a `(20, 4096)` array per clip, cached on disk.
4. **Classifier.** An LSTM reads the sequence and dense layers output one probability of violence.
5. **Threshold and metrics.** A decision threshold is picked on validation predictions, then applied once to the test split.

| Module | Responsibility |
|---|---|
| `config.py` | Frozen dataclasses loaded from YAML; rejects unknown keys and invalid values. |
| `data.py` | Builds the manifest (one row per clip) and the deterministic, label-stratified, group-aware split. |
| `frames.py` | Frame sampling, decoding, resizing and preprocessing. |
| `features.py` | VGG16 `fc2` extractor and resumable per-clip `.npy` cache with shape checks. |
| `model.py` | LSTM classifier using the original notebook's layer stack. |
| `train.py` | Seeded training with early stopping, checkpointing, CSV and TensorBoard logs. |
| `evaluation.py` | Schema and leakage checks, validation threshold sweep, test metrics. |
| `inference.py` | Scores a single clip with shape and probability validation. |
| `cli.py` | The `vdetect` entry point and its five commands. |

## Getting started

### Prerequisites

- Python 3.11 or 3.12
- Git
- Optional: Docker, to run the pipeline in a container
- A labelled set of video clips (none are included; see [`data/README.md`](data/README.md))

### Installation

```bash
git clone https://github.com/MaitreyeeSharma/Violence-Detection-in-Videos.git
cd Violence-Detection-in-Videos
python -m venv .venv
```

Activate the virtual environment:

```bash
source .venv/bin/activate        # macOS / Linux
```

```powershell
.venv\Scripts\Activate.ps1       # Windows (PowerShell)
```

Install the package with the extras you need:

```bash
pip install -e ".[video,train,dev]"   # full pipeline + dev tools
pip install -e .                      # core only: manifest, evaluate, tests
```

| Extra | Installs | Needed for |
|---|---|---|
| *(core)* | numpy, pandas, scikit-learn, PyYAML | `manifest`, `evaluate`, tests |
| `video` | opencv-python-headless | Decoding frames |
| `train` | tensorflow >= 2.16 | `extract-features`, `train`, `predict` |
| `dev` | pytest, pytest-cov, ruff, mypy, pre-commit | Development |

### Run locally

Place videos under `data/raw/violence/` and `data/raw/non_violence/` (optionally one sub-folder per source recording), then check the CLI:

```bash
vdetect --help
python -m video_analysis --help   # equivalent
```

### Run with Docker

The image installs the full pipeline on CPU. Its entry point is `vdetect`, and with no arguments it prints the CLI help.

```bash
docker build -t vdetect .
docker run --rm vdetect --help
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" \
  -v "$PWD/outputs:/app/outputs" vdetect manifest
```

## Usage

The pipeline is five commands. Each one prints a JSON summary when it finishes.

| Step | Command | Writes |
|---|---|---|
| 1. Manifest | `vdetect manifest --config configs/default.yaml` | `data/manifest.csv` (`clip_id, group_id, label, label_name, path, split`); prints clips, groups and positives per split |
| 2. Features | `vdetect extract-features --config configs/default.yaml` | `data/features/<clip>.npy`, shape `(20, 4096)`; reruns skip cached clips (use `--overwrite` to recompute) |
| 3. Train | `vdetect train --config configs/default.yaml` | `models/classifier.keras` and the files in `outputs/` listed below |
| 4. Evaluate | `vdetect evaluate outputs/predictions.csv --output outputs/evaluation.json` | `outputs/evaluation.json`; prints test metrics at the chosen threshold |
| 5. Predict | `vdetect predict path/to/clip.mp4 --classifier models/classifier.keras --threshold 0.45` | Nothing; prints `score`, `threshold` and `positive` for the clip |

`make manifest features train evaluate` runs steps 1 to 4. Every command accepts `--log-level`. For step 5, pass the threshold reported under `validation.threshold` in `outputs/evaluation.json` (`0.45` above is only an example).

Training writes:

| Path | Content |
|---|---|
| `models/classifier.keras` | Best classifier by validation loss |
| `outputs/training_log.csv` | Per-epoch loss, accuracy and AUC |
| `outputs/tensorboard/` | TensorBoard logs |
| `outputs/predictions.csv` | `clip_id, group_id, split, label, score` for validation and test |
| `outputs/config.json` | Resolved configuration used for the run |

`outputs/evaluation.json` contains the selection rule, the chosen validation metrics, the test metrics (threshold, confusion counts, precision, recall, F1, ROC AUC, average precision) and the full validation sweep.

### Evaluation methodology

- **Group-aware split.** Clips cut from the same recording share a `group_id`, and a group is never split across train, validation and test. Groups are stratified by label and shuffled with a fixed seed, so the split is deterministic for a given dataset and config. The manifest and the evaluator both reject group leakage.
- **Validation-only model selection.** Early stopping and checkpointing monitor validation loss. The threshold is swept from 0.05 to 0.95 on validation predictions, maximising F1 (ties broken by precision, then closeness to 0.5).
- **Single test read-out.** The chosen threshold is applied unchanged to the test split.

## Configuration

All settings live in [`configs/default.yaml`](configs/default.yaml). Copy it and pass `--config` to change them. Omitted keys fall back to the same defaults.

<details>
<summary>Full configuration reference</summary>

| Key | Default | Meaning |
|---|---|---|
| `seed` | `42` | Split shuffling and `keras.utils.set_random_seed` |
| `paths.raw_dir` / `manifest` / `features_dir` | `data/raw` / `data/manifest.csv` / `data/features` | Input videos, manifest and feature cache |
| `paths.models_dir` / `outputs_dir` | `models` / `outputs` | Checkpoint and run outputs |
| `data.frames_per_clip` | `20` | Frames sampled per clip (LSTM sequence length) |
| `data.image_size` | `224` | VGG16 input resolution |
| `data.preprocessing` | `vgg16` | `vgg16` (ImageNet caffe-style) or `rescale` (x/255, legacy notebook) |
| `data.validation_fraction` / `test_fraction` | `0.1` / `0.2` | Fraction of groups per class |
| `data.group_regex` | `null` | Regex with a `(?P<group>...)` group applied to file stems |
| `data.video_extensions` | `.mp4 .avi .mov .mkv` | Files picked up by `manifest` |
| `model.feature_dim` | `4096` | VGG16 `fc2` output size |
| `model.lstm_units` / `dense_units` / `bottleneck_units` | `512` / `1024` / `50` | Layer sizes |
| `model.dropout` | `0.0` | Dropout after the LSTM |
| `training.learning_rate` | `0.001` | Adam learning rate |
| `training.batch_size` / `epochs` | `500` / `200` | Notebook values; epochs is an upper bound |
| `training.early_stopping_patience` | `20` | Epochs without validation-loss improvement |
| `training.feature_batch_size` | `32` | Frames per VGG16 forward pass during extraction |

</details>

## Project structure

```text
.
├── .github/workflows/ci.yml    # lint, type check, tests, TensorFlow job
├── configs/default.yaml        # all tunable settings
├── data/README.md              # expected dataset layout (data itself is git-ignored)
├── notebooks/                  # original research notebooks, kept for provenance
├── src/video_analysis/
│   ├── cli.py                  # vdetect entry point
│   ├── config.py               # typed YAML config
│   ├── data.py                 # manifest + group-aware split
│   ├── frames.py               # sampling, decoding, preprocessing
│   ├── features.py             # VGG16 fc2 extraction and cache
│   ├── model.py                # LSTM classifier
│   ├── train.py                # training loop and prediction export
│   ├── evaluation.py           # threshold selection and metrics
│   └── inference.py            # single-clip scoring
├── tests/                      # pytest suite (tf-marked tests need TensorFlow)
├── CHANGELOG.md
├── Dockerfile                  # CPU image, entry point vdetect
├── Makefile                    # dev and pipeline shortcuts
└── pyproject.toml              # package, extras, tool config
```

## Testing and quality

| Make target | Raw equivalent | What it does |
|---|---|---|
| `make lint` | `ruff check . && ruff format --check .` | Lint and format check |
| `make typecheck` | `mypy` | Static types on `src/` |
| `make test` | `pytest --cov --cov-report=term-missing --cov-fail-under=80` | Test suite with an 80% coverage gate |
| `make test-tf` | `pytest -m tf -v` | TensorFlow model tests (needs the `train` extra) |
| `make check` | all of the above except `test-tf` | Everything CI runs except the TensorFlow job |

**What is covered**

- 156 tests pass without TensorFlow (1 skipped), at about 99% line and branch coverage.
- Frame sampling, preprocessing, manifests, group-aware splits, config validation, evaluation, feature caching, inference checks and the CLI.
- Frame decoding runs on a synthetic video generated with OpenCV (skipped when OpenCV is absent).
- The 6 `tf`-marked tests build the classifier, run a forward pass on random `(2, 20, 4096)` input, take a training step, round-trip a `.keras` save and compare the NumPy preprocessing with `keras.applications.vgg16.preprocess_input`.

**What CI runs** (GitHub Actions, on pushes to `main` and on pull requests)

- **Lint:** ruff lint and format check.
- **Type check:** mypy.
- **Tests:** pytest with the coverage gate on Python 3.11 and 3.12.
- **TensorFlow model tests:** the `tf` suite on CPU TensorFlow.

Pre-commit hooks run the same lint and type checks locally (`make install` sets them up).

## Design decisions

- **Keep the original model, fix the method.** The VGG16 `fc2` features and the LSTM layer stack match the notebook, so results stay comparable; the changes are in sampling, splitting, loss and evaluation.
- **Split by recording, not by clip.** Clips cut from one recording are near-duplicates, so splitting them by clip inflates test scores.
- **Cache features once.** VGG16 extraction is the slow step. Caching it per clip makes training runs fast and repeatable.
- **Light core install.** Heavy libraries are imported only inside the commands that need them, so `manifest`, `evaluate` and the tests run without TensorFlow or OpenCV.
- **One probability, tuned threshold.** A single sigmoid output gives a score that can be thresholded on validation data instead of a fixed 0.5 cut-off.

<details>
<summary>Original notebook vs this pipeline</summary>

| Original notebook | This pipeline | Reason |
|---|---|---|
| First 20 consecutive frames | 20 frames evenly spaced over the clip | Covers the whole clip, not its first second |
| Random shuffle, positional 72/8/20 split | Seeded, group-aware split | Reproducible, no near-duplicate leakage |
| `Dense(2, softmax)` + MSE on one-hot labels | `Dense(1, sigmoid)` + binary cross-entropy | Standard binary objective; one probability for thresholding |
| Pixels / 255 | ImageNet caffe preprocessing (`rescale` still available) | Matches how the VGG16 weights were trained |
| Fixed 200 epochs | Up to 200 epochs with early stopping on validation loss | Avoids selecting the last epoch blindly |
| Accuracy on a 0.5 cut-off | Validation-selected threshold, test precision/recall/F1/AUC | Threshold not tuned on test data |

</details>

## Limitations

- **No trained weights or measured results are included.** Run the pipeline on your own data to obtain metrics.
- The original training data is not redistributed; see [`data/README.md`](data/README.md).
- Twenty frames per clip capture coarse motion only; short or fast events can be missed.
- VGG16 frame features ignore audio and fine temporal detail.
- Performance on different footage (camera angle, resolution, lighting, sports versus real incidents) is unknown until measured.

### Responsible use

This is a research prototype for clip-level classification. Its scores are not evidence and must not drive automated decisions about people. Keep a human reviewer in the loop, measure error rates in the target setting before any use, and only process footage you are licensed and permitted to use, with consent and privacy safeguards.

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for release notes.
