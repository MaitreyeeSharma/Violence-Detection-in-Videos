# Violence Detection in Videos (VGG16 + LSTM)

[![CI](https://github.com/MaitreyeeSharma/Voilence-Detection-using-CNN-and-LSTM/actions/workflows/ci.yml/badge.svg)](https://github.com/MaitreyeeSharma/Voilence-Detection-using-CNN-and-LSTM/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-%E2%89%A52.16-orange)

Binary classification of short video clips as *violence* / *non-violence*. Each clip is
reduced to 20 evenly spaced frames, every frame is encoded by an ImageNet-pretrained
VGG16 (`fc2`, 4096-d), and an LSTM classifies the resulting feature sequence.

The project started as a research notebook. This repository packages it as a reproducible
pipeline: a config-driven CLI that goes from a folder of videos to a group-aware
train/validation/test split, cached features, a trained checkpoint and held-out metrics,
with tests and CI that run without GPUs, datasets or model weights.

## Architecture

```mermaid
flowchart LR
    A[Video clip] --> B[Sample 20 frames<br/>evenly across clip]
    B --> C[RGB, resize 224x224<br/>VGG16 preprocessing]
    C --> D[VGG16 fc2<br/>20 x 4096 features]
    D --> E[(Per-clip .npy cache)]
    E --> F[LSTM 512]
    F --> G[Dense 1024 ReLU]
    G --> H[Dense 50 sigmoid]
    H --> I[Dense 1 sigmoid<br/>P violence]
    I --> J[Threshold chosen<br/>on validation]
```

| Stage | Module | Notes |
|---|---|---|
| Config | `config.py` | Frozen dataclasses loaded from YAML; unknown keys and invalid values are rejected. |
| Manifest + split | `data.py` | One row per clip with `group_id`; deterministic, label-stratified split **by group**. |
| Frames | `frames.py` | Evenly spaced indices (short clips repeat frames), BGR to RGB, resize, preprocessing. |
| Features | `features.py` | VGG16 `fc2` extractor; resumable per-clip `.npy` cache with shape checks. |
| Model | `model.py` | Layer stack from the original notebook (see [Design notes](#design-notes)). |
| Training | `train.py` | Seeded; early stopping and checkpointing on validation loss; CSV + TensorBoard logs. |
| Evaluation | `evaluation.py` | Schema and leakage checks, validation threshold sweep, test metrics. |
| Inference | `inference.py` | Scores one clip with shape and probability validation. |
| CLI | `cli.py` | `vdetect manifest / extract-features / train / evaluate / predict`. |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[video,train,dev]"   # core only: pip install -e .
```

| Extra | Installs | Needed for |
|---|---|---|
| *(core)* | numpy, pandas, scikit-learn, PyYAML | `manifest`, `evaluate`, tests |
| `video` | opencv-python-headless | decoding frames |
| `train` | tensorflow >= 2.16 | `extract-features`, `train`, `predict` |
| `dev` | pytest, pytest-cov, ruff, mypy, pre-commit | development |

## Pipeline

Place videos as described in [`data/README.md`](data/README.md):
`data/raw/violence/*.mp4` and `data/raw/non_violence/*.mp4`, optionally in one
sub-folder per source recording.

```bash
# 1. Scan videos, assign groups, write a group-aware split -> data/manifest.csv
vdetect manifest --config configs/default.yaml

# 2. Cache VGG16 fc2 features per clip -> data/features/*.npy (resumable)
vdetect extract-features --config configs/default.yaml

# 3. Train; best checkpoint -> models/classifier.keras,
#    logs + validation/test predictions -> outputs/
vdetect train --config configs/default.yaml

# 4. Select a threshold on validation, report test metrics -> outputs/evaluation.json
vdetect evaluate outputs/predictions.csv --output outputs/evaluation.json

# 5. Score a new clip with the validation-selected threshold
vdetect predict path/to/clip.mp4 --classifier models/classifier.keras --threshold 0.45
```

`make manifest features train evaluate` runs steps 1-4. Every command accepts
`--log-level`, and `python -m video_analysis` is equivalent to `vdetect`.

Training writes:

| Path | Content |
|---|---|
| `models/classifier.keras` | Best classifier by validation loss |
| `outputs/training_log.csv` | Per-epoch loss, accuracy and AUC |
| `outputs/tensorboard/` | TensorBoard logs |
| `outputs/predictions.csv` | `clip_id, group_id, split, label, score` for validation and test |
| `outputs/config.json` | Resolved configuration used for the run |

## Configuration

All settings live in [`configs/default.yaml`](configs/default.yaml); copy it and pass
`--config` to change them. Omitted keys fall back to the defaults shown below.

| Key | Default | Meaning |
|---|---|---|
| `seed` | `42` | Split shuffling and `keras.utils.set_random_seed` |
| `data.frames_per_clip` | `20` | Frames sampled per clip (LSTM sequence length) |
| `data.image_size` | `224` | VGG16 input resolution |
| `data.preprocessing` | `vgg16` | `vgg16` (ImageNet caffe-style) or `rescale` (x/255, legacy notebook) |
| `data.validation_fraction` / `test_fraction` | `0.1` / `0.2` | Fraction of groups per class |
| `data.group_regex` | `null` | Regex with a `(?P<group>...)` group applied to file stems |
| `model.lstm_units` / `dense_units` / `bottleneck_units` | `512` / `1024` / `50` | Layer sizes |
| `model.dropout` | `0.0` | Dropout after the LSTM |
| `training.learning_rate` | `0.001` | Adam learning rate |
| `training.batch_size` / `epochs` | `500` / `200` | Notebook values; epochs is an upper bound |
| `training.early_stopping_patience` | `20` | Epochs without validation-loss improvement |

## Evaluation methodology

- **Group-aware split.** Clips cut from the same recording share a `group_id`, and a group
  is never split across train, validation and test. Groups are stratified by label and
  shuffled with a fixed seed, so the split is deterministic for a given dataset and config.
  The manifest and the evaluator both reject group leakage.
- **Validation-only model selection.** Early stopping and checkpointing monitor validation
  loss. The decision threshold is swept from 0.05 to 0.95 on validation predictions,
  maximising F1 (ties broken by precision, then closeness to 0.5).
- **Single test read-out.** The chosen threshold is applied unchanged to the test split,
  which reports the confusion matrix, precision, recall, F1, ROC AUC and average precision.

## Testing and quality

```bash
make check     # ruff lint + format check, mypy, pytest with an 80% coverage gate
make test-tf   # TensorFlow model tests (requires the train extra)
```

- The default suite needs no TensorFlow, GPU, dataset or weights. Frame decoding is tested
  on a synthetic video generated with OpenCV (skipped when OpenCV is absent).
- Tests marked `tf` build the classifier, run a forward pass on random `(2, 20, 4096)`
  input, take a training step, round-trip a `.keras` save and compare the NumPy
  preprocessing with `keras.applications.vgg16.preprocess_input`.
- CI runs lint, type checking, tests on Python 3.11 and 3.12, and a separate CPU
  TensorFlow job. Pre-commit hooks run the same lint and type checks locally.

A CPU Docker image bundles the full pipeline:

```bash
docker build -t vdetect .
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" \
  -v "$PWD/outputs:/app/outputs" vdetect manifest
```

## Project structure

```text
.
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
├── Dockerfile
├── Makefile
└── pyproject.toml
```

## Design notes

The pipeline keeps the original notebook's feature extractor and layer stack
(VGG16 `fc2` -> LSTM 512 -> Dense 1024 ReLU -> Dense 50 sigmoid, Adam, 20 frames at
224x224). Deliberate changes, each made for correctness or reproducibility:

| Original notebook | This pipeline | Reason |
|---|---|---|
| First 20 consecutive frames | 20 frames evenly spaced over the clip | Covers the whole clip, not its first second |
| Random shuffle, positional 72/8/20 split | Seeded, group-aware split | Reproducible, no near-duplicate leakage |
| `Dense(2, softmax)` + MSE on one-hot labels | `Dense(1, sigmoid)` + binary cross-entropy | Standard binary objective; one probability for thresholding |
| Pixels / 255 | ImageNet caffe preprocessing (`rescale` still available) | Matches how the VGG16 weights were trained |
| Fixed 200 epochs | Up to 200 epochs with early stopping on validation loss | Avoids selecting the last epoch blindly |
| Accuracy on a 0.5 cut-off | Validation-selected threshold, test precision/recall/F1/AUC | Threshold not tuned on test data |

## Limitations

- **No trained weights or measured results are included.** The numbers printed in the
  legacy notebook come from an unseeded split without group control and are not reported
  as results here. Run the pipeline on your own data to obtain metrics.
- The original training data is not redistributed; see [`data/README.md`](data/README.md).
- Twenty frames per clip capture coarse motion only. Short or fast events can be missed,
  and VGG16 frame features ignore audio and fine temporal detail.
- Performance on footage that differs from the training data (camera angle, resolution,
  lighting, sports versus real incidents) is unknown until measured.

## Responsible use

This is a research prototype for clip-level classification. Its scores are not evidence
and must not drive automated decisions about people. Keep a human reviewer in the loop,
evaluate error rates on the target setting before any use, and only process footage you
are licensed and permitted to use, with appropriate consent and privacy safeguards.
