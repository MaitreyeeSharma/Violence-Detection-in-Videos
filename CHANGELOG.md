# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-22

### Added

- Installable `video_analysis` package (src layout, `pyproject.toml`) with `video`,
  `train` and `dev` extras.
- `vdetect` CLI with `manifest`, `extract-features`, `train`, `evaluate` and `predict`
  commands; also available as `python -m video_analysis`.
- Typed YAML configuration (`configs/default.yaml`) with validation of every value.
- Dataset manifest builder with group IDs and a deterministic, label-stratified,
  group-aware train/validation/test split.
- VGG16 `fc2` feature extraction with a resumable per-clip `.npy` cache.
- LSTM classifier matching the original notebook's layer stack, and a seeded training
  loop with early stopping, checkpointing, CSV and TensorBoard logging, and export of
  validation/test predictions in the evaluation format.
- pytest suite covering sampling, preprocessing, manifests, splits, config, evaluation,
  feature caching, CLI and (behind the `tf` marker) the Keras model.
- CI: ruff lint and format check, mypy, tests on Python 3.11 and 3.12 with a coverage
  gate, and a CPU TensorFlow job. Pre-commit hooks, Makefile, EditorConfig, Dockerfile.

### Changed

- Evaluation and inference code rewritten for readability with type hints, docstrings
  and explicit errors; the evaluation logic and validation rules are unchanged.
- Classifier head is a single sigmoid unit trained with binary cross-entropy instead of
  a two-way softmax trained with mean squared error.
- Original notebooks moved to `notebooks/` as `01_original_training.ipynb` and
  `02_original_inference.ipynb`.

### Removed

- Root `infer.py` and `evaluate.py` scripts (replaced by `vdetect predict` and
  `vdetect evaluate`) and `requirements-*.txt` files (replaced by extras).
- Sample `.mp4` clips, generated `.eps` plots and empty placeholder files.
