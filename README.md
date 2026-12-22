# Video Classification | CNN + LSTM
![CI](https://github.com/MaitreyeeSharma/Voilence-Detection-using-CNN-and-LSTM/actions/workflows/evaluation-ci.yml/badge.svg)

An academic binary video-classification prototype exploring spatial features with VGG16 and temporal sequence modeling with LSTM. This repository retains original experiment notebooks and adds a reproducible, testable evaluation pipeline.

## Technical objective
Classify a short video sequence into two labels using frame-level visual features and temporal context. Evaluate model discrimination and threshold trade-offs on held-out groups, not training data.

## Architecture
```mermaid
flowchart LR
 A[Local video] --> B[20 evenly sampled frames]
 B --> C[224x224 RGB / VGG16 preprocessing]
 C --> D[4096-dim fc2 feature sequence]
 D --> E[LSTM sigmoid classifier]
 E --> F[Score and validation-selected threshold]
 F --> G[Held-out evaluation]
```

## Engineering additions
- Fixed-length, deterministic frame sampling, including short clips; explicit decode and shape validation.
- Optional CLI inference using user-supplied compatible trained VGG16 feature and LSTM checkpoints.
- Evaluation CLI with strict prediction schema, duplicate and source-group leakage detection.
- Validation-only threshold sweep with test-set precision, recall, F1, confusion matrix, ROC AUC and average precision.
- Unit tests and CI independent of large models or datasets.

## Repository layout
| Path | Role |
|---|---|
| DWDM/dwdm.ipynb | Original training experiments |
| DWDM/inference.ipynb | Historical inference prototype |
| video_analysis/inference.py | Frame sampling and optional checkpoint inference |
| video_analysis/evaluation.py | Group-aware evaluation and threshold selection |
| infer.py | Local clip CLI |
| evaluate.py | Held-out prediction evaluation CLI |
| tests/ | Sampling, holdout and leakage checks |

## Reproduce evaluation
```bash
pip install -r requirements-eval.txt
python -m unittest discover -s tests -v
python evaluate.py predictions.csv --output evaluation.json
```
CSV contract: clip_id, group_id (source recording/group), split (validation or test), label (0 or 1), score (probability from 0 to 1). Provide real, independently evaluated predictions from consented/licensed data; both splits require both labels. Group IDs cannot cross splits. The validator cannot independently verify how original training was split.

## Optional inference
```bash
pip install -r requirements-inference.txt
python infer.py sample.mp4 --features vgg16_fc2.h5 --classifier model.h5 --threshold 0.5
```
Use the validation-selected threshold instead of the illustrative 0.5. The feature model must output 4096 fc2 features per frame and the classifier must accept 20 frames and emit a single probability. Confirm preprocessing and class mapping match training.

## Reproduction limitations
The original notebooks use local paths and require unavailable checkpoints; no trained model, dataset or measured performance is supplied. The optional inference path requires independent validation with compatible checkpoints and has not been run against a trained model. The new evaluation tests use synthetic probabilities to validate metric arithmetic, not model accuracy. Use consented/licensed media only; this is a research prototype and not a production monitoring or automated safety-decision system.
