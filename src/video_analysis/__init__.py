"""Reproducible VGG16 + LSTM pipeline for binary violence classification in video clips.

Core modules (config, data, evaluation, frame sampling) depend only on NumPy, pandas,
scikit-learn and PyYAML. OpenCV (``video`` extra) and TensorFlow (``train`` extra) are
imported lazily by the functions that need them.
"""

__version__ = "1.0.0"
