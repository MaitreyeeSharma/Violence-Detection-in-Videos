"""LSTM classifier over sequences of VGG16 ``fc2`` features.

The layer stack follows the original training notebook
(``notebooks/01_original_training.ipynb``)::

    LSTM(512) -> Dense(1024, relu) -> Dense(50, sigmoid) -> head

The notebook's head was ``Dense(2, softmax)`` trained with mean squared error on one-hot
labels. Here the head is a single sigmoid unit trained with binary cross-entropy, the
standard equivalent for two mutually exclusive classes, because a single probability is
what the evaluation and inference contracts consume. Optional dropout (default 0, as in
the notebook) is applied after the LSTM.
"""

from typing import Any, Final

from video_analysis.config import ModelConfig

INPUT_NAME: Final = "fc2_features"
OUTPUT_NAME: Final = "violence_probability"


def build_classifier(
    config: ModelConfig,
    frames_per_clip: int,
    learning_rate: float | None = None,
) -> Any:
    """Build the classifier for inputs of shape ``(batch, frames_per_clip, feature_dim)``.

    Args:
        config: Layer sizes and dropout.
        frames_per_clip: Sequence length.
        learning_rate: If given, compile with Adam, binary cross-entropy and accuracy/AUC
            metrics; otherwise return an uncompiled model.

    Returns:
        A ``keras.Model`` emitting one sigmoid probability per clip.
    """
    from tensorflow import keras

    layers = keras.layers
    inputs = keras.Input(shape=(frames_per_clip, config.feature_dim), name=INPUT_NAME)
    hidden = layers.LSTM(config.lstm_units, name="lstm")(inputs)
    if config.dropout > 0:
        hidden = layers.Dropout(config.dropout, name="dropout")(hidden)
    hidden = layers.Dense(config.dense_units, activation="relu", name="dense")(hidden)
    hidden = layers.Dense(config.bottleneck_units, activation="sigmoid", name="bottleneck")(hidden)
    outputs = layers.Dense(1, activation="sigmoid", name=OUTPUT_NAME)(hidden)
    model = keras.Model(inputs=inputs, outputs=outputs, name="vgg16_lstm_classifier")
    if learning_rate is not None:
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss="binary_crossentropy",
            metrics=[
                keras.metrics.BinaryAccuracy(name="accuracy"),
                keras.metrics.AUC(name="auc"),
            ],
        )
    return model
