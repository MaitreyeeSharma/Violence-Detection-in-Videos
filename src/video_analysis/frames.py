"""Deterministic frame sampling, decoding and VGG16 input preprocessing.

OpenCV is imported lazily so that sampling and preprocessing can be used (and tested)
without the ``video`` extra installed.
"""

import logging
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

LOGGER = logging.getLogger(__name__)

DEFAULT_FRAMES_PER_CLIP: Final = 20
DEFAULT_IMAGE_SIZE: Final = 224
#: Per-channel ImageNet means in BGR order, as used by ``keras.applications.vgg16``.
IMAGENET_BGR_MEAN: Final = np.array([103.939, 116.779, 123.68], dtype=np.float32)


def sample_indices(
    frame_count: int,
    count: int = DEFAULT_FRAMES_PER_CLIP,
) -> npt.NDArray[np.int64]:
    """Return ``count`` evenly spaced frame indices covering ``[0, frame_count - 1]``.

    Short videos yield repeated indices so every clip maps to a fixed-length sequence.

    Raises:
        ValueError: If the video has no frames or ``count`` is not positive.
    """
    if frame_count < 1 or count < 1:
        raise ValueError("Video must contain frames and count must be positive")
    return np.rint(np.linspace(0, frame_count - 1, count)).astype(np.int64)


def read_frames(
    video: Path | str,
    count: int = DEFAULT_FRAMES_PER_CLIP,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> npt.NDArray[np.float32]:
    """Decode ``count`` evenly sampled RGB frames resized to ``image_size`` x ``image_size``.

    Returns:
        Array of shape ``(count, image_size, image_size, 3)`` with values in ``[0, 255]``.

    Raises:
        ValueError: If the video cannot be opened or a sampled frame cannot be decoded.
    """
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = sample_indices(frame_count, count)
        frames = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Could not decode frame {index} of {video}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(rgb, (image_size, image_size)))
        return np.asarray(frames, dtype=np.float32)
    finally:
        capture.release()


def preprocess_frames(frames: npt.ArrayLike, mode: str = "vgg16") -> npt.NDArray[np.float32]:
    """Convert RGB frames in ``[0, 255]`` to model input.

    Args:
        frames: Array of shape ``(..., height, width, 3)`` in RGB order.
        mode: ``"vgg16"`` reproduces ``keras.applications.vgg16.preprocess_input``
            (RGB to BGR, ImageNet mean subtraction, no scaling). ``"rescale"`` divides by
            255, matching the original notebook.

    Raises:
        ValueError: If the channel axis is not 3 or ``mode`` is unknown.
    """
    array = np.asarray(frames, dtype=np.float32)
    if array.ndim < 3 or array.shape[-1] != 3:
        raise ValueError(f"Expected RGB frames with a trailing channel axis, got {array.shape}")
    if mode == "vgg16":
        return (array[..., ::-1] - IMAGENET_BGR_MEAN).astype(np.float32)
    if mode == "rescale":
        return (array / np.float32(255.0)).astype(np.float32)
    raise ValueError(f"Unknown preprocessing mode: {mode!r}")
