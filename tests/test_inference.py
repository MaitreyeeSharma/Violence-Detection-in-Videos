import numpy as np
import pytest

from video_analysis.inference import validate_probability


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ([0.3], 0.3),
        ([[0.7]], 0.7),
        (np.array([[0.0]], dtype=np.float32), 0.0),
        (1.0, 1.0),
    ],
)
def test_validate_probability_accepts(output: object, expected: float) -> None:
    assert validate_probability(output) == pytest.approx(expected)


@pytest.mark.parametrize("output", [[0.1, 0.2], [], [np.nan], [np.inf], [1.5], [-0.1]])
def test_validate_probability_rejects(output: list[float]) -> None:
    with pytest.raises(ValueError, match="single sigmoid probability"):
        validate_probability(output)
