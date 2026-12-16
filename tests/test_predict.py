import numpy as np
import pytest

from plantdisease.predict import top_predictions


def test_top_predictions_are_sorted_and_truncated():
    probs = np.array([0.1, 0.7, 0.2])
    result = top_predictions(probs, ["a", "b", "c"], top_k=2)
    assert list(result) == ["b", "c"]
    assert result["b"] == pytest.approx(0.7)
