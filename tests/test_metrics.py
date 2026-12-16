import numpy as np

from plantdisease.metrics import top_confusions


def test_top_confusions_ranks_off_diagonal_errors():
    cm = np.array([[50, 5, 0],
                   [2, 40, 9],
                   [0, 1, 30]])
    result = top_confusions(cm, ["a", "b", "c"], k=2)
    assert result == [("b", "c", 9), ("a", "b", 5)]


def test_top_confusions_stops_when_no_errors():
    cm = np.diag([10, 10])
    assert top_confusions(cm, ["a", "b"]) == []
