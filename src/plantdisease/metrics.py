"""Evaluation helpers (no TensorFlow dependency)."""
import numpy as np


def top_confusions(
    cm: np.ndarray, class_names: list[str], k: int = 10
) -> list[tuple[str, str, int]]:
    """Return the k largest off-diagonal entries as (true, predicted, count)."""
    off_diagonal = cm.copy()
    np.fill_diagonal(off_diagonal, 0)
    order = np.argsort(off_diagonal, axis=None)[::-1][:k]

    result = []
    for flat_index in order:
        i, j = np.unravel_index(flat_index, off_diagonal.shape)
        if off_diagonal[i, j] == 0:
            break
        result.append((class_names[i], class_names[j], int(off_diagonal[i, j])))
    return result
