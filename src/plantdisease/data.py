"""Dataset indexing and stratified splitting (no TensorFlow dependency)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def build_dataframe(raw_dir: Path, classes: dict[str, str]) -> pd.DataFrame:
    """Index the images of the selected classes.

    Args:
        raw_dir: directory containing one sub-folder per class.
        classes: mapping {label_name: folder_name}; its order defines label ids.

    Returns:
        DataFrame with columns: path, label_name, label_id.
    """
    raw_dir = Path(raw_dir)
    missing = [f for f in classes.values() if not (raw_dir / f).is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing class folders in {raw_dir}: {missing}")

    rows = []
    for label_id, (label_name, folder) in enumerate(classes.items()):
        for path in sorted((raw_dir / folder).iterdir()):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append(
                    {"path": str(path), "label_name": label_name, "label_id": label_id}
                )
    return pd.DataFrame(rows)


def stratified_split(df: pd.DataFrame, split: dict[str, float], seed: int) -> pd.DataFrame:
    """Return a copy of df with a 'split' column (train / val / test).

    The split is stratified by label so every class keeps the same proportions
    in each part.
    """
    holdout = split["val"] + split["test"]
    train_df, holdout_df = train_test_split(
        df, test_size=holdout, stratify=df["label_id"], random_state=seed
    )
    val_df, test_df = train_test_split(
        holdout_df,
        test_size=split["test"] / holdout,
        stratify=holdout_df["label_id"],
        random_state=seed,
    )
    out = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="val"),
            test_df.assign(split="test"),
        ]
    )
    return out.sort_index()


def class_weights(labels: np.ndarray, num_classes: int) -> dict[int, float]:
    """Inverse-frequency class weights: total / (num_classes * class_count).

    A class absent from `labels` is treated as having one sample, which avoids
    a division by zero.
    """
    counts = np.bincount(labels, minlength=num_classes)
    weights = len(labels) / (num_classes * np.maximum(counts, 1))
    return {i: float(w) for i, w in enumerate(weights)}
