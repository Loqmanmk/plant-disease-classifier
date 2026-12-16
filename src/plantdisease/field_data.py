"""Index an in-the-field dataset (e.g. PlantDoc) against the model's classes.

No TensorFlow dependency, so it can be unit-tested quickly.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from plantdisease.data import IMAGE_EXTENSIONS


def _file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def build_field_dataframe(
    data_dir: Path,
    mapping: dict[str, list[str]],
    class_names: list[str],
    subsets: tuple[str, ...] = ("train", "test"),
) -> pd.DataFrame:
    """Index the field images whose folder maps to one of the model's classes.

    The model was never trained on the field dataset, so its own train/test
    split does not matter: every subset is used as evaluation data. Exact
    duplicate files (same bytes) are kept once.

    Args:
        data_dir: dataset root, containing one folder per subset (or the
            class folders directly if no subset folder exists).
        mapping: {model_class: [field_folder, ...]}; an empty list means the
            class has no field images.
        class_names: model classes in label-id order.
        subsets: sub-folders to scan.

    Returns:
        DataFrame with columns: path, source_folder, subset, label_name, label_id.
    """
    data_dir = Path(data_dir)
    unknown = set(mapping) - set(class_names)
    if unknown:
        raise ValueError(f"Mapping uses classes the model does not know: {sorted(unknown)}")

    roots = [(s, data_dir / s) for s in subsets if (data_dir / s).is_dir()]
    if not roots:
        roots = [("all", data_dir)]

    rows, seen = [], set()
    for label_name, folders in mapping.items():
        label_id = class_names.index(label_name)
        for folder in folders:
            for subset, root in roots:
                class_dir = root / folder
                if not class_dir.is_dir():
                    continue
                for path in sorted(class_dir.iterdir()):
                    if path.suffix.lower() not in IMAGE_EXTENSIONS:
                        continue
                    digest = _file_md5(path)
                    if digest in seen:
                        continue
                    seen.add(digest)
                    rows.append(
                        {
                            "path": str(path),
                            "source_folder": folder,
                            "subset": subset,
                            "label_name": label_name,
                            "label_id": label_id,
                        }
                    )
    columns = ["path", "source_folder", "subset", "label_name", "label_id"]
    return pd.DataFrame(rows, columns=columns)


def unmapped_classes(mapping: dict[str, list[str]], class_names: list[str]) -> list[str]:
    """Model classes with no field folder in the mapping."""
    return [name for name in class_names if not mapping.get(name)]


def crop_of(class_name: str) -> str:
    """Crop (species) part of a class name: 'Tomato_Late_blight' -> 'Tomato'."""
    return class_name.split("_", 1)[0]


def is_healthy(class_name: str) -> bool:
    return class_name.endswith("_healthy")


def group_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], key
) -> float:
    """Accuracy after mapping each class name through `key` (e.g. crop_of).

    Tells whether the model at least gets the coarse answer right, such as the
    crop or healthy-vs-diseased, even when the exact disease is wrong.
    """
    true_groups = np.array([key(class_names[i]) for i in y_true])
    pred_groups = np.array([key(class_names[i]) for i in y_pred])
    return float(np.mean(true_groups == pred_groups)) if len(y_true) else float("nan")
