import numpy as np
import pytest

from plantdisease.field_data import (
    build_field_dataframe,
    crop_of,
    group_accuracy,
    is_healthy,
    unmapped_classes,
)

CLASSES = ["Tomato_Late_blight", "Tomato_healthy", "Potato_healthy"]
MAPPING = {
    "Tomato_Late_blight": ["Tomato leaf late blight"],
    "Tomato_healthy": ["Tomato leaf"],
    "Potato_healthy": [],
}


def _write(path, content: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def test_build_field_dataframe_uses_all_subsets_and_drops_duplicates(tmp_path):
    _write(tmp_path / "train" / "Tomato leaf late blight" / "a.jpg", b"a")
    _write(tmp_path / "test" / "Tomato leaf late blight" / "b.JPG", b"b")
    _write(tmp_path / "test" / "Tomato leaf late blight" / "dup.jpg", b"a")
    _write(tmp_path / "train" / "Tomato leaf" / "c.png", b"c")
    _write(tmp_path / "train" / "Tomato leaf" / "notes.txt", b"x")
    _write(tmp_path / "train" / "Apple leaf" / "d.jpg", b"d")

    df = build_field_dataframe(tmp_path, MAPPING, CLASSES)

    assert len(df) == 3
    assert set(df["subset"]) == {"train", "test"}
    assert df.groupby("label_name").size().to_dict() == {
        "Tomato_Late_blight": 2,
        "Tomato_healthy": 1,
    }
    assert (df["label_id"] == df["label_name"].map(CLASSES.index)).all()


def test_build_field_dataframe_without_subset_folders(tmp_path):
    _write(tmp_path / "Tomato leaf" / "c.jpg", b"c")
    df = build_field_dataframe(tmp_path, MAPPING, CLASSES)
    assert df["subset"].tolist() == ["all"]


def test_build_field_dataframe_rejects_unknown_class(tmp_path):
    with pytest.raises(ValueError):
        build_field_dataframe(tmp_path, {"Apple_scab": ["Apple Scab Leaf"]}, CLASSES)


def test_unmapped_classes():
    assert unmapped_classes(MAPPING, CLASSES) == ["Potato_healthy"]


def test_group_accuracy_by_crop_and_health():
    names = ["Tomato_Late_blight", "Tomato_healthy", "Potato_Late_blight"]
    y_true = np.array([0, 1, 2])
    y_pred = np.array([1, 1, 0])
    assert crop_of("Pepper_Bacterial_spot") == "Pepper"
    assert is_healthy("Tomato_healthy") and not is_healthy("Tomato_Late_blight")
    assert group_accuracy(y_true, y_pred, names, crop_of) == pytest.approx(2 / 3)
    assert group_accuracy(y_true, y_pred, names, is_healthy) == pytest.approx(2 / 3)
