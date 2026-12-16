import pytest

from plantdisease.data import build_dataframe, stratified_split

SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
CLASSES = {"A": "a", "B": "b"}


@pytest.fixture
def fake_dataset(tmp_path):
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        for i in range(100):
            (tmp_path / folder / f"{i}.jpg").touch()
    return tmp_path


def test_build_dataframe_indexes_images(fake_dataset):
    df = build_dataframe(fake_dataset, CLASSES)
    assert len(df) == 200
    assert set(df["label_id"]) == {0, 1}


def test_build_dataframe_raises_on_missing_folder(fake_dataset):
    with pytest.raises(FileNotFoundError):
        build_dataframe(fake_dataset, {"A": "a", "Z": "missing"})


def test_split_is_stratified_and_disjoint(fake_dataset):
    df = build_dataframe(fake_dataset, CLASSES)
    out = stratified_split(df, SPLIT, seed=42)
    counts = out.groupby(["label_id", "split"]).size().unstack()
    assert counts["train"].between(69, 71).all()
    assert counts["val"].between(14, 16).all()
    assert counts["test"].between(14, 16).all()
    assert out["path"].is_unique
    assert len(out) == len(df)


def test_split_is_reproducible(fake_dataset):
    df = build_dataframe(fake_dataset, CLASSES)
    a = stratified_split(df, SPLIT, seed=42)
    b = stratified_split(df, SPLIT, seed=42)
    assert a["split"].tolist() == b["split"].tolist()


def test_class_weights_favor_rare_classes():
    import numpy as np

    from plantdisease.data import class_weights

    labels = np.array([0] * 90 + [1] * 10)
    weights = class_weights(labels, num_classes=2)
    assert weights[1] > weights[0]
    assert abs(weights[0] - 100 / (2 * 90)) < 1e-9
    assert abs(weights[1] - 5.0) < 1e-9


def test_class_weights_handle_absent_class():
    import numpy as np

    from plantdisease.data import class_weights

    weights = class_weights(np.array([0, 0, 1, 1]), num_classes=3)
    assert len(weights) == 3
