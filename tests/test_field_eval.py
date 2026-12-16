import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from plantdisease.field_eval import summarize, top_k_accuracy, tta_views, write_report_fr

NAMES = ["Tomato_Late_blight", "Tomato_healthy", "Potato_healthy"]


def test_tta_views_keep_shape():
    images = tf.random.uniform((2, 32, 32, 3), 0, 255)
    views = tta_views(images)
    assert len(views) == 3
    assert all(tuple(v.shape) == (2, 32, 32, 3) for v in views)


def test_top_k_accuracy():
    probs = np.array([[0.6, 0.3, 0.1], [0.5, 0.4, 0.1]])
    assert top_k_accuracy(np.array([1, 2]), probs, 1) == 0.0
    assert top_k_accuracy(np.array([1, 2]), probs, 2) == 0.5


def test_summarize_counts_predictions_into_classes_without_field_images():
    probs = np.array([[0.9, 0.1, 0.0], [0.05, 0.05, 0.9], [0.2, 0.7, 0.1]])
    y_true = np.array([0, 1, 1])
    summary = summarize(y_true, probs, NAMES, present=[0, 1])
    assert summary["accuracy"] == pytest.approx(2 / 3)
    assert summary["share_predicted_as_class_without_field_images"] == pytest.approx(1 / 3)
    assert summary["share_wrong_with_confidence_over_90"] == 0.0
    assert summary["crop_accuracy"] == pytest.approx(2 / 3)


def test_write_report_fr(tmp_path):
    summary = summarize(np.array([0, 1]), np.array([[0.9, 0.1, 0], [0.8, 0.2, 0]]), NAMES, [0, 1])
    report = {"Tomato_Late_blight": {"recall": 1.0}, "Tomato_healthy": {"recall": 0.0}}
    counts = pd.Series({"Tomato_Late_blight": 1, "Tomato_healthy": 1})
    path = tmp_path / "RESULTS.md"
    write_report_fr(path, summary, report, counts, ["Potato_healthy"],
                    [("Tomato_healthy", "Tomato_Late_blight", 1)], None, tta=False)
    text = path.read_text(encoding="utf-8")
    assert "50,0%" in text
    assert "Potato_healthy" in text
    assert text.index("Tomato_healthy | 1") < text.index("Tomato_Late_blight | 1")
