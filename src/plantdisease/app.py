"""Gradio demo: upload a leaf photo and get the predicted disease.

Usage: python -m plantdisease.app [--share]
"""
import argparse
from pathlib import Path

import gradio as gr

from plantdisease.config import load_config
from plantdisease.predict import Predictor

TITLE = "Plant Disease Classifier"
DESCRIPTION = (
    "Upload a photo of a tomato, potato or pepper leaf. The model (EfficientNetB2, "
    "trained on PlantVillage) returns the 3 most likely diagnoses. It was trained on "
    "lab images with plain backgrounds, so results on field photos may be less reliable."
)


def build_app(predictor: Predictor) -> gr.Interface:
    def classify(image):
        if image is None:
            return {}
        return predictor.predict(image, top_k=3)

    return gr.Interface(
        fn=classify,
        inputs=gr.Image(type="pil", label="Leaf photo"),
        outputs=gr.Label(num_top_classes=3, label="Prediction"),
        title=TITLE,
        description=DESCRIPTION,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="create a public link")
    args = parser.parse_args()

    models_dir = Path(load_config()["artifacts"]["models_dir"])
    predictor = Predictor(
        models_dir / "plant_disease.tflite", models_dir / "class_names.json"
    )
    build_app(predictor).launch(share=args.share)


if __name__ == "__main__":
    main()
