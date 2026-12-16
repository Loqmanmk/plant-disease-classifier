# Plant Disease Classifier

Classify 15 plant diseases (tomato, potato, pepper) from a leaf photo,
using EfficientNetB2 transfer learning on the PlantVillage dataset.

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate   # Git Bash on Windows
pip install -r requirements.txt
pytest -q
```

## Structure

- `src/plantdisease/`: source code
- `configs/`: configuration files
- `tests/`: unit tests
- `notebooks/`: Colab notebooks (field evaluation)

## Data

1. Download PlantVillage (Kaggle, `emmarex/plantdisease`, 15 classes).
2. Extract the class folders into `data/raw/`.
3. Generate the stratified 70/15/15 split:

```bash
python -m plantdisease.prepare_data
```

The split is saved to `data/splits.csv` (seed fixed in `configs/config.yaml`).

## Training

```bash
python -m plantdisease.train --smoke   # quick pipeline check (CPU is fine)
python -m plantdisease.train           # full training (GPU recommended)
```

Stage 1 trains the head with the EfficientNetB2 base frozen; stage 2 fine-tunes
the top layers (BatchNorm kept frozen) with a lower learning rate. Class weights
are computed from the training split. Artifacts go to `models/` and `outputs/`.

## Evaluation

```bash
python -m plantdisease.evaluate   # metrics, confusion matrix, misclassified list
python -m plantdisease.gradcam    # Grad-CAM (add --errors for wrong predictions)
```

Results on the held-out test split are in [`docs/results/`](docs/results/):
per-class report, normalized confusion matrix and Grad-CAM examples.

![Confusion matrix](docs/results/confusion_matrix.png)
![Grad-CAM](docs/results/gradcam_grid.png)
![Grad-CAM errors](docs/results/gradcam_errors.png)

### Limitations

- PlantVillage contains near-duplicate images of the same leaf, so a random
  split can overestimate real-world accuracy.
- Images were taken on uniform lab backgrounds; performance on field photos
  is expected to be lower.

### Field photos (PlantDoc)

PlantVillage accuracy does not tell how the model does in the field. The
`field_eval` module tests it on [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset)
(real photos, CC BY 4.0; 13 of the 15 classes, 1,092 unique images):

```bash
git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset data/plantdoc
python -m plantdisease.field_eval --out docs/results/field          # add --tta for test-time augmentation
```

Or run `notebooks/field_eval_colab.ipynb` in Colab. Class mapping, failure
analysis and ranked improvements (in French): [`docs/field_evaluation.md`](docs/field_evaluation.md).

## Deployment

```bash
python -m plantdisease.export    # Keras -> TFLite (quantized) + parity check
python -m plantdisease.app       # Gradio demo on http://127.0.0.1:7860
```

The exported `models/plant_disease.tflite` is an inference-only model
(no augmentation layers) with dynamic-range quantization. `export` checks that
its predictions agree with the Keras model on test images before you ship it.
