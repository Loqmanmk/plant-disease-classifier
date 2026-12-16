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
- `notebooks/`: exploration

## Data

1. Download PlantVillage (Kaggle, `emmarex/plantdisease`, 15 classes).
2. Extract the class folders into `data/raw/`.
3. Generate the stratified 70/15/15 split:

```bash
python -m plantdisease.prepare_data
```

The split is saved to `data/splits.csv` (seed fixed in `configs/config.yaml`).
