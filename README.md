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
