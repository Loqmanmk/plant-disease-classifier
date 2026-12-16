"""Configuration loading utilities."""
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path("configs/config.yaml")


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load the YAML configuration file and validate the data split."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    split = cfg["data"]["split"]
    if abs(sum(split.values()) - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1.0, got {sum(split.values())}")
    return cfg
