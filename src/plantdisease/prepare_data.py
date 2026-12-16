"""Index the dataset, create the stratified split and save it to CSV.

Usage: python -m plantdisease.prepare_data
"""
from pathlib import Path

from plantdisease.config import load_config
from plantdisease.data import build_dataframe, stratified_split


def main() -> None:
    cfg = load_config()
    data_cfg = cfg["data"]

    df = build_dataframe(Path(data_cfg["raw_dir"]), data_cfg["classes"])
    df = stratified_split(df, data_cfg["split"], cfg["seed"])

    out_path = Path(data_cfg["splits_csv"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"{len(df)} images, {df['label_id'].nunique()} classes -> {out_path}")
    print(df.groupby(["label_name", "split"]).size().unstack())


if __name__ == "__main__":
    main()
