import json
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_DIR = "data/classification_data/splits"
OUTPUT_DIR = "data/classification_data/splits_clean"
TRAIN_OUTPUT = "data/classification_data/train_dataset.parquet"
MIN_TEST_TO_KEEP = 5
SPLITS = ("train", "val", "test")


def normalize_label(value) -> str:
    if isinstance(value, (list, np.ndarray)):
        return str(value[0]).lower().strip() if len(value) > 0 else ""
    return str(value).lower().strip()


def label_series(df: pd.DataFrame) -> pd.Series:
    return df["sic_label"].map(normalize_label)


def main():
    print("=" * 72)
    print(f"Remove classes with fewer than {MIN_TEST_TO_KEEP} test instances")
    print("=" * 72)

    frames = {s: pd.read_parquet(f"{INPUT_DIR}/{s}/{s}_dataset.parquet") for s in SPLITS}
    # classes with fewer than 5 test instances
    test_counts = label_series(frames["test"]).value_counts()
    all_labels = set().union(*(set(label_series(df)) for df in frames.values()))
    remove = {label for label in all_labels if test_counts.get(label, 0) < MIN_TEST_TO_KEEP}

    # drop them from every split
    sizes = {}
    for s, df in frames.items():
        keep = df[~label_series(df).isin(remove)]
        out = Path(f"{OUTPUT_DIR}/{s}/{s}_dataset.parquet")
        out.parent.mkdir(parents=True, exist_ok=True)
        keep.to_parquet(out)
        if s == "train":
            # input of steps 1-4
            keep.to_parquet(TRAIN_OUTPUT)
        sizes[s] = label_series(keep).value_counts()
        print(f"  {s:<5} {len(df):>7} -> {len(keep):>7} rows")

    with open(f"{OUTPUT_DIR}/removed_classes.json", "w", encoding="utf-8") as f:
        json.dump({"min_test_to_keep": MIN_TEST_TO_KEEP, "removed": sorted(remove),
                   "removed_test_counts": {label: int(test_counts.get(label, 0)) for label in sorted(remove)}},
                  f, indent=2)

    train = sizes["train"]
    small = train[train < 1000]
    print(f"\nClasses removed: {len(remove)}, kept: {len(train)}")
    print(f"Small classes (fewer than 1,000 training rows): {len(small)}, large: {len(train) - len(small)}")
    print(f"Share of companies in small classes: {small.sum() / train.sum():.3f}")
    print(f"Cleaned splits: {OUTPUT_DIR}; training set for steps 1-4: {TRAIN_OUTPUT}")


if __name__ == "__main__":
    main()
