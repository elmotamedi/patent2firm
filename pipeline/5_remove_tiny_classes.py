"""
Remove tiny classes (test_count < MIN_TEST_TO_KEEP) from every split.

Background
----------
A handful of SIC classes have so few test samples that their per-class F1 is
not statistically measurable (a class with 1 test row gets F1 = 0 or 1 by
chance). Those classes also do not benefit from augmentation. Removing them
from all splits leaves a clean K-class task where BOTH macro F1 and micro F1
are meaningful and comparable across baseline and augmented runs.

The criterion is applied on the TEST split (the file that determines whether
a class is measurable). The same set of classes is then removed from train,
val and test -- including the synthetic-augmented train file, so synthetic
rows generated for those classes are dropped automatically.

Inputs (originals, NOT modified)
- data/fromPC/splits/test/test_dataset.parquet            (used to count)
- data/fromPC/splits/val/val_dataset.parquet
- data/fromPC/splits/train/train_dataset.parquet
- data/fromPC/splits/train/train_dataset_enriched_synthetic_v3_250.parquet

Outputs (data/fromPC/splits_clean/, mirroring the input layout)
- splits_clean/test/test_dataset.parquet
- splits_clean/val/val_dataset.parquet
- splits_clean/train/train_dataset.parquet
- splits_clean/train/train_dataset_enriched_synthetic_v3_250.parquet
- splits_clean/removed_classes.json     (record of what was removed + counts)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
INPUT_DIR = "data/classification_data/splits"
OUTPUT_DIR = "outputs/5_clean"

TEST_PATH = f"{INPUT_DIR}/test/test_dataset.parquet"
VAL_PATH = f"{INPUT_DIR}/val/val_dataset.parquet"
TRAIN_PATH = f"{INPUT_DIR}/train/train_dataset.parquet"
TRAIN_AUG_PATH = (
    f"{INPUT_DIR}/train/train_dataset_enriched_synthetic_v3_250.parquet")

# A class is kept only if it has at least this many rows in TEST.
# Equivalently: a class is removed if test_count < MIN_TEST_TO_KEEP.
MIN_TEST_TO_KEEP = 5


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def normalize_label(value) -> str:
    """Extract the normalized SIC label from a row's sic_label cell.

    The training parquet stores sic_label as a numpy array (multi-label
    format); take the first element, lowercased and stripped.
    """
    if isinstance(value, (list, np.ndarray)):
        return str(value[0]).lower().strip() if len(value) > 0 else ""
    return str(value).lower().strip()


def label_series(df: pd.DataFrame) -> pd.Series:
    """Vectorised normalize over a parquet's sic_label column."""
    return df["sic_label"].map(normalize_label)


def count_per_class(df: pd.DataFrame) -> dict:
    """Count rows grouped by normalized SIC label."""
    return label_series(df).value_counts().to_dict()


def filter_parquet(input_path: str, output_path: str,
                   remove: set) -> tuple:
    """Drop rows whose normalized label is in `remove`, write the result.

    Returns (rows_in, rows_out, rows_removed).
    """
    df = pd.read_parquet(input_path)
    keep_mask = ~label_series(df).isin(remove)
    out = df[keep_mask].copy()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)
    return len(df), len(out), len(df) - len(out)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    print("=" * 72)
    print(f"s6: remove classes with test_count < {MIN_TEST_TO_KEEP}")
    print("=" * 72)

    # 1. Identify the classes-to-remove from the TEST set.
    print(f"\nReading test set: {TEST_PATH}")
    test_df = pd.read_parquet(TEST_PATH)
    print(f"  test rows: {len(test_df)}")
    test_counts = count_per_class(test_df)

    remove = {label for label, c in test_counts.items()
              if c < MIN_TEST_TO_KEEP}
    keep = {label for label, c in test_counts.items()
            if c >= MIN_TEST_TO_KEEP}
    print(f"\nClasses with test_count < {MIN_TEST_TO_KEEP}: {len(remove)} "
          f"(will be removed everywhere)")
    print(f"Classes kept:                                {len(keep)}")

    # 2. Pre-read the other splits so we can report the footprint per class.
    print(f"\nReading train (baseline):    {TRAIN_PATH}")
    train_df = pd.read_parquet(TRAIN_PATH)
    print(f"  rows: {len(train_df)}")
    print(f"Reading train (augmented):   {TRAIN_AUG_PATH}")
    train_aug_df = pd.read_parquet(TRAIN_AUG_PATH)
    print(f"  rows: {len(train_aug_df)}")
    print(f"Reading val:                 {VAL_PATH}")
    val_df = pd.read_parquet(VAL_PATH)
    print(f"  rows: {len(val_df)}")

    train_counts = count_per_class(train_df)
    val_counts = count_per_class(val_df)
    train_aug_counts = count_per_class(train_aug_df)

    # 3. Print the table of classes being removed, with their footprint.
    print("\n" + "-" * 76)
    print(f"  {'label (truncated)':<48} {'train':>5} {'val':>3} "
          f"{'test':>4} {'aug':>5}")
    print("-" * 76)
    removed_info = []
    for label in sorted(remove, key=lambda k: test_counts[k]):
        t = train_counts.get(label, 0)
        v = val_counts.get(label, 0)
        te = test_counts.get(label, 0)
        a = train_aug_counts.get(label, 0)
        removed_info.append({
            "sic_label": label,
            "train": t, "val": v, "test": te, "train_aug": a,
            "synthetic_in_train_aug": a - t,
        })
        short = label if len(label) <= 48 else label[:45] + "..."
        print(f"  {short:<48} {t:>5} {v:>3} {te:>4} {a:>5}")
    print("-" * 76)

    # 4. Filter and write each parquet.
    print("\nFiltering and writing to splits_clean ...")
    files = [
        (TEST_PATH, f"{OUTPUT_DIR}/test/test_dataset.parquet",
         "test"),
        (VAL_PATH, f"{OUTPUT_DIR}/val/val_dataset.parquet",
         "val"),
        (TRAIN_PATH, f"{OUTPUT_DIR}/train/train_dataset.parquet",
         "train (baseline)"),
        (TRAIN_AUG_PATH,
         f"{OUTPUT_DIR}/train/train_dataset_enriched_synthetic_v3_250.parquet",
         "train (augmented)"),
    ]
    summary = []
    for src, dst, tag in files:
        rin, rout, rdrop = filter_parquet(src, dst, remove)
        summary.append({"file": tag, "rows_in": rin, "rows_out": rout,
                        "rows_removed": rdrop})
        print(f"  [{tag:>18}] {rin:>7} -> {rout:>7}  (removed {rdrop})")

    # 5. Sanity check: removed classes must not appear in any output file.
    print("\nSanity check: removed classes should not appear in any output...")
    ok = True
    for _, dst, tag in files:
        df = pd.read_parquet(dst)
        labels = set(label_series(df).unique())
        leak = labels & remove
        if leak:
            ok = False
            print(f"  [{tag}] LEAK: {leak}")
        else:
            print(f"  [{tag}] clean")
    if not ok:
        print("\n[ERROR] One or more output files still contain removed classes.")

    # 6. Save the removed-class report (machine-readable).
    report = {
        "min_test_to_keep": MIN_TEST_TO_KEEP,
        "rule": f"removed if test_count < {MIN_TEST_TO_KEEP}",
        "n_classes_removed": len(remove),
        "n_classes_kept": len(keep),
        "removed_classes": removed_info,
        "file_summary": summary,
    }
    report_path = f"{OUTPUT_DIR}/removed_classes.json"
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "-" * 72)
    print(f"Done. Cleaned splits in: {OUTPUT_DIR}")
    print(f"Report:                  {report_path}")
    print("Next step: retrain BOTH baseline and augmented models on the "
          "cleaned splits\n           (same seed / hyperparams) to keep "
          "the comparison fair.")


if __name__ == "__main__":
    main()
