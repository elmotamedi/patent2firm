"""
Analyze low-performing (underperforming) SIC classes.

For each underperforming class listed in the s1 mapping, this script reports:
- the class metadata from the mapping (f1_score, sic_codes, cpc_codes, ...)
- the number of REAL training samples that belong to that class, counted
  from the training parquet.

This makes it easy to decide an augmentation strategy: classes that are both
weak (low F1) and small (few train samples) are the augmentation targets.

Input:
- Underperforming mapping:
  underperforming_sic_cpc_mapping.json
- Training dataset:
  train_dataset.parquet

Output:
- CSV report: low_performing_classes_analysis.csv
"""

import json
import os
from typing import Dict, List

import pandas as pd
import numpy as np


# Configuration
UNDERPERFORMING_JSON = "outputs/1_targets/underperforming_sic_cpc_mapping.json"
TRAIN_PATH = "data/classification_data/train_dataset.parquet"
OUTPUT_CSV = "outputs/3_analysis/low_performing_classes_analysis.csv"


def normalize_label(sic_label_col) -> str:
    """Extract normalized SIC label from a train-row column.

    The train `sic_label` column holds a numpy array / list (multi-label
    format); we take the first element, lowercased and stripped, to match the
    `sic_label_normalized` field used in the s1 mapping.
    """
    if isinstance(sic_label_col, (list, np.ndarray)):
        return str(sic_label_col[0]).lower().strip() if len(sic_label_col) > 0 else ""
    return str(sic_label_col).lower().strip()


def load_underperforming(path: str) -> List[Dict]:
    """Load the underperforming classes list from the s1 mapping JSON."""
    print(f"Loading underperforming mapping from: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    classes = data.get("classes", [])
    print(f"  Loaded {len(classes)} underperforming classes")
    return classes


def count_train_per_label(train_path: str) -> Dict[str, int]:
    """Count training rows grouped by normalized SIC label."""
    print(f"Loading training data from: {train_path}")
    df = pd.read_parquet(train_path, columns=["sic_label"])
    print(f"  Loaded {len(df)} training rows")

    counts: Dict[str, int] = {}
    for value in df["sic_label"]:
        label = normalize_label(value)
        counts[label] = counts.get(label, 0) + 1
    print(f"  Found {len(counts)} unique training labels")
    return counts


def main():
    print("=" * 70)
    print("Analyze Low-Performing SIC Classes")
    print("=" * 70)

    classes = load_underperforming(UNDERPERFORMING_JSON)
    train_counts = count_train_per_label(TRAIN_PATH)

    rows = []
    for cls in classes:
        normalized = cls.get("sic_label_normalized", "")
        train_count = train_counts.get(normalized, 0)
        rows.append({
            "sic_label": cls.get("sic_label", ""),
            "sic_label_normalized": normalized,
            "f1_score": cls.get("f1_score"),
            "sic_codes": ", ".join(cls.get("sic_codes", []) or []),
            "sic_code_original": cls.get("sic_code_original", ""),
            "cpc_codes": ", ".join(cls.get("cpc_codes", []) or []),
            "is_division_expanded": cls.get("is_division_expanded", False),
            "train_sample_count": train_count,
        })

    report = pd.DataFrame(rows).sort_values(
        ["f1_score", "train_sample_count"], ascending=[True, True]
    ).reset_index(drop=True)

    # Save the report
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    report.to_csv(OUTPUT_CSV, index=False)

    # Console summary
    print("\n" + "=" * 70)
    print("LOW-PERFORMING CLASSES (sorted by F1, then train size)")
    print("=" * 70)
    for _, r in report.iterrows():
        label = r["sic_label"]
        label = label if len(label) <= 55 else label[:52] + "..."
        print(f"  F1={r['f1_score']:.4f} | train={r['train_sample_count']:>6} | {label}")

    matched = int((report["train_sample_count"] > 0).sum())
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Underperforming classes:        {len(report)}")
    print(f"Matched to train data:          {matched}")
    print(f"Not found in train data:        {len(report) - matched}")
    print(f"Total train samples in classes: {int(report['train_sample_count'].sum())}")
    if len(report):
        print(f"Train count  min / median / max:"
              f" {int(report['train_sample_count'].min())}"
              f" / {int(report['train_sample_count'].median())}"
              f" / {int(report['train_sample_count'].max())}")
    print(f"\nReport saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
