"""
Merge synthetic company data with training dataset.

This script takes the generated synthetic company descriptions and adds them
to the training dataset.

- every low-performing class with fewer than REAL_CUTOFF real
  training samples receives a fixed FLAT_ADD synthetic rows. Classes at/above
  REAL_CUTOFF receive nothing.
  Rationale: the genuinely large weak classes are confusion-limited, not
  scarcity-limited, so augmenting them does not help; the cutoff excludes them
  while every smaller weak class gets an equal, measurable augmentation dose.

- The training parquet has no `id` column; its unique identifier is `cid`.
- Synthetic rows are aligned to the real training schema:
  ['cid', 'text', 'sic4', 'n_pages', 'sic_label', 'sic_code', 'word_count'].

Input:
- Training dataset: train_dataset.parquet
- Synthetic data:   synthetic_companies.csv
- Underperforming classes: underperforming_sic_cpc_mapping.json

Output:
- Enriched training dataset:
  train_dataset_enriched_synthetic_flat250.parquet
- Updated analysis CSV (per-class synthetic counts + cid ranges):
  low_performing_classes_analysis.csv
"""

import json
import os

import pandas as pd
import numpy as np
from pathlib import Path


# Configuration
TRAIN_PATH = "data/classification_data/train_dataset.parquet"
SYNTHETIC_PATH = "outputs/2_synthetic/synthetic_companies.csv"
UNDERPERFORMING_JSON = "outputs/1_targets/underperforming_sic_cpc_mapping.json"
ANALYSIS_CSV = "outputs/3_analysis/low_performing_classes_analysis.csv"
OUTPUT_PATH = "outputs/4_train/train_dataset_enriched.parquet"

# Flat-add strategy: every low-performing class with fewer than REAL_CUTOFF real
# training samples receives FLAT_ADD synthetic rows. Larger classes get nothing.
REAL_CUTOFF = 1000   # classes with real_count >= this are NOT augmented
FLAT_ADD = 250       # synthetic rows added to each eligible class


def normalize_label(sic_label_col) -> str:
    """Reduce a SIC label to a normalized key for matching.

    The train `sic_label` column holds a numpy array / list (multi-label
    format); the synthetic CSV and the underperforming JSON hold plain
    strings. All are reduced to the first element, lowercased and stripped.
    """
    if isinstance(sic_label_col, (list, np.ndarray)):
        return str(sic_label_col[0]).lower().strip() if len(sic_label_col) > 0 else ""
    return str(sic_label_col).lower().strip()


def load_train_data(path: str) -> pd.DataFrame:
    """Load the original training dataset."""
    print(f"Loading training data from: {path}")
    df = pd.read_parquet(path)
    print(f"  Loaded {len(df)} rows")
    print(f"  Columns: {df.columns.tolist()}")
    return df


def load_synthetic_data(path: str) -> pd.DataFrame:
    """Load the synthetic company data."""
    print(f"Loading synthetic data from: {path}")
    df = pd.read_csv(path)
    print(f"  Loaded {len(df)} rows")
    print(f"  Columns: {df.columns.tolist()}")
    return df


def load_underperforming_classes(path: str) -> list:
    """Load the list of underperforming (low-performing) classes."""
    print(f"Loading underperforming classes from: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    classes = data.get("classes", [])
    print(f"  Loaded {len(classes)} underperforming classes")
    return classes


def plan_flat_add(underperforming: list, train_df: pd.DataFrame,
                  synthetic_df: pd.DataFrame, real_cutoff: int, flat_add: int):
    """Decide how many synthetic rows each low-performing class receives.

    A class is eligible if real_count < real_cutoff; an eligible class gets
    up to `flat_add` synthetic rows (fewer only if not enough were generated).

    Returns:
      selected_df : the synthetic rows chosen for merging
      plan        : list of per-class dicts
                    (real, eligible, needed, available, take, shortfall)
    """
    # Real train count per normalized label
    real_counts = {}
    for value in train_df["sic_label"]:
        key = normalize_label(value)
        real_counts[key] = real_counts.get(key, 0) + 1

    # Index synthetic rows by normalized label
    synthetic_df = synthetic_df.copy()
    synthetic_df["_label_key"] = synthetic_df["sic_label"].map(normalize_label)
    synthetic_groups = {k: g for k, g in synthetic_df.groupby("_label_key")}

    plan = []
    selected_parts = []
    for cls in underperforming:
        label = cls.get("sic_label", "")
        key = cls.get("sic_label_normalized") or normalize_label(label)
        real = real_counts.get(key, 0)

        eligible = real < real_cutoff
        needed = flat_add if eligible else 0

        group = synthetic_groups.get(key)
        available = len(group) if group is not None else 0
        take = min(needed, available)
        shortfall = needed - take

        if take > 0:
            selected_parts.append(group.head(take))

        plan.append({
            "sic_label": label,
            "key": key,
            "real": real,
            "eligible": eligible,
            "needed": needed,
            "available": available,
            "take": take,
            "shortfall": shortfall,
            "cid_start": None,   # filled in once cid numbering is known
            "cid_end": None,
        })

    if selected_parts:
        selected_df = pd.concat(selected_parts, ignore_index=True).drop(columns="_label_key")
    else:
        selected_df = synthetic_df.iloc[0:0].drop(columns="_label_key")

    return selected_df, plan


def convert_synthetic_to_train_format(synthetic_df: pd.DataFrame, start_id: int) -> pd.DataFrame:
    """
    Convert synthetic data to match the training data format.

    Training schema:
    - cid: str          (unique identifier)
    - text: str         (company description)
    - sic4: str         (empty for synthetic data)
    - n_pages: int      (1 for synthetic data)
    - sic_label: numpy array of labels
    - sic_code: numpy array of codes
    - word_count: int   (computed from text)
    """
    converted_rows = []

    for idx, row in synthetic_df.reset_index(drop=True).iterrows():
        new_id = start_id + idx
        description = str(row['company_description'])

        sic_code_array = np.array([str(row['sic_code'])])
        sic_label_array = np.array([row['sic_label']])

        converted_rows.append({
            'cid': str(new_id),
            'text': description,
            'sic4': '',
            'n_pages': 1,
            'sic_label': sic_label_array,
            'sic_code': sic_code_array,
            'word_count': len(description.split()),
        })

    return pd.DataFrame(converted_rows)


def print_plan(plan: list, real_cutoff: int, flat_add: int):
    """Print the per-class flat-add plan and the shortfall report."""
    eligible = [p for p in plan if p["eligible"]]
    excluded = [p for p in plan if not p["eligible"]]
    shortfalls = [p for p in plan if p["shortfall"] > 0]

    print("\n" + "=" * 70)
    print(f"FLAT-ADD PLAN (add {flat_add} synthetic to classes with real < {real_cutoff})")
    print("=" * 70)
    for p in sorted(eligible, key=lambda x: x["real"]):
        label = p["sic_label"]
        label = label if len(label) <= 40 else label[:37] + "..."
        flag = "  <-- SHORTFALL" if p["shortfall"] > 0 else ""
        ratio = p["take"] / (p["real"] + p["take"]) * 100 if (p["real"] + p["take"]) else 0
        print(f"  real={p['real']:>6} | want={p['needed']:>4} | "
              f"have={p['available']:>4} | add={p['take']:>4} | "
              f"synth={ratio:>3.0f}%{flag} | {label}")

    if shortfalls:
        print("\n" + "!" * 70)
        print(f"SHORTFALL: {len(shortfalls)} eligible class(es) have fewer than {flat_add} "
              f"synthetic rows")
        print("These need more synthetic data generated (re-run / extend s2):")
        print("!" * 70)
        for p in sorted(shortfalls, key=lambda x: x["shortfall"], reverse=True):
            print(f"  MISSING {p['shortfall']:>4} rows | "
                  f"real={p['real']:>6}, synthetic available={p['available']:>4} | "
                  f"{p['sic_label']}")
    else:
        print(f"\nNo shortfall - every eligible class has at least {flat_add} synthetic rows.")

    print("\n" + "-" * 70)
    print(f"Low-performing classes total:        {len(plan)}")
    print(f"  eligible (real < {real_cutoff}):            {len(eligible)}")
    print(f"  excluded (real >= {real_cutoff}, skipped):  {len(excluded)}")
    print(f"  with shortfall (need more s2):     {len(shortfalls)}")
    print("-" * 70)


def print_synthetic_class_list(plan: list):
    """Print the list of classes that received synthetic data, with cid ranges."""
    added = [p for p in plan if p["take"] > 0]
    print("\n" + "=" * 70)
    print(f"SYNTHETIC DATA ADDED - {len(added)} class(es)")
    print("=" * 70)
    for p in sorted(added, key=lambda x: x["cid_start"]):
        print(f"  +{p['take']:>4} rows | cid {p['cid_start']}-{p['cid_end']} "
              f"| real {p['real']} -> {p['real'] + p['take']} | {p['sic_label']}")


def update_analysis_csv(path: str, plan: list):
    """Update low_performing_classes_analysis.csv with synthetic-merge columns.

    Adds, per class: added_synthetic, synthetic_cid_start, synthetic_cid_end,
    total_after_merge. Matches rows by sic_label_normalized.
    """
    if not os.path.exists(path):
        print(f"\n[WARN] Analysis CSV not found: {path}")
        print("       Run analyze_low_performing_classes.py first to create it.")
        return

    df = pd.read_csv(path)
    by_key = {p["key"]: p for p in plan}

    def get(key, field):
        return by_key.get(key, {}).get(field)

    df["added_synthetic"] = df["sic_label_normalized"].map(
        lambda k: by_key.get(k, {}).get("take", 0)
    ).fillna(0).astype(int)
    df["synthetic_cid_start"] = df["sic_label_normalized"].map(lambda k: get(k, "cid_start"))
    df["synthetic_cid_end"] = df["sic_label_normalized"].map(lambda k: get(k, "cid_end"))
    df["total_after_merge"] = df["train_sample_count"] + df["added_synthetic"]

    df.to_csv(path, index=False)
    print(f"\nUpdated analysis CSV with synthetic-merge columns: {path}")
    print(f"  Classes with synthetic added: {int((df['added_synthetic'] > 0).sum())}")


def main():
    print("=" * 70)
    print("Step 5 (v3): Merge Synthetic Data with Training Dataset")
    print(f"Strategy: flat add {FLAT_ADD} to low-performing classes with real < {REAL_CUTOFF}")
    print("=" * 70)

    # Load inputs
    train_df = load_train_data(TRAIN_PATH)
    synthetic_df = load_synthetic_data(SYNTHETIC_PATH)
    underperforming = load_underperforming_classes(UNDERPERFORMING_JSON)

    # Plan the flat-add driven by the underperforming class list
    synthetic_selected, plan = plan_flat_add(
        underperforming, train_df, synthetic_df, REAL_CUTOFF, FLAT_ADD
    )
    print_plan(plan, REAL_CUTOFF, FLAT_ADD)

    print(f"\nSelected {len(synthetic_selected)} synthetic rows for merging")
    if synthetic_selected.empty:
        print("Nothing to merge - no eligible low-performing class.")
        return

    # Continue cid numbering from the max existing cid (training id is `cid`)
    max_train_id = train_df['cid'].astype(int).max()
    print(f"Max cid in training data: {max_train_id}")

    # Record the cid range assigned to each class. plan_flat_add appended the
    # selected rows class-by-class in plan order, and cids are assigned
    # sequentially, so each class occupies one contiguous cid block.
    offset = 0
    for p in plan:
        if p["take"] > 0:
            p["cid_start"] = int(max_train_id + 1 + offset)
            p["cid_end"] = int(max_train_id + offset + p["take"])
            offset += p["take"]

    # Convert synthetic data to training format
    print(f"\nConverting synthetic data to training format...")
    synthetic_converted = convert_synthetic_to_train_format(
        synthetic_selected, start_id=max_train_id + 1
    )
    print(f"  Converted {len(synthetic_converted)} synthetic rows")

    # Align columns to the training schema before merging
    synthetic_converted = synthetic_converted[train_df.columns.tolist()]

    # Merge datasets
    print(f"\nMerging datasets...")
    merged_df = pd.concat([train_df, synthetic_converted], ignore_index=True)
    print(f"  Original training rows: {len(train_df)}")
    print(f"  Synthetic rows added:   {len(synthetic_converted)}")
    print(f"  Total merged rows:      {len(merged_df)}")

    # Save merged dataset
    print(f"\nSaving merged dataset to: {OUTPUT_PATH}")
    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_parquet(OUTPUT_PATH, index=False)
    print(f"  Saved successfully!")

    # Summary
    classes_augmented = sum(1 for p in plan if p["take"] > 0)
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Original training samples: {len(train_df)}")
    print(f"Synthetic samples added:   {len(synthetic_converted)}")
    print(f"Total enriched samples:    {len(merged_df)}")
    print(f"Classes augmented:         {classes_augmented}")
    print(f"Output file: {OUTPUT_PATH}")

    # List of classes that received synthetic data, with their cid ranges
    print_synthetic_class_list(plan)

    # Record per-class synthetic counts + cid ranges in the analysis CSV
    update_analysis_csv(ANALYSIS_CSV, plan)

    print("\nSample of added synthetic data:")
    print(merged_df.tail(3)[['cid', 'text', 'sic_label', 'sic_code']].to_string())


if __name__ == "__main__":
    main()
