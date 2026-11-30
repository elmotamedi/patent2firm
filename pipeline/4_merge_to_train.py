import argparse
import json
import os
import shutil

import pandas as pd
import numpy as np
from pathlib import Path


TRAIN_PATH = "data/classification_data/train_dataset.parquet"
SYNTHETIC_PATH = "outputs/2_synthetic/synthetic_companies.csv"
UNDERPERFORMING_JSON = "outputs/1_targets/underperforming_sic_cpc_mapping.json"
ANALYSIS_CSV = "outputs/3_analysis/low_performing_classes_analysis.csv"
OUTPUT_PATH = "outputs/4_train/train_dataset_enriched.parquet"

REAL_CUTOFF = 1000
FLAT_ADD = 250


def normalize_label(sic_label_col) -> str:
    if isinstance(sic_label_col, (list, np.ndarray)):
        return str(sic_label_col[0]).lower().strip() if len(sic_label_col) > 0 else ""
    return str(sic_label_col).lower().strip()


def load_train_data(path: str) -> pd.DataFrame:
    print(f"Loading training data from: {path}")
    df = pd.read_parquet(path)
    print(f"  Loaded {len(df)} rows")
    print(f"  Columns: {df.columns.tolist()}")
    return df


def load_synthetic_data(path: str) -> pd.DataFrame:
    print(f"Loading synthetic data from: {path}")
    df = pd.read_csv(path)
    print(f"  Loaded {len(df)} rows")
    print(f"  Columns: {df.columns.tolist()}")
    return df


def load_underperforming_classes(path: str) -> list:
    print(f"Loading underperforming classes from: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    classes = data.get("classes", [])
    print(f"  Loaded {len(classes)} underperforming classes")
    return classes


def plan_flat_add(underperforming: list, train_df: pd.DataFrame,
                  synthetic_df: pd.DataFrame, real_cutoff: int, flat_add: int):
    real_counts = {}
    for value in train_df["sic_label"]:
        key = normalize_label(value)
        real_counts[key] = real_counts.get(key, 0) + 1

    synthetic_df = synthetic_df.copy()
    synthetic_df["_label_key"] = synthetic_df["sic_label"].map(normalize_label)
    synthetic_groups = {k: g for k, g in synthetic_df.groupby("_label_key")}

    plan = []
    selected_parts = []
    for cls in underperforming:
        label = cls.get("sic_label", "")
        key = cls.get("sic_label_normalized") or normalize_label(label)
        real = real_counts.get(key, 0)

        eligible = 0 < real < real_cutoff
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
            "cid_start": None,
            "cid_end": None,
        })

    if selected_parts:
        selected_df = pd.concat(selected_parts, ignore_index=True).drop(columns="_label_key")
    else:
        selected_df = synthetic_df.iloc[0:0].drop(columns="_label_key")

    return selected_df, plan


def convert_synthetic_to_train_format(synthetic_df: pd.DataFrame, start_id: int) -> pd.DataFrame:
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
    added = [p for p in plan if p["take"] > 0]
    print("\n" + "=" * 70)
    print(f"SYNTHETIC DATA ADDED - {len(added)} class(es)")
    print("=" * 70)
    for p in sorted(added, key=lambda x: x["cid_start"]):
        print(f"  +{p['take']:>4} rows | cid {p['cid_start']}-{p['cid_end']} "
              f"| real {p['real']} -> {p['real'] + p['take']} | {p['sic_label']}")


def update_analysis_csv(path: str, plan: list):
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


def apply_condition(condition: str):
    global SYNTHETIC_PATH, ANALYSIS_CSV, OUTPUT_PATH
    cond = "" if condition == "full" else f"_{condition}"
    SYNTHETIC_PATH = f"outputs/2_synthetic{cond}/synthetic_companies.csv"
    OUTPUT_PATH = f"outputs/4_train{cond}/train_dataset_enriched.parquet"
    base_csv = "outputs/3_analysis/low_performing_classes_analysis.csv"
    condition_csv = f"outputs/3_analysis{cond}/low_performing_classes_analysis.csv"
    if condition != "full" and os.path.exists(base_csv):
        Path(condition_csv).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base_csv, condition_csv)
    ANALYSIS_CSV = condition_csv


def main():
    parser = argparse.ArgumentParser(description="Merge synthetic data into the training set")
    parser.add_argument("--condition", choices=["full", "siconly", "labelonly"], default="full")
    args = parser.parse_args()
    apply_condition(args.condition)

    print("=" * 70)
    print("Step 4: Merge Synthetic Data with Training Dataset")
    print(f"Synthetic input: {SYNTHETIC_PATH}")
    print(f"Output:          {OUTPUT_PATH}")
    print(f"Strategy: flat add {FLAT_ADD} to low-performing classes with real < {REAL_CUTOFF}")
    print("=" * 70)

    train_df = load_train_data(TRAIN_PATH)
    synthetic_df = load_synthetic_data(SYNTHETIC_PATH)
    underperforming = load_underperforming_classes(UNDERPERFORMING_JSON)

    synthetic_selected, plan = plan_flat_add(
        underperforming, train_df, synthetic_df, REAL_CUTOFF, FLAT_ADD
    )
    print_plan(plan, REAL_CUTOFF, FLAT_ADD)

    print(f"\nSelected {len(synthetic_selected)} synthetic rows for merging")
    if synthetic_selected.empty:
        print("Nothing to merge - no eligible low-performing class.")
        return

    max_train_id = train_df['cid'].astype(int).max()
    print(f"Max cid in training data: {max_train_id}")

    offset = 0
    for p in plan:
        if p["take"] > 0:
            p["cid_start"] = int(max_train_id + 1 + offset)
            p["cid_end"] = int(max_train_id + offset + p["take"])
            offset += p["take"]

    print(f"\nConverting synthetic data to training format...")
    synthetic_converted = convert_synthetic_to_train_format(
        synthetic_selected, start_id=max_train_id + 1
    )
    print(f"  Converted {len(synthetic_converted)} synthetic rows")

    synthetic_converted = synthetic_converted[train_df.columns.tolist()]

    print(f"\nMerging datasets...")
    merged_df = pd.concat([train_df, synthetic_converted], ignore_index=True)
    print(f"  Original training rows: {len(train_df)}")
    print(f"  Synthetic rows added:   {len(synthetic_converted)}")
    print(f"  Total merged rows:      {len(merged_df)}")

    print(f"\nSaving merged dataset to: {OUTPUT_PATH}")
    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    merged_df.to_parquet(OUTPUT_PATH, index=False)
    print(f"  Saved successfully!")

    classes_augmented = sum(1 for p in plan if p["take"] > 0)
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Original training samples: {len(train_df)}")
    print(f"Synthetic samples added:   {len(synthetic_converted)}")
    print(f"Total enriched samples:    {len(merged_df)}")
    print(f"Classes augmented:         {classes_augmented}")
    print(f"Output file: {OUTPUT_PATH}")

    print_synthetic_class_list(plan)

    update_analysis_csv(ANALYSIS_CSV, plan)

    print("\nSample of added synthetic data:")
    print(merged_df.tail(3)[['cid', 'text', 'sic_label', 'sic_code']].to_string())


if __name__ == "__main__":
    main()
