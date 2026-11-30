import json
import os
import csv
from collections import defaultdict
from typing import Dict, List, Any

import pandas as pd

CPC_TO_SIC_MAP_PATH = "data/mapping_data/cpc_to_sic_map.json"
SIC_CODES_CSV_PATH = "data/sic-codes.csv"
TRAIN_PATH = "data/classification_data/train_dataset.parquet"
OUTPUT_DIR = "outputs/1_targets"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "sic_cpc_f1_mapping.json")


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Saved: {path}")


def load_sic_codes_csv(path: str) -> Dict[str, List[str]]:
    division_to_sic_codes = defaultdict(list)

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            division = row.get("Division", "").strip()
            sic_code = row.get("SIC", "").strip()
            if division and sic_code:
                division_to_sic_codes[division].append(sic_code)

    return dict(division_to_sic_codes)


def normalize_label(label: str) -> str:
    return label.lower().strip()


def is_division_code(code: str) -> bool:
    return len(code) == 1 and code.isalpha()


def expand_sic_code(sic_code: str, division_to_sic_codes: Dict[str, List[str]]) -> List[str]:
    if is_division_code(sic_code):
        expanded = division_to_sic_codes.get(sic_code, [])
        if expanded:
            return expanded
        else:
            return [sic_code]
    else:
        return [sic_code]


def build_sic_label_to_info(cpc_to_sic_map: Dict, division_to_sic_codes: Dict[str, List[str]]) -> Dict[str, Dict]:
    sic_label_to_info = defaultdict(lambda: {
        "sic_codes": [],
        "sic_code_original": None,
        "sic_label_original": None,
        "cpc_codes": []
    })

    for cpc_code, sic_info in cpc_to_sic_map.items():
        sic_label = sic_info.get("sic_label", "")
        sic_code = sic_info.get("sic_code", "")

        if not sic_label:
            continue

        normalized = normalize_label(sic_label)

        if sic_label_to_info[normalized]["sic_code_original"] is None:
            sic_label_to_info[normalized]["sic_code_original"] = sic_code
            sic_label_to_info[normalized]["sic_label_original"] = sic_label
            sic_label_to_info[normalized]["sic_codes"] = expand_sic_code(sic_code, division_to_sic_codes)

        sic_label_to_info[normalized]["cpc_codes"].append(cpc_code)

    return dict(sic_label_to_info)


def map_f1_to_sic_cpc(f1_scores: Dict[str, float], sic_label_to_info: Dict) -> List[Dict]:
    results = []
    unmatched = []

    for label_key, f1_score in f1_scores.items():
        normalized = normalize_label(label_key)

        if normalized in sic_label_to_info:
            info = sic_label_to_info[normalized]
            is_expanded = is_division_code(info["sic_code_original"]) if info["sic_code_original"] else False
            results.append({
                "sic_label": info["sic_label_original"],
                "sic_label_normalized": normalized,
                "f1_score": f1_score,
                "sic_codes": info["sic_codes"],
                "sic_code_original": info["sic_code_original"],
                "cpc_codes": info["cpc_codes"],
                "is_underperforming": True,
                "is_division_expanded": is_expanded
            })
        else:
            unmatched.append(label_key)
            results.append({
                "sic_label": label_key,
                "sic_label_normalized": normalized,
                "f1_score": f1_score,
                "sic_codes": [],
                "sic_code_original": None,
                "cpc_codes": [],
                "is_underperforming": True,
                "is_division_expanded": False
            })

    if unmatched:
        print(f"\nWarning: {len(unmatched)} labels could not be matched:")
        for u in unmatched[:10]:
            print(f"  - {u}")
        if len(unmatched) > 10:
            print(f"  ... and {len(unmatched) - 10} more")

    return results


def main():
    print("=" * 60)
    print("Step 1: Map SIC Classes to CPC Codes")
    print("=" * 60)

    print(f"\nLoading classes from: {TRAIN_PATH}")
    labels = pd.read_parquet(TRAIN_PATH, columns=["sic_label"])["sic_label"]
    f1_scores = {str(v[0]) if len(v) else "": None for v in labels}
    print(f"  Found {len(f1_scores)} classes")

    print(f"\nLoading CPC->SIC mapping from: {CPC_TO_SIC_MAP_PATH}")
    cpc_to_sic_map = load_json(CPC_TO_SIC_MAP_PATH)
    print(f"  Found {len(cpc_to_sic_map)} CPC codes")

    print(f"\nLoading SIC codes CSV from: {SIC_CODES_CSV_PATH}")
    division_to_sic_codes = load_sic_codes_csv(SIC_CODES_CSV_PATH)
    print(f"  Found {len(division_to_sic_codes)} divisions")
    for div, codes in sorted(division_to_sic_codes.items()):
        print(f"    Division {div}: {len(codes)} SIC codes")

    print("\nBuilding SIC label -> (SIC codes, CPC codes) mapping...")
    sic_label_to_info = build_sic_label_to_info(cpc_to_sic_map, division_to_sic_codes)
    print(f"  Found {len(sic_label_to_info)} unique SIC labels")

    print("\nMapping F1 scores to SIC codes and CPC codes...")
    results = map_f1_to_sic_cpc(f1_scores, sic_label_to_info)

    results.sort(key=lambda x: (x["f1_score"] is None, x["f1_score"] or 0.0, x["sic_label"]))

    underperforming = [r for r in results if r["is_underperforming"]]
    matched = [r for r in results if len(r["sic_codes"]) > 0]
    division_expanded = [r for r in results if r["is_division_expanded"]]

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Total classes:            {len(results)}")
    print(f"Matched to CPC:           {len(matched)}")
    print(f"Division-level expanded:  {len(division_expanded)}")
    print(f"Candidate classes:        {len(underperforming)} (steps 2-4 keep the classes with fewer than 1,000 training rows)")

    output = {
        "metadata": {
            "f1_threshold": None,
            "total_classes": len(results),
            "underperforming_classes": len(underperforming),
            "matched_to_cpc": len(matched),
            "division_expanded": len(division_expanded),
            "source_f1_file": None,
            "source_mapping_file": CPC_TO_SIC_MAP_PATH,
            "source_sic_codes_file": SIC_CODES_CSV_PATH
        },
        "classes": results
    }

    save_json(output, OUTPUT_FILE)

    underperforming_output = {
        "metadata": output["metadata"],
        "classes": underperforming
    }
    underperforming_path = os.path.join(OUTPUT_DIR, "underperforming_sic_cpc_mapping.json")
    save_json(underperforming_output, underperforming_path)

    print(f"\nDone! Output files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
