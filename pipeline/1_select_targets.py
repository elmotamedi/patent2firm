#!/usr/bin/env python3
"""
Map Under-Performing SIC Classes to CPC Codes

This script takes the per-class F1 scores from testing_stats_perclass.json
and maps each SIC label to its corresponding SIC codes and CPC codes.

When sic_code is a single letter (Division level), it expands to all
specific SIC codes under that division using sic-codes.csv.

Input:
  - testing_stats_perclass.json: F1 scores per SIC class (lowercase labels as keys)
  - cpc_to_sic_map.json: Mapping from CPC codes to SIC labels
  - sic-codes.csv: Full SIC codes with Division, Major Group, Industry Group, SIC, Description

Output:
  - sic_cpc_f1_mapping.json: Combined mapping with F1, SIC codes (list), and CPC codes (list)
"""

import json
import os
import csv
from collections import defaultdict
from typing import Dict, List, Any

# =========================== CONFIG ===========================
F1_SCORES_PATH = "data/classification_data/testing_stats_perclass.json"
CPC_TO_SIC_MAP_PATH = "data/mapping_data/cpc_to_sic_map.json"
SIC_CODES_CSV_PATH = "data/sic-codes.csv"
OUTPUT_DIR = "outputs/1_targets"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "sic_cpc_f1_mapping.json")

# F1 threshold to consider a class as "under-performing"
UNDERPERFORMING_THRESHOLD = 0.50
# ===============================================================


def load_json(path: str) -> Dict:
    """Load a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str):
    """Save data to a JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Saved: {path}")


def load_sic_codes_csv(path: str) -> Dict[str, List[str]]:
    """
    Load sic-codes.csv and build a mapping from Division letter to list of SIC codes.

    Returns:
        Dict mapping division_letter -> list of SIC codes under that division
    """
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
    """Normalize a label for matching (lowercase, strip whitespace)."""
    return label.lower().strip()


def is_division_code(code: str) -> bool:
    """Check if a code is a single-letter Division code."""
    return len(code) == 1 and code.isalpha()


def expand_sic_code(sic_code: str, division_to_sic_codes: Dict[str, List[str]]) -> List[str]:
    """
    Expand a SIC code to a list of codes.

    If it's a single-letter Division code, expand to all SIC codes under that division.
    Otherwise, return as a single-item list.
    """
    if is_division_code(sic_code):
        expanded = division_to_sic_codes.get(sic_code, [])
        if expanded:
            return expanded
        else:
            # Division not found, return original
            return [sic_code]
    else:
        return [sic_code]


def build_sic_label_to_info(cpc_to_sic_map: Dict, division_to_sic_codes: Dict[str, List[str]]) -> Dict[str, Dict]:
    """
    Build a reverse mapping from normalized SIC label to SIC codes and CPC codes.

    Returns:
        Dict mapping normalized_sic_label -> {
            "sic_codes": List[str],  # Expanded list of SIC codes
            "sic_code_original": str,  # Original code from mapping (may be Division letter)
            "sic_label_original": str,
            "cpc_codes": List[str]
        }
    """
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

        # Store info (first occurrence wins for sic_code and original label)
        if sic_label_to_info[normalized]["sic_code_original"] is None:
            sic_label_to_info[normalized]["sic_code_original"] = sic_code
            sic_label_to_info[normalized]["sic_label_original"] = sic_label
            # Expand SIC code if it's a Division letter
            sic_label_to_info[normalized]["sic_codes"] = expand_sic_code(sic_code, division_to_sic_codes)

        # Append CPC code
        sic_label_to_info[normalized]["cpc_codes"].append(cpc_code)

    return dict(sic_label_to_info)


def map_f1_to_sic_cpc(f1_scores: Dict[str, float], sic_label_to_info: Dict) -> List[Dict]:
    """
    Map F1 scores to SIC codes and CPC codes.

    Returns:
        List of dicts with:
        - sic_label: original SIC label (Title Case)
        - sic_label_normalized: lowercase version
        - f1_score: float
        - sic_codes: list of SIC codes (expanded if Division)
        - sic_code_original: original code from mapping
        - cpc_codes: list of CPC codes
        - is_underperforming: bool (F1 < threshold)
        - is_division_expanded: bool (True if sic_code was a Division letter)
    """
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
                "is_underperforming": f1_score < UNDERPERFORMING_THRESHOLD,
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
                "is_underperforming": f1_score < UNDERPERFORMING_THRESHOLD,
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
    print("Step 2: Map Under-Performing SIC Classes to CPC Codes")
    print("=" * 60)

    # Load data
    print(f"\nLoading F1 scores from: {F1_SCORES_PATH}")
    f1_scores = load_json(F1_SCORES_PATH)
    print(f"  Found {len(f1_scores)} classes")

    print(f"\nLoading CPC->SIC mapping from: {CPC_TO_SIC_MAP_PATH}")
    cpc_to_sic_map = load_json(CPC_TO_SIC_MAP_PATH)
    print(f"  Found {len(cpc_to_sic_map)} CPC codes")

    print(f"\nLoading SIC codes CSV from: {SIC_CODES_CSV_PATH}")
    division_to_sic_codes = load_sic_codes_csv(SIC_CODES_CSV_PATH)
    print(f"  Found {len(division_to_sic_codes)} divisions")
    for div, codes in sorted(division_to_sic_codes.items()):
        print(f"    Division {div}: {len(codes)} SIC codes")

    # Build reverse mapping
    print("\nBuilding SIC label -> (SIC codes, CPC codes) mapping...")
    sic_label_to_info = build_sic_label_to_info(cpc_to_sic_map, division_to_sic_codes)
    print(f"  Found {len(sic_label_to_info)} unique SIC labels")

    # Map F1 scores to SIC/CPC
    print("\nMapping F1 scores to SIC codes and CPC codes...")
    results = map_f1_to_sic_cpc(f1_scores, sic_label_to_info)

    # Sort by F1 score (ascending - worst first)
    results.sort(key=lambda x: x["f1_score"])

    # Statistics
    underperforming = [r for r in results if r["is_underperforming"]]
    matched = [r for r in results if len(r["sic_codes"]) > 0]
    division_expanded = [r for r in results if r["is_division_expanded"]]

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Total classes:            {len(results)}")
    print(f"Matched to CPC:           {len(matched)}")
    print(f"Division-level expanded:  {len(division_expanded)}")
    print(f"Underperforming:          {len(underperforming)} (F1 < {UNDERPERFORMING_THRESHOLD})")

    print(f"\n{'='*60}")
    print(f"TOP 15 UNDERPERFORMING CLASSES (sorted by F1)")
    print(f"{'='*60}")
    for i, r in enumerate(results[:15], 1):
        status = "UNDER" if r["is_underperforming"] else "OK"
        expanded_marker = " [DIV]" if r["is_division_expanded"] else ""

        # SIC codes summary
        sic_count = len(r["sic_codes"])
        if sic_count > 3:
            sic_str = f"{r['sic_code_original']} -> {sic_count} codes"
        else:
            sic_str = ", ".join(r["sic_codes"][:3]) if r["sic_codes"] else "N/A"

        # CPC codes summary
        cpc_str = ", ".join(r["cpc_codes"][:3])
        if len(r["cpc_codes"]) > 3:
            cpc_str += f" (+{len(r['cpc_codes'])-3} more)"

        print(f"{i:2}. [{status:5}] F1={r['f1_score']:.4f}{expanded_marker}")
        print(f"    SIC: {sic_str} | CPC: {cpc_str}")
        label_display = r['sic_label'][:65] + "..." if len(r['sic_label']) > 65 else r['sic_label']
        print(f"    Label: {label_display}")
        print()

    # Prepare output
    output = {
        "metadata": {
            "f1_threshold": UNDERPERFORMING_THRESHOLD,
            "total_classes": len(results),
            "underperforming_classes": len(underperforming),
            "matched_to_cpc": len(matched),
            "division_expanded": len(division_expanded),
            "source_f1_file": F1_SCORES_PATH,
            "source_mapping_file": CPC_TO_SIC_MAP_PATH,
            "source_sic_codes_file": SIC_CODES_CSV_PATH
        },
        "classes": results
    }

    # Save output
    save_json(output, OUTPUT_FILE)

    # Also save a simplified version for underperforming only
    underperforming_output = {
        "metadata": output["metadata"],
        "classes": underperforming
    }
    underperforming_path = os.path.join(OUTPUT_DIR, "underperforming_sic_cpc_mapping.json")
    save_json(underperforming_output, underperforming_path)

    print(f"\nDone! Output files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
