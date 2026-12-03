import argparse
import json
import os

def build_sic_label_map(sic_taxonomy):
    label_map = {}

    def recurse(node, label0="", label1="", label2="", depth=0):
        for code, group in node.items():
            current_label = group.get("label", "")
            if depth == 0:
                l0, l1, l2 = current_label, current_label, current_label
            elif depth == 1:
                l0, l1, l2 = label0, current_label, current_label
            elif depth == 2:
                l0, l1, l2 = label0, label1, current_label
            else:
                continue

            label_map[code] = {
                "sic_label0": l0,
                "sic_label1": l1,
                "sic_label2": l2,
                "sic_label": " > ".join([l0, l1, l2])
            }
            recurse(group.get("children", {}), l0, l1, l2, depth + 1)

    recurse(sic_taxonomy)
    return label_map

def extract_cpc_to_sic(alignment_json, sic_label_map):
    cpc_to_sic = {}
    for sic_code, alignments in alignment_json.items():
        for entry in alignments:
            if entry.get("relation") in {"is_sub", "equivalent"}:
                cpc_code = entry["source_code"]
                target_code = entry["target_code"]
                cpc_to_sic[cpc_code] = {
                    "sic_code": target_code,
                    **sic_label_map.get(target_code, {
                        "sic_label0": "",
                        "sic_label1": "",
                        "sic_label2": "",
                        "sic_label": ""
                    })
                }
    return cpc_to_sic

def load_leaf_cpc_codes(cpc_taxonomy_path):
    with open(cpc_taxonomy_path, "r", encoding="utf-8") as f:
        taxonomy = json.load(f)

    leaf_dict = {}
    parent_map = {}

    def recurse_leaves(node, parent_code=None):
        code = node.get("code")
        if code:
            parent_map[code] = parent_code
        if not node.get("children"):
            leaf_dict[code] = node.get("label", "")
        else:
            for child_code, child_node in node["children"].items():
                child_node["code"] = child_code
                recurse_leaves(child_node, parent_code=code)

    for top_code, top_node in taxonomy.items():
        top_node["code"] = top_code
        recurse_leaves(top_node)

    return leaf_dict, parent_map

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the CPC-to-SIC map from the accepted decisions of a run")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--cpc_taxonomy", required=True)
    ap.add_argument("--sic_taxonomy", required=True)
    ap.add_argument("--out", default="../data/mapping_data/cpc_to_sic_map.json")
    args = ap.parse_args()
    manifest = json.load(open(os.path.join(args.run_dir, "manifest.json"), encoding="utf-8"))
    input_file = manifest.get("stage2_after_fallback", manifest.get("stage2"))["equiv"]
    cpc_taxonomy_file = args.cpc_taxonomy
    sic_taxonomy_file = args.sic_taxonomy

    with open(input_file, "r", encoding="utf-8") as f:
        alignment_json = json.load(f)

    with open(sic_taxonomy_file, "r", encoding="utf-8") as f:
        sic_taxonomy = json.load(f)

    sic_label_map = build_sic_label_map(sic_taxonomy)

    cpc_to_sic_map = extract_cpc_to_sic(alignment_json, sic_label_map)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(cpc_to_sic_map, f, indent=2, ensure_ascii=False)
        print(f"Saved enriched CPC→SIC mapping to '{args.out}'")

    leaf_cpc_dict, parent_map = load_leaf_cpc_codes(cpc_taxonomy_file)
    leaf_cpc_codes = set(leaf_cpc_dict.keys())
    aligned_cpc_codes = set(cpc_to_sic_map.keys())

    unmatched_leaf_cpc = leaf_cpc_codes - aligned_cpc_codes
    final_unmatched = set()
    for code in unmatched_leaf_cpc:
        current = code
        while current:
            if current in aligned_cpc_codes:
                break
            current = parent_map.get(current)
        else:
            final_unmatched.add(code)

    print(f"\nTotal CPC leaf codes: {len(leaf_cpc_codes)}")
    print(f"Aligned CPC codes: {len(aligned_cpc_codes)}")
    print(f"Unmatched CPC leaves (after filtering by parent coverage): {len(final_unmatched)}\n")

    print("Final unmatched CPC leaf codes:")
    for code in sorted(final_unmatched):
        label = leaf_cpc_dict.get(code, "")
        print(f"{code}: {label}")

    out_path = os.path.join(args.run_dir, "unmatched_leaf_cpc_codes.json")
    with open(out_path, "w", encoding="utf-8") as f_out:
        json.dump(
            {code: leaf_cpc_dict[code] for code in sorted(final_unmatched)},
            f_out,
            indent=2,
            ensure_ascii=False
        )
        print(f"\nSaved to '{out_path}'")
