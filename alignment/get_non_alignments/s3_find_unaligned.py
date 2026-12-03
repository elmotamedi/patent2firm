import json
import argparse
from typing import Dict, Any, List, Set


def find_node_by_code(taxonomy: Dict[str, Any], code: str) -> Dict[str, Any] | None:
    if code in taxonomy:
        return taxonomy[code]
    for _, node in taxonomy.items():
        children = node.get("children", {})
        if children:
            found = find_node_by_code(children, code)
            if found is not None:
                return found
    return None

def collect_descendants_from_node(node: Dict[str, Any]) -> Set[str]:
    out = set()
    children = node.get("children", {})
    for child_code, child_node in children.items():
        out.add(child_code)
        out |= collect_descendants_from_node(child_node)
    return out

def get_all_descendants(taxonomy: Dict[str, Any], parent_code: str) -> Set[str]:
    node = find_node_by_code(taxonomy, parent_code)
    if node is None:
        return set()
    return collect_descendants_from_node(node)

def get_leaf_codes(taxonomy: Dict[str, Any]) -> List[str]:
    leaves = []
    for code, node in taxonomy.items():
        children = node.get("children", {})
        if children:
            leaves.extend(get_leaf_codes(children))
        else:
            leaves.append(code)
    return leaves


def run_find_unaligned(
    aligned_path: str,
    cpc_path: str,
    out_path: str,
) -> dict:
    with open(aligned_path, "r", encoding="utf-8") as f:
        aligned_data = json.load(f)
    with open(cpc_path, "r", encoding="utf-8") as f:
        cpc_taxonomy = json.load(f)

    accepted = set()
    for sic_code, decisions in aligned_data.items():
        for d in decisions:
            rel = d.get("relation")
            if rel in {"equivalent", "is_sub"}:
                src = d.get("source_code")
                if src:
                    accepted.add(src)

    shallow_accepted = set()
    for code in accepted:
        has_accepted_ancestor = any(
            (code != other) and code.startswith(other) for other in accepted
        )
        if not has_accepted_ancestor:
            shallow_accepted.add(code)

    excluded = set()
    for anc in shallow_accepted:
        excluded.add(anc)
        excluded |= get_all_descendants(cpc_taxonomy, anc)

    all_leaves = get_leaf_codes(cpc_taxonomy)
    unaligned_leaves = [c for c in all_leaves if c not in excluded]

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(unaligned_leaves, f, indent=4)

    summary = {
        "aligned_source_nodes_total": len(accepted),
        "aligned_shallow_roots": len(shallow_accepted),
        "all_cpc_leaves": len(all_leaves),
        "unaligned_cpc_leaves": len(unaligned_leaves),
        "output_path": out_path,
    }
    print(
        f"[S3] aligned={summary['aligned_source_nodes_total']}  "
        f"shallow_roots={summary['aligned_shallow_roots']}  "
        f"leaves={summary['all_cpc_leaves']}  "
        f"unaligned={summary['unaligned_cpc_leaves']}"
    )
    print(f"[S3] Saved unaligned leaves → {out_path}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Find unaligned CPC leaf codes.")
    ap.add_argument("--aligned_json", required=True, help="Path to Stage-2 'equiv/is_sub' JSON.")
    ap.add_argument("--cpc_taxonomy", required=True, help="Path to CPC taxonomy JSON.")
    ap.add_argument("--out_json", required=True, help="Output JSON for unaligned leaf codes.")
    args = ap.parse_args()
    run_find_unaligned(args.aligned_json, args.cpc_taxonomy, args.out_json)

if __name__ == "__main__":
    main()
