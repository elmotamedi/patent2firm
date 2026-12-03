import os
import json
import argparse
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from get_alignments.gen_alignments import (
    load_embedding_model,
    build_taxonomy_maps,
    compute_enriched_embeddings,
    compute_embeddings,
)

from get_alignments.taxonomy_utils import get_context_recursive_with_parent, find_node_by_code


def build_filtered_taxonomy(full_taxonomy, unaligned_codes):
    def insert_path(path):
        curr = filtered
        for code in path:
            if code not in curr:
                node = find_node_by_code(full_taxonomy, code)
                if not node:
                    return
                curr[code] = {"label": node["label"], "children": {}}
            curr = curr[code]["children"]

    filtered = {}
    for code in unaligned_codes:
        path = []
        cur = code
        visited = set()
        while cur and cur not in visited:
            visited.add(cur)
            path.insert(0, cur)
            _, parent_code, _, _ = get_context_recursive_with_parent(full_taxonomy, cur)
            if not parent_code or parent_code == cur:
                break
            cur = parent_code
        if path:
            insert_path(path)

    return filtered


def run_alignment_reverse(
    source_taxonomy,
    target_taxonomy,
    encode,
    sim_threshold=0.5,
    k=3,
    output_file="reverse_alignment_output.json",
    use_hierarchy=True,
):
    print("[Stage 4] Building taxonomy maps...")
    src_labels, src_parents, src_children, src_lvls = build_taxonomy_maps(source_taxonomy)
    tgt_labels, tgt_parents, tgt_children, tgt_lvls = build_taxonomy_maps(target_taxonomy)

    print("[Stage 4] Encoding embeddings...")
    if use_hierarchy:
        src_emb = compute_enriched_embeddings(src_labels, src_parents, src_children, encode)
        tgt_emb = compute_enriched_embeddings(tgt_labels, tgt_parents, tgt_children, encode)
    else:
        src_emb = compute_embeddings(src_labels, encode)
        tgt_emb = compute_embeddings(tgt_labels, encode)

    src_codes = list(src_emb.keys())
    tgt_codes = list(tgt_emb.keys())

    if not src_codes or not tgt_codes:
        print("[Stage 4] WARNING: empty source or target set; nothing to match.")
        results = {}
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[Stage 4] Saved empty results: {output_file}")
        return results

    src_matrix = np.array([src_emb[c] for c in src_codes])
    tgt_matrix = np.array([tgt_emb[c] for c in tgt_codes])

    def l2norm(x):
        denom = np.linalg.norm(x, axis=1, keepdims=True)
        denom[denom == 0] = 1.0
        return x / denom

    src_matrix = l2norm(src_matrix)
    tgt_matrix = l2norm(tgt_matrix)

    sim = cosine_similarity(tgt_matrix, src_matrix)

    print("[Stage 4] Computing reverse alignments...")
    out = {}
    for i, cpc_code in enumerate(tgt_codes):
        sims = sim[i]
        top_idx = np.argsort(sims)[::-1][:k]
        matches = []
        for j in top_idx:
            if sims[j] >= sim_threshold:
                sic_code = src_codes[j]
                matches.append({
                    "sic_code": sic_code,
                    "sic_label": src_labels[sic_code],
                    "sic_level": src_lvls[sic_code],
                    "similarity_score": float(sims[j]),
                })

        if matches:
            out[cpc_code] = {
                "cpc_label": tgt_labels[cpc_code],
                "cpc_level": tgt_lvls[cpc_code],
                "sic_matches": matches,
            }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"[Stage 4] Saved reverse matches: {output_file}")
    return out


def extend_similar_groups(main_alignments_path, reverse_matches_path, output_path):
    with open(main_alignments_path, "r", encoding="utf-8") as f:
        main_align = json.load(f)
    with open(reverse_matches_path, "r", encoding="utf-8") as f:
        rev = json.load(f)

    added = 0
    for cpc_code, info in rev.items():
        cpc_label = info.get("cpc_label")
        cpc_level = info.get("cpc_level")

        for m in info.get("sic_matches", []):
            sic_code = m["sic_code"]
            sic_label = m["sic_label"]
            sic_level = m["sic_level"]
            sim = m["similarity_score"]

            if sic_code not in main_align:
                main_align[sic_code] = {
                    "target_label": sic_label,
                    "target_level": sic_level,
                    "top_matches": []
                }

            top_matches = main_align[sic_code].get("top_matches", [])
            exists = any(x.get("source_code") == cpc_code for x in top_matches)

            if not exists:
                top_matches.append({
                    "source_code": cpc_code,
                    "source_label": cpc_label,
                    "similarity_score": sim,
                    "source_level": cpc_level,
                    "from_fallback": True
                })
                main_align[sic_code]["top_matches"] = top_matches
                added += 1

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(main_align, f, indent=2)

    print(f"[Stage 4] Extended candidates saved: {output_path} (added {added} new CPC→SIC candidates)")
    return output_path


def main():
    ap = argparse.ArgumentParser(description="Stage 4: Fallback reverse retrieval for unaligned CPC.")
    ap.add_argument("--unaligned_cpc_path", required=True, help="JSON list of CPC codes that remained unaligned.")
    ap.add_argument("--sic_taxonomy_path", required=True, help="SIC taxonomy JSON.")
    ap.add_argument("--cpc_taxonomy_path", required=True, help="CPC taxonomy JSON (full).")
    ap.add_argument("--stage1_alignments_path", required=True, help="Stage 1 alignments JSON (to extend).")
    ap.add_argument("--embed_type", default="sentence-transformer")
    ap.add_argument("--embed_model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--sim_threshold", type=float, default=0.0)
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--use_hierarchy", action="store_true")
    ap.add_argument("--filtered_cpc_out", required=True, help="Path to save filtered CPC mini-taxonomy.")
    ap.add_argument("--reverse_matches_out", required=True, help="Path to save reverse retrieval matches.")
    ap.add_argument("--extended_alignments_out", required=True, help="Path to save extended alignments JSON.")
    args = ap.parse_args()

    with open(args.unaligned_cpc_path, "r", encoding="utf-8") as f:
        unaligned_cpc = json.load(f)
    with open(args.sic_taxonomy_path, "r", encoding="utf-8") as f:
        sic_tax = json.load(f)
    with open(args.cpc_taxonomy_path, "r", encoding="utf-8") as f:
        cpc_tax = json.load(f)

    filtered_cpc = build_filtered_taxonomy(cpc_tax, unaligned_cpc)
    os.makedirs(os.path.dirname(args.filtered_cpc_out), exist_ok=True)
    with open(args.filtered_cpc_out, "w", encoding="utf-8") as f:
        json.dump(filtered_cpc, f, indent=2)
    print(f"[Stage 4] Saved filtered CPC mini-taxonomy: {args.filtered_cpc_out}")

    encode = load_embedding_model(args.embed_type, args.embed_model)
    run_alignment_reverse(
        source_taxonomy=sic_tax,
        target_taxonomy=filtered_cpc,
        encode=encode,
        sim_threshold=args.sim_threshold,
        k=args.top_k,
        output_file=args.reverse_matches_out,
        use_hierarchy=args.use_hierarchy,
    )

    extend_similar_groups(
        main_alignments_path=args.stage1_alignments_path,
        reverse_matches_path=args.reverse_matches_out,
        output_path=args.extended_alignments_out,
    )

if __name__ == "__main__":
    main()
