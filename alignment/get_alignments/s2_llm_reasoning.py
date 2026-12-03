import argparse
import json
import os
import re
from datetime import datetime

from dotenv import load_dotenv

from openai import OpenAI

import os, sys


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from prompts import PROMPT_TEMPLATES
from taxonomy_utils import (
    get_context_recursive,
    get_root_ancestor_code,
    get_level,
    find_node_by_code,
)

def get_cache_file(cache_dir: str, function_name: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"{function_name}_prompts.json")

def load_cache(cache_dir: str, function_name: str):
    cache_file = get_cache_file(cache_dir, function_name)
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            print(f"[WARN] Corrupted cache file: {cache_file}")
            return {}
    return {}

def save_cache(cache_dir: str, function_name: str, cache: dict):
    cache_file = get_cache_file(cache_dir, function_name)
    try:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=4)
        print(f"[INFO] Cache saved: {cache_file}")
    except Exception as e:
        print(f"[WARN] Error saving cache: {e}")

def extract_analysis(content: str):
    match = re.search(r"<analysis>(.*?)</analysis>", content, re.DOTALL)
    return match.group(1).strip() if match else None

def check_alignment_decision(
    client: OpenAI,
    source_label: str,
    target_label: str,
    reasoning: str,
    cache_dir: str,
    use_cache: bool = True,
    decision_fn_name: str = "alignment_decision_v5",
):
    prompt = PROMPT_TEMPLATES[decision_fn_name].format(
        source_concept_label=source_label,
        target_concept_label=target_label,
        alignment_reasoning=reasoning,
    )
    if use_cache:
        cache = load_cache(cache_dir, decision_fn_name)
        if prompt in cache:
            return cache[prompt]

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    answer = response.choices[0].message.content.strip()
    answer_map = {"1": "equivalent", "2": "is_sub", "3": "is_sup", "4": "other"}
    if answer not in answer_map:
        raise ValueError(f"Unexpected GPT output: {answer}")
    decision = answer_map.get(answer, "invalid")

    if use_cache:
        cache[prompt] = decision
        save_cache(cache_dir, decision_fn_name, cache)

    return decision

def check_alignment_reasoning(
    client: OpenAI,
    source_parent: str,
    source_label: str,
    source_description: str,
    target_parent: str,
    target_label: str,
    target_description: str,
    cache_dir: str,
    use_cache: bool = True,
    reasoning_fn_name: str = "alignment_reasoning_v5",
):
    source_parent = source_parent or ""
    target_parent = target_parent or ""

    prompt = PROMPT_TEMPLATES[reasoning_fn_name].format(
        sp_label=source_parent,
        s_label=source_label,
        sd=source_description or "",
        tp_label=target_parent,
        t_label=target_label,
        td=target_description or "",
    )

    if use_cache:
        cache = load_cache(cache_dir, reasoning_fn_name)
        if prompt in cache:
            reasoning = cache[prompt]
            decision = check_alignment_decision(
                client, source_label, target_label, reasoning, cache_dir, use_cache
            )
            return reasoning, decision

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=2048,
    )
    content = response.choices[0].message.content.strip()
    reasoning = extract_analysis(content) or ""

    if use_cache:
        cache = load_cache(cache_dir, reasoning_fn_name)
        cache[prompt] = reasoning
        save_cache(cache_dir, reasoning_fn_name, cache)

    decision = check_alignment_decision(
        client, source_label, target_label, reasoning, cache_dir, use_cache
    )
    return reasoning, decision

def climb_sic_hierarchy(
    client: OpenAI,
    source_code: str,
    source_label: str,
    source_parent: str,
    source_description: str,
    initial_sic_code: str,
    sic_taxonomy: dict,
    cache_dir: str,
    use_cache: bool,
):
    results = []
    current_code = initial_sic_code
    while current_code:
        node = find_node_by_code(sic_taxonomy, current_code)
        if not node:
            break

        target_label = node["label"]
        target_parent_code = node.get("parent_code", "")
        target_parent_label = sic_taxonomy.get(target_parent_code, {}).get("label", "")
        target_description = ""

        reasoning, decision = check_alignment_reasoning(
            client,
            source_parent,
            source_label,
            source_description,
            target_parent_label,
            target_label,
            target_description,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )

        results.append(
            {
                "source_code": source_code,
                "source_label": source_label,
                "target_code": current_code,
                "target_label": target_label,
                "relation": decision,
                "reasoning": reasoning,
            }
        )

        if decision != "is_sup":
            break
        current_code = target_parent_code

    return results

def resolve_alignment_conflicts_and_matches(
    client: OpenAI,
    topk_alignment_data: dict,
    sic_taxonomy: dict,
    cpc_taxonomy: dict,
    output_folder: str,
    cache_dir: str,
    use_cache: bool = True,
    run_tag: str | None = None,
):
    os.makedirs(output_folder, exist_ok=True)

    resolved_all = {}
    resolved_equiv_sub = {}
    skip_descendants_equiv_sub = set()

    for sic_code, info in topk_alignment_data.items():
        if info.get("target_level", 0) == 0:
            continue

        matches = info.get("top_matches", [])
        root_to_best = {}
        for match in matches:
            root = get_root_ancestor_code(cpc_taxonomy, match["source_code"])
            level = get_level(cpc_taxonomy, match["source_code"])
            if (root not in root_to_best) or (
                level < get_level(cpc_taxonomy, root_to_best[root]["source_code"])
            ):
                root_to_best[root] = match

        all_results = []
        equiv_sub_results = []

        for match in sorted(root_to_best.values(), key=lambda m: get_level(cpc_taxonomy, m["source_code"])):
            source_code = match["source_code"]

            if any(source_code.startswith(parent_code) for parent_code in skip_descendants_equiv_sub):
                all_results.append(
                    {**match, "relation": "not_evaluated", "reasoning": "ancestor is aligned"}
                )
                continue

            source_label = match["source_label"]
            source_parent, _, _ = get_context_recursive(cpc_taxonomy, source_code)
            source_description = ""

            print(f"[Stage2] evaluating {source_code} → {sic_code}")
            results = climb_sic_hierarchy(
                client,
                source_code,
                source_label,
                source_parent,
                source_description,
                sic_code,
                sic_taxonomy,
                cache_dir,
                use_cache,
            )
            all_results.extend(results)

            for r in results:
                if r["relation"] in {"equivalent", "is_sub"}:
                    equiv_sub_results.append(r)
                    skip_descendants_equiv_sub.add(source_code)
                if r["relation"] != "is_sup":
                    break

        resolved_all[sic_code] = all_results
        if equiv_sub_results:
            resolved_equiv_sub[sic_code] = equiv_sub_results

    tag = run_tag or datetime.now().strftime("%Y%m%d-%H%M%S")
    out_all = os.path.join(output_folder, f"gpt_decisions_all_{tag}.json")
    out_equiv = os.path.join(output_folder, f"gpt_decisions_equiv_{tag}.json")

    with open(out_all, "w", encoding="utf-8") as f:
        json.dump(resolved_all, f, indent=4)
    with open(out_equiv, "w", encoding="utf-8") as f:
        json.dump(resolved_equiv_sub, f, indent=4)

    print(f"[Stage2] Saved: {out_all}")
    print(f"[Stage2] Saved: {out_equiv}")
    return {"all": out_all, "equiv": out_equiv}

def run_stage2(
    topk_alignment_json: str,
    sic_taxonomy_path: str,
    cpc_taxonomy_path: str,
    output_dir: str,
    cache_dir: str = "cache/alignment_with_reasoning",
    use_cache: bool = True,
    run_tag: str | None = None,
) -> dict:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key)

    with open(sic_taxonomy_path, "r", encoding="utf-8") as f:
        sic_taxonomy = json.load(f)
    with open(cpc_taxonomy_path, "r", encoding="utf-8") as f:
        cpc_taxonomy = json.load(f)
    with open(topk_alignment_json, "r", encoding="utf-8") as f:
        topk_alignment_data = json.load(f)

    return resolve_alignment_conflicts_and_matches(
        client=client,
        topk_alignment_data=topk_alignment_data,
        sic_taxonomy=sic_taxonomy,
        cpc_taxonomy=cpc_taxonomy,
        output_folder=output_dir,
        cache_dir=cache_dir,
        use_cache=use_cache,
        run_tag=run_tag,
    )

def _parse_args():
    p = argparse.ArgumentParser(description="Stage 2: LLM-guided relation inference")
    p.add_argument("--topk_json", required=True, help="Path to Stage-1 output JSON")
    p.add_argument("--sic", required=True, help="Path to SIC taxonomy JSON")
    p.add_argument("--cpc", required=True, help="Path to CPC taxonomy JSON")
    p.add_argument("--out_dir", required=True, help="Output directory for decisions")
    p.add_argument("--cache_dir", default="cache/alignment_with_reasoning", help="Cache directory")
    p.add_argument("--no_cache", action="store_true", help="Disable prompt/result caching")
    p.add_argument("--run_tag", default=None, help="Optional run tag for filenames")
    return p.parse_args()

if __name__ == "__main__":
    args = _parse_args()
    run_stage2(
        topk_alignment_json=args.topk_json,
        sic_taxonomy_path=args.sic,
        cpc_taxonomy_path=args.cpc,
        output_dir=args.out_dir,
        cache_dir=args.cache_dir,
        use_cache=(not args.no_cache),
        run_tag=args.run_tag,
    )
