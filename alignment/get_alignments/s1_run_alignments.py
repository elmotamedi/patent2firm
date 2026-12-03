import argparse
import json
import os
from datetime import datetime
from get_alignments.gen_alignments import load_embedding_model, run_alignment

def _shorten_model_name(name: str) -> str:
    short = name.split("/")[-1]
    return short.replace(".", "").replace(" ", "_")

def run_stage1(
    source_path: str,
    target_path: str,
    embedding_type: str = "sentence-transformer",
    model_name: str = "all-MiniLM-L6-v2",
    sim_threshold: float = 0.5,
    top_k: int = 5,
    use_hierarchy: bool = False,
    output_dir: str = "output/alignments",
    run_tag: str | None = None,
) -> str:
    os.makedirs(output_dir, exist_ok=True)

    tag = run_tag or datetime.now().strftime("%Y%m%d-%H%M%S")
    model_tag = _shorten_model_name(model_name)
    fname = f"alignments_{model_tag}_simth{int(sim_threshold*100)}_top{top_k}_{tag}.json"
    output_file = os.path.join(output_dir, fname)

    with open(source_path, "r", encoding="utf-8") as f:
        source_taxonomy = json.load(f)
    with open(target_path, "r", encoding="utf-8") as f:
        target_taxonomy = json.load(f)

    encode = load_embedding_model(embedding_type, model_name)
    run_alignment(
        source_taxonomy=source_taxonomy,
        target_taxonomy=target_taxonomy,
        encode=encode,
        sim_threshold=sim_threshold,
        k=top_k,
        output_file=output_file,
        use_hierarchy=use_hierarchy,
    )

    print(f"[Stage1] Wrote: {output_file}")
    return output_file

def _parse_args():
    p = argparse.ArgumentParser(description="Stage 1: embedding-based candidate retrieval")
    p.add_argument("--source", required=True, help="Path to source taxonomy JSON (e.g., CPC)")
    p.add_argument("--target", required=True, help="Path to target taxonomy JSON (e.g., SIC)")
    p.add_argument("--embedding_type", default="sentence-transformer", choices=["sentence-transformer", "bert"])
    p.add_argument("--model_name", default="all-MiniLM-L6-v2")
    p.add_argument("--sim_threshold", type=float, default=0.5)
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--use_hierarchy", action="store_true", help="Use enriched (parent/child) embeddings")
    p.add_argument("--output_dir", default="output/alignments")
    p.add_argument("--run_tag", default=None, help="Optional run tag to embed in filenames")
    return p.parse_args()

if __name__ == "__main__":
    args = _parse_args()
    run_stage1(
        source_path=args.source,
        target_path=args.target,
        embedding_type=args.embedding_type,
        model_name=args.model_name,
        sim_threshold=args.sim_threshold,
        top_k=args.top_k,
        use_hierarchy=args.use_hierarchy,
        output_dir=args.output_dir,
        run_tag=args.run_tag,
    )
