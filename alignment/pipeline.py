import os, json, argparse, datetime as dt, subprocess, sys
from pathlib import Path
from get_alignments.s1_run_alignments import run_stage1
from get_alignments.s2_llm_reasoning import run_stage2
from get_non_alignments.s3_find_unaligned import run_find_unaligned


def mk_run_dir(base_out, tag):
    ts = dt.datetime.utcnow().strftime("%Y%m%d-%H%M%SZ")
    rd = os.path.join(base_out, f"run_{ts}_{tag}")
    os.makedirs(rd, exist_ok=True)
    return rd

def load_manifest(run_dir):
    p = os.path.join(run_dir, "manifest.json")
    return json.load(open(p)) if os.path.exists(p) else {}

def save_manifest(run_dir, manifest):
    p = os.path.join(run_dir, "manifest.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[pipeline] manifest saved → {p}")


def cmd_stage1(args):
    run_dir = mk_run_dir(args.outdir, args.tag)
    man = {"run_dir": run_dir}

    s1_dir = os.path.join(run_dir, "stage1")
    os.makedirs(s1_dir, exist_ok=True)

    s1_out = run_stage1(
        source_path=args.cpc_taxonomy,
        target_path=args.sic_taxonomy,
        embedding_type=args.embed_type,
        model_name=args.embed_model,
        sim_threshold=args.sim_th,
        top_k=args.top_k,
        use_hierarchy=args.use_hierarchy,
        output_dir=s1_dir,
        run_tag=args.tag,
    )
    man["stage1"] = {"output": s1_out}
    save_manifest(run_dir, man)
    print(f"[pipeline] Stage 1 complete → {s1_out}")


def cmd_stage2(args):
    run_dir = Path(args.run_dir)
    man_path = run_dir / "manifest.json"
    man = json.loads(man_path.read_text())

    if "stage4" in man:
        s1_out = man["stage4"]["extended_alignments"]
        existing = list(run_dir.glob("stage2_after_fallback_round*/gpt_decisions_equiv_exp.json"))
        round_id = len(existing) + 1
        out_dir = run_dir / f"stage2_after_fallback_round{round_id}"
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{args.tag or ''}_after_fallback_r{round_id}".strip("_")
        print(f"[Stage 2] Using latest Stage 4 extended alignments as input.")
    else:
        s1_out = man["stage1"]["output"]
        existing = list(run_dir.glob("stage2_round*/gpt_decisions_equiv_exp.json"))
        round_id = len(existing) + 1
        out_dir = run_dir / f"stage2_round{round_id}"
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{args.tag}_r{round_id}"
        print(f"[Stage 2] Using Stage 1 alignments as input.")

    s2_info = run_stage2(
        topk_alignment_json=s1_out,
        sic_taxonomy_path=args.sic_taxonomy,
        cpc_taxonomy_path=args.cpc_taxonomy,
        output_dir=str(out_dir),
        cache_dir="cache/alignment_with_reasoning",
        use_cache=args.use_cache,
        run_tag=tag,
    )

    if "stage4" in man:
        man["stage2_after_fallback"] = {
            "round": round_id,
            "all": str(Path(s2_info["all"])),
            "equiv": str(Path(s2_info["equiv"]))
        }
    else:
        man["stage2"] = {
            "round": round_id,
            "all": str(Path(s2_info["all"])),
            "equiv": str(Path(s2_info["equiv"]))
        }

    man_path.write_text(json.dumps(man, indent=2))
    print(f"[Stage 2] Done. Outputs saved in {out_dir}")


def cmd_stage3(args):
    run_dir = Path(args.run_dir)
    man_path = run_dir / "manifest.json"
    man = json.loads(man_path.read_text())

    if "stage2_after_fallback" in man:
        s2_equiv = man["stage2_after_fallback"]["equiv"]
        round_id = man["stage2_after_fallback"].get("round", "?")
        print(f"[Stage 3] Using Stage 2-after-fallback outputs (round {round_id}).")
    elif "stage2" in man:
        s2_equiv = man["stage2"]["equiv"]
        round_id = man["stage2"].get("round", "?")
        print(f"[Stage 3] Using Stage 2 outputs (round {round_id}).")
    else:
        raise RuntimeError("Stage 3 cannot find Stage 2 results in manifest.")

    existing = list(run_dir.glob("stage3_unaligned_cpc_leaves_round*.json"))
    round_id = len(existing) + 1

    out_path = run_dir / f"stage3_unaligned_cpc_leaves_round{round_id}.json"

    run_find_unaligned(
        aligned_path=s2_equiv,
        cpc_path=args.cpc_taxonomy,
        out_path=str(out_path),
    )

    man["stage3"] = {
        "unaligned_cpc": str(out_path),
        "round": round_id
    }
    man_path.write_text(json.dumps(man, indent=2))
    print(f"[Stage 3] Done. Unaligned CPC leaves written to {out_path}")


def cmd_stage4(args):

    run_dir = Path(args.run_dir)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())

    unaligned_cpc_path = manifest.get("stage3", {}).get("unaligned_cpc")
    if not unaligned_cpc_path:
        raise RuntimeError("[Stage 4] No Stage 3 unaligned file found in manifest.")

    if "stage4" in manifest:
        base_alignments = manifest["stage4"]["extended_alignments"]
        print(f"[Stage 4] Continuing from previous extended alignments: {base_alignments}")
    else:
        base_alignments = manifest.get("stage1", {}).get("output")
        if not base_alignments:
            raise RuntimeError("[Stage 4] No Stage 1 alignments found in manifest.")
        print(f"[Stage 4] Starting fresh from Stage 1 alignments: {base_alignments}")

    existing = list(run_dir.glob("stage4_round*/extended_alignments.json"))
    round_id = len(existing) + 1

    stage4_dir = run_dir / f"stage4_round{round_id}"
    stage4_dir.mkdir(parents=True, exist_ok=True)

    filtered_cpc_out = stage4_dir / "filtered_cpc_unaligned.json"
    reverse_matches_out = stage4_dir / "reverse_matches.json"
    extended_alignments_out = stage4_dir / "extended_alignments.json"

    cmd = [
        sys.executable, "-m", "fallback.s4_fallback_reverse",
        "--unaligned_cpc_path", str(unaligned_cpc_path),
        "--sic_taxonomy_path", args.sic_taxonomy,
        "--cpc_taxonomy_path", args.cpc_taxonomy,
        "--stage1_alignments_path", str(base_alignments),
        "--embed_type", "sentence-transformer",
        "--embed_model", args.embed_model,
        "--sim_threshold", str(args.sim_th),
        "--top_k", str(args.top_k),
        "--filtered_cpc_out", str(filtered_cpc_out),
        "--reverse_matches_out", str(reverse_matches_out),
        "--extended_alignments_out", str(extended_alignments_out),
    ]

    print(f"[Stage 4] Round {round_id}, using base alignments: {base_alignments}")
    subprocess.run(cmd, check=True)

    manifest["stage4"] = {
        "round": round_id,
        "filtered_cpc": str(filtered_cpc_out),
        "reverse_matches": str(reverse_matches_out),
        "extended_alignments": str(extended_alignments_out),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[Stage 4] Done. Outputs saved in {stage4_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage-by-stage taxonomy alignment pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("stage1")
    s1.add_argument("--cpc_taxonomy", required=True)
    s1.add_argument("--sic_taxonomy", required=True)
    s1.add_argument("--outdir", required=True)
    s1.add_argument("--tag", default="exp")
    s1.add_argument("--embed_type", default="sentence-transformer")
    s1.add_argument("--embed_model", default="Qwen/Qwen3-Embedding-0.6B")
    s1.add_argument("--sim_th", type=float, default=0.5)
    s1.add_argument("--top_k", type=int, default=5)
    s1.add_argument("--use_hierarchy", action="store_true")
    s1.set_defaults(func=cmd_stage1)

    s2 = sub.add_parser("stage2")
    s2.add_argument("--run_dir", required=True)
    s2.add_argument("--cpc_taxonomy", required=True)
    s2.add_argument("--sic_taxonomy", required=True)
    s2.add_argument("--use_cache", action="store_true")
    s2.add_argument("--tag", default="exp")
    s2.set_defaults(func=cmd_stage2)

    s3 = sub.add_parser("stage3")
    s3.add_argument("--run_dir", required=True)
    s3.add_argument("--cpc_taxonomy", required=True)
    s3.set_defaults(func=cmd_stage3)

    f = sub.add_parser("stage4")
    f.add_argument("--run_dir", required=True)
    f.add_argument("--cpc_taxonomy", required=True)
    f.add_argument("--sic_taxonomy", required=True)
    f.add_argument("--embed_type", default="sentence-transformer")
    f.add_argument("--embed_model", default="Qwen/Qwen3-Embedding-0.6B")
    f.add_argument("--sim_th", type=float, default=0.0)
    f.add_argument("--top_k", type=int, default=3)
    f.add_argument("--use_hierarchy", action="store_true")
    f.set_defaults(func=cmd_stage4)

    args = ap.parse_args()
    args.func(args)
