import csv
import json
import os

import numpy as np
from scipy.stats import binomtest, rankdata, wilcoxon

INPUT_JSON = "data/classification_data/classes_details_with_metrics_top3.json"
OUTPUT_JSON = "outputs/eval_report/stats_subgroup_f1.json"
OUTPUT_CSV = "outputs/eval_report/stats_subgroup_f1.csv"
SUBGROUP_ORDER = ["small / augmented", "large / not-augmented"]


def paired_stats(aug, base):
    d = aug - base
    # ties are excluded from the sign test
    nz = d[d != 0]
    n_imp, n_reg = int((nz > 0).sum()), int((nz < 0).sum())
    ranks = rankdata(np.abs(nz))
    r_rb = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()) if len(nz) else float("nan")
    p = float(wilcoxon(aug, base).pvalue) if len(nz) else float("nan")
    sign = binomtest(n_imp, n_imp + n_reg) if len(nz) else None
    ci = sign.proportion_ci(method="exact") if sign else None
    return {
        "mean_delta": float(d.mean()),
        "median_delta": float(np.median(d)),
        "n_improved": n_imp,
        "n_regressed": n_reg,
        "n_unchanged": int((d == 0).sum()),
        "wilcoxon_p": p,
        "rank_biserial_r": r_rb,
        "sign_test_p": float(sign.pvalue) if sign else float("nan"),
        "sign_test_n": n_imp + n_reg,
        "prop_improved": n_imp / (n_imp + n_reg) if len(nz) else float("nan"),
        "prop_improved_ci95_low": float(ci.low) if ci else float("nan"),
        "prop_improved_ci95_high": float(ci.high) if ci else float("nan"),
    }


def per_subgroup_stats(classes):
    rows = []
    for sg in SUBGROUP_ORDER:
        cs = [c for c in classes if c["subgroup"] == sg]
        if not cs:
            continue
        # per-class F1 averaged over seeds 42-44
        base = np.array([c["baseline_metrics"]["f1"] for c in cs], dtype=float)
        aug = np.array([c["augmented_metrics"]["f1"] for c in cs], dtype=float)
        row = {
            "subgroup": sg,
            "n": len(cs),
            "baseline_mean": float(base.mean()),
            "augmented_mean": float(aug.mean()),
            "baseline_median": float(np.median(base)),
            "augmented_median": float(np.median(aug)),
            "baseline_q1": float(np.percentile(base, 25)),
            "baseline_q3": float(np.percentile(base, 75)),
            "augmented_q1": float(np.percentile(aug, 25)),
            "augmented_q3": float(np.percentile(aug, 75)),
        }
        row.update(paired_stats(aug, base))
        rows.append(row)
    return rows


def print_table(rows):
    print(f"\n{'subgroup':<24}{'n':>4}{'mean B':>9}{'mean A':>9}{'delta':>9}{'imp/reg/eq':>13}"
          f"{'Wilcoxon p':>12}{'r_rb':>8}{'Sign p':>9}{'prop_imp (95% CI)':>22}")
    for r in rows:
        ireg = f"{r['n_improved']}/{r['n_regressed']}/{r['n_unchanged']}"
        prop = f"{r['prop_improved']:.3f} [{r['prop_improved_ci95_low']:.2f},{r['prop_improved_ci95_high']:.2f}]"
        print(f"{r['subgroup']:<24}{r['n']:>4}{r['baseline_mean']:>9.3f}{r['augmented_mean']:>9.3f}"
              f"{r['mean_delta']:>+9.3f}{ireg:>13}{r['wilcoxon_p']:>12.3f}{r['rank_biserial_r']:>8.3f}"
              f"{r['sign_test_p']:>9.3f}{prop:>22}")


def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = per_subgroup_stats(data["classes"])
    print_table(rows)
    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {OUTPUT_JSON}\nWrote {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
