"""
Paired statistics: baseline vs augmented per-class F1, per subgroup.

For each subgroup (small / augmented, small / not-augmented,
large / not-augmented) this reports, on the paired per-class F1 values:

  - n classes
  - median / mean baseline F1, median / mean augmented F1
  - median delta and mean delta (augmented - baseline)
  - #improved / #regressed / #unchanged classes
  - Wilcoxon signed-rank test statistic + p-value (two-sided)
  - rank-biserial correlation (RBC) and common-language effect size (CLES)
  - sign-test p-value (two-sided) as a symmetry-free robustness check

The data is PAIRED: every class has both a baseline and an augmented F1, so
the Wilcoxon signed-rank test is the appropriate non-parametric check of
"did augmentation shift the per-class F1?".

The test uses pingouin.wilcoxon, which returns the W statistic, the two-sided
p-value, AND two effect sizes in one call: the matched-pairs rank-biserial
correlation (RBC, in [-1, 1]) and the common-language effect size (CLES). This
avoids hand-computing the effect size (scipy.stats.wilcoxon returns no effect
size). Zero differences are dropped internally; n_nonzero is reported.

The Wilcoxon test assumes the paired differences are SYMMETRIC about the
We also run the SIGN TEST (exact two-sided binomial on #improved vs
#regressed), which makes no symmetry assumption and uses only the direction of
each change. Agreement between the two strengthens the conclusion.

Input
- classes_details_with_metrics_top3.json

Output
- printed table (stdout)
- output/eval_report/stats_subgroup_f1.json
- output/eval_report/stats_subgroup_f1.csv
"""

import csv
import json
import os

import numpy as np
import pingouin as pg
from scipy.stats import binomtest


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
INPUT_JSON = "data/classification_data/classes_details_with_metrics_top3.json"
OUTPUT_JSON = "outputs/eval_report/stats_subgroup_f1.json"
OUTPUT_CSV = "outputs/eval_report/stats_subgroup_f1.csv"

SUBGROUP_ORDER = [
    "small / augmented",
    "small / not-augmented",
    "large / not-augmented",
]

EPS = 1e-12              # |delta| <= EPS counts as "unchanged"


# ----------------------------------------------------------------------
# Wilcoxon signed-rank test + effect sizes via pingouin
# ----------------------------------------------------------------------
def paired_wilcoxon(aug, base):
    """Two-sided Wilcoxon signed-rank test on paired per-class F1.

    Uses pingouin.wilcoxon, which returns the W statistic, the two-sided
    p-value, the matched-pairs rank-biserial correlation (RBC) and the
    common-language effect size (CLES) in a single call -- no manual
    effect-size computation required.

    Returns (statistic_W, p_value, rbc, cles, n_nonzero). RBC is in [-1, 1]:
    +1 = every class improved, -1 = every class regressed, 0 = balanced.
    """
    aug = np.asarray(aug, dtype=float)
    base = np.asarray(base, dtype=float)
    n_nz = int(np.sum(np.abs(aug - base) > EPS))
    if n_nz == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0

    res = pg.wilcoxon(aug, base, alternative="two-sided")
    return (float(res["W_val"].iloc[0]),
            float(res["p_val"].iloc[0]),
            float(res["RBC"].iloc[0]),
            float(res["CLES"].iloc[0]),
            n_nz)


# ----------------------------------------------------------------------
# Sign test (symmetry-free robustness check) via scipy
# ----------------------------------------------------------------------
def sign_test(n_improved, n_regressed):
    """Two-sided exact sign test on #improved vs #regressed classes.

    Unlike Wilcoxon, the sign test makes NO symmetry assumption about the paired
    differences -- it uses only the DIRECTION of each change -- so it is the
    robust fallback when ΔF1 is skewed. Ties/zeros are excluded.

    The sign test has no rank-based effect size (RBC needs magnitudes, which
    it discards); its natural effect size is the proportion improved,
    p = n_improved / (n_improved + n_regressed), with a Clopper-Pearson 95%
    CI. Both come from the same binomtest call.

    Returns (p_value, n_effective, prop_improved, ci_low, ci_high).
    """
    n_eff = n_improved + n_regressed
    if n_eff == 0:
        return float("nan"), 0, float("nan"), float("nan"), float("nan")
    res = binomtest(n_improved, n_eff, 0.5, alternative="two-sided")
    ci = res.proportion_ci(confidence_level=0.95, method="exact")
    return (float(res.pvalue), int(n_eff),
            float(n_improved / n_eff), float(ci.low), float(ci.high))


# ----------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------
def per_subgroup_stats(classes):
    by_sg = {}
    for c in classes:
        by_sg.setdefault(c["subgroup"], []).append(c)

    rows = []
    for sg in [s for s in SUBGROUP_ORDER if s in by_sg] + \
              [s for s in by_sg if s not in SUBGROUP_ORDER]:
        cs = by_sg[sg]
        base = np.array([c["baseline_metrics"]["f1"] for c in cs], dtype=float)
        aug = np.array([c["augmented_metrics"]["f1"] for c in cs], dtype=float)
        delta = aug - base

        n_imp = int(np.sum(delta > EPS))
        n_reg = int(np.sum(delta < -EPS))
        n_unch = int(np.sum(np.abs(delta) <= EPS))

        W, p, r_rb, cles, n_nz = paired_wilcoxon(aug, base)
        sign_p, sign_n, prop_imp, ci_lo, ci_hi = sign_test(n_imp, n_reg)

        rows.append({
            "subgroup": sg,
            "n": len(cs),
            "baseline_median": float(np.median(base)),
            "baseline_mean": float(np.mean(base)),
            "augmented_median": float(np.median(aug)),
            "augmented_mean": float(np.mean(aug)),
            "median_delta": float(np.median(delta)),
            "mean_delta": float(np.mean(delta)),
            "n_improved": n_imp,
            "n_regressed": n_reg,
            "n_unchanged": n_unch,
            "wilcoxon_W": float(W),
            "wilcoxon_p": float(p),
            "wilcoxon_n_nonzero": int(n_nz),
            "rank_biserial_r": float(r_rb),
            "cles": float(cles),
            "sign_test_p": float(sign_p),
            "sign_test_n": int(sign_n),
            "prop_improved": float(prop_imp),
            "prop_improved_ci95_low": float(ci_lo),
            "prop_improved_ci95_high": float(ci_hi),
        })
    return rows


# ----------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------
def print_table(rows):
    print()
    hdr = (f"{'subgroup':<24}{'n':>4}{'d-med':>9}{'imp/reg/eq':>13}"
           f"{'Wilcoxon p':>13}{'r_rb':>8}{'CLES':>8}"
           f"{'Sign p':>11}{'prop_imp (95% CI)':>22}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        sig = "*" if (r["wilcoxon_p"] == r["wilcoxon_p"]
                      and r["wilcoxon_p"] < 0.05) else " "
        ssig = "*" if (r["sign_test_p"] == r["sign_test_p"]
                       and r["sign_test_p"] < 0.05) else " "
        ireg = f"{r['n_improved']}/{r['n_regressed']}/{r['n_unchanged']}"
        pstr = ("nan" if r["wilcoxon_p"] != r["wilcoxon_p"]
                else f"{r['wilcoxon_p']:.4f}{sig}")
        rstr = ("nan" if r["rank_biserial_r"] != r["rank_biserial_r"]
                else f"{r['rank_biserial_r']:>+.3f}")
        cstr = ("nan" if r["cles"] != r["cles"]
                else f"{r['cles']:>.3f}")
        spstr = ("nan" if r["sign_test_p"] != r["sign_test_p"]
                 else f"{r['sign_test_p']:.4f}{ssig}")
        propstr = ("nan" if r["prop_improved"] != r["prop_improved"]
                   else f"{r['prop_improved']:.3f} "
                        f"[{r['prop_improved_ci95_low']:.2f},"
                        f"{r['prop_improved_ci95_high']:.2f}]")
        print(f"{r['subgroup']:<24}{r['n']:>4}"
              f"{r['median_delta']:>+9.3f}"
              f"{ireg:>13}{pstr:>13}{rstr:>8}{cstr:>8}"
              f"{spstr:>11}{propstr:>22}")
    print("\n(d-med = median(augmented - baseline))")
    print("* p < 0.05  (Wilcoxon = two-sided signed-rank; Sign = two-sided "
          "exact binomial)")
    print("r_rb = Wilcoxon matched-pairs rank-biserial correlation "
          "(+1 all improved, -1 all regressed)")
    print("CLES = common-language effect size "
          "(P that a class's augmented F1 > its baseline F1)")
    print("prop_imp = sign-test effect size = #improved/(#improved+#regressed)"
          ", with Clopper-Pearson 95% CI")


def main():
    print(f"Loading {INPUT_JSON}")
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"  {len(data['classes'])} class records")

    rows = per_subgroup_stats(data["classes"])
    print_table(rows)

    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {OUTPUT_JSON}")
    print(f"Wrote {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
