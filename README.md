# AugmentTaxo

Taxonomy-guided data augmentation for SIC business classification.

Small, under-performing SIC classes are augmented with **synthetic company
descriptions generated from an aligned CPC (patent) taxonomy**, to improve
classification of under-represented classes. This repository reproduces the
augmentation pipeline

> The CPC↔SIC alignment itself is produced elsewhere; here we *consume* it
> (`data/mapping_data/cpc_to_sic_map.json`) and apply it to augmentation.

---

## 1. Setup

```bash
# 1. Create a virtual environment
python -m venv .myenv

# 2. Activate it
#    Windows (PowerShell):
.myenv\Scripts\Activate.ps1
#    Linux/macOS:
source .myenv/bin/activate

# 3. Install dependencies
python -m pip install -r requirements.txt
```

**API key.** Step 2 (synthetic generation) calls an LLM via
[OpenRouter](https://openrouter.ai) through an OpenAI-compatible client. Obtain
a key from openrouter.ai and provide it as `OPENROUTER_API_KEY`, either in a
`.env` file in the repo root (recommended):

```
OPENROUTER_API_KEY=sk-or-...
```

or by exporting it in your shell:

```bash
# Windows (PowerShell):
$env:OPENROUTER_API_KEY = "sk-or-..."
# Linux/macOS:
export OPENROUTER_API_KEY="sk-or-..."
```

## 2. Data

Large and proprietary inputs are **not** shipped (they exceed GitHub's limit
and/or derive from CompanyWeb). See **`data/classification_data/README.txt`**
for the exact files, paths, and column schema to provide. Small inputs and all
generated artifacts under `outputs/` are included, so the pipeline can be
inspected and partially re-run without the raw corpora.

## 3. Run the pipeline

All scripts are run **from the repository root** and read/write relative paths.

```bash
python pipeline/1_select_targets.py        # select under-performing classes (F1 < 0.50)  -> outputs/1_targets/
python pipeline/2_generate_synthetic.py    # LLM-generate synthetic companies             -> outputs/2_synthetic/
python pipeline/3_analyze_targets.py       # per-class size/F1 analysis (subgroup CSV)     -> outputs/3_analysis/
python pipeline/4_merge_to_train.py        # flat-add 250 synthetic to small (<1000)       -> outputs/4_train/
python pipeline/5_remove_tiny_classes.py   # drop classes with < 5 test rows               -> outputs/5_clean/
```

Run order matters: 1 → 2 → 3 → 4 → 5. (Step 3 must precede step 4 so the
analysis CSV is annotated with the merge result.)

## 4. Evaluation & analysis

```bash
python analysis/stats_subgroup_f1.py   # paired baseline-vs-augmented per-class F1 stats, per subgroup
```

This reads the per-class F1 results of the baseline and augmented model runs from
`data/classification_data/classes_details_with_metrics_top3.json` (shipped) and,
for each subgroup (`small / augmented`, `small / not-augmented`,
`large / not-augmented`), reports the paired **Wilcoxon signed-rank** test with
its rank-biserial (RBC) and common-language (CLES) effect sizes, plus a two-sided
**sign test** as a symmetry-free robustness check. Results are printed as a table
and written to `output/eval_report/stats_subgroup_f1.json` and
`output/eval_report/stats_subgroup_f1.csv`.

---

## Reproducibility notes

This repository is built for open science. 

Synthetic generation is non-deterministic *by design*. The goal of step 2 is
   **data augmentation**, so it needs lexical and structural variety across the
   250 samples per class — `temperature=0.8` provides that diversity (greedy/low
   temperature would collapse the samples into near-duplicate boilerplate and add
   little new training signal). Combined with unseeded sampling and a hosted model
   (`gpt-4o-mini` via OpenRouter) that may change over time, re-running step 2
   therefore yields *different* text and cannot be made bit-for-bit reproducible.
   To keep the rest of the work reproducible regardless, we ship the exact
   `synthetic_companies.csv` we used under `outputs/2_synthetic/`, so every step
   after generation is fully reproducible.


## Repository layout

```
AugmentTaxo/
├── pipeline/      # steps 1–5: select → generate → analyze → merge → clean
├── analysis/      # stats_subgroup_f1.py: paired significance tests (Wilcoxon + sign test)
├── data/          # small inputs (shipped) + placeholders for large inputs
├── outputs/       # generated artifacts (shipped where small enough)
├── requirements.txt
└── .gitignore     # excludes *.parquet (large data) and outputs-2/ from version control
```