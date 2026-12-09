# microbiome-site-attribution (v0.2.0)

A standalone Python tool for SHAP-based site-attribution analysis of paired multi-site microbiome data.

## What it does

A model is trained on the fused features of several body sites (for example stool and oral cavity). SHAP values are summed by site of origin, giving each site's share of the model's predictive importance. A permutation test asks whether the observed split differs from a random assignment of features to sites.

Version 0.2.0 computes preprocessing (low-variance filter and CLR) and SHAP **inside cross-validation**, so held-out subjects never influence feature selection or the explanation.

## Installation

```bash
pip install git+https://github.com/Aseer47/oral-gut-microbiome-fusion
```

or, to reproduce the tested environment:

```bash
git clone https://github.com/Aseer47/oral-gut-microbiome-fusion
cd oral-gut-microbiome-fusion
pip install -r requirements.txt
```

## Quick start

```python
import pandas as pd
from microbiome_site_attribution import build_fused_matrix, evaluate_conditions, site_attribution_score

stool_df = pd.read_csv("data/ferretti_stool_abundance.csv", index_col=0)   # rows = subjects, columns = taxa
oral_df  = pd.read_csv("data/ferretti_oral_abundance.csv", index_col=0)
y        = pd.read_csv("data/ferretti_labels.csv", index_col=0)["label"]  # 1 = positive class

P = {"stool": "stool__", "oralcavity": "oralcavity__"}
X_raw = build_fused_matrix({"stool": stool_df, "oralcavity": oral_df},
                           apply_clr=False, apply_variance_filter=False)   # raw values, preprocessing happens in each fold

print(evaluate_conditions(X_raw, y, P))          # held-out AUC: stool, oral, fused
result = site_attribution_score(X_raw, y, P)      # held-out SHAP, 1000 permutations
print(result.summary())
result.plot()
```

Input values are relative abundances in **percent** (rows sum to about 100), as delivered by curatedMetagenomicData. The default `min_variance=1e-4` and `pseudocount=1e-6` refer to that scale. If your data are fractions that sum to 1, scale them by 100 first or adjust both parameters.

## Key functions

| Function | Description |
|---|---|
| `build_fused_matrix()` | Intersects subjects, prefixes columns with the site name, optionally preprocesses (inspection only) |
| `SitePreprocessor` | scikit-learn transformer: per-site variance filter then CLR, fitted on training subjects only |
| `evaluate_conditions()` | Cross-validated AUC for each site and the fused matrix |
| `site_attribution_score()` | Held-out SHAP site shares and permutation test (`cv=None` gives the older in-sample, descriptive result) |
| `label_permutation_null()` | Refits the pipeline on shuffled labels |
| `bootstrap_refit()` | Bootstrap with refitting; AUC and site shares on out-of-bag subjects |
| `sensitivity_analysis()` | Repeats the analysis under other preprocessing settings or seeds |
| `compare_cohorts()` | Side-by-side bar chart across cohorts |

## Interpretation caution

The site share shows how much each site's features were used by the model. It does not by itself show that two sites carry complementary rather than redundant information: in simulations with a redundant second site, the split was also close to 50/50. Compare the share with the AUC of single-site and fused models, and see the protocol's limitations.

## Data and R script

`data/` holds the example input files for Ferretti et al. 2018 (n = 44), Brito et al. 2016 (n = 140) and HMP_2012 (n = 87, tongue dorsum and stool), plus a manifest of the exact samples used. `fetch_cohort.R` regenerates them from curatedMetagenomicData (see `environment_R.txt`).

## Requirements

See `requirements.txt` (tested versions) and `environment.yml`.
