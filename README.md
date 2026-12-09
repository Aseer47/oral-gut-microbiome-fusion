# Oral-Gut Microbiome Fusion

Interpretable ML framework for evaluating multi-site microbiome fusion using SHAP-based site-attribution analysis. Tests whether combining oral cavity and gut (stool) microbiome data from the same subjects reveals complementary biological signal beyond what accuracy scores can show.

## Key Findings (held-out analysis, version 0.2.0)

The numbers below come from the corrected pipeline, in which preprocessing and SHAP are computed inside cross-validation (5-fold, 5 repeats, 1000 permutations). The earlier in-sample numbers (58.1% and 60.7%) are kept in the bioRxiv preprint.

| Cohort | Label | n | Fused AUC | Oral share (stool share) | Permutation p |
|---|---|---|---|---|---|
| Ferretti 2018 | adult vs newborn | 44 | 0.994 | 57.3% (42.7%) | 0.978 |
| Brito 2016 | sex | 140 | 0.654 | 58.1% (41.9%) | 0.008 |
| HMP_2012 (independent check, tongue dorsum) | sex | 87 | 0.617 | 43.1% (56.9%) | 0.955 |

- In Ferretti, stool alone reaches near perfect AUC, and oral features still carry about 57% of SHAP importance, but this asymmetry is not statistically distinguishable from random feature-to-site assignment, and its bootstrap interval is wide.
- In Brito, oral features carry about 58% and the permutation p is small, but AUC is low (0.65), the result changes with the variance filter threshold (p = 0.076 at 1e-3), and it was not seen in HMP_2012.
- The two main cohorts use different labels, so they show that the workflow runs on different data, not that one finding replicates.
- Site share alone cannot separate complementary from redundant signal (see simulations in the protocol).

## Contents

```
├── microbiome_fusion_replication.ipynb   # Protocol notebook (v0.2.0): full workflow, three cohorts, runs in about 5 minutes
├── microbiome_site_attribution.py        # Standalone reusable Python tool
├── example_usage.py                      # Minimal usage example for the tool
├── run_label_shuffle.py                  # 1000 label shuffles (Section E1)
├── classifier_comparison.py              # Classifier comparison incl. tuned models (Table 2)
├── transfer_check.py                     # Brito model applied to HMP_2012
├── benchmark_synthetic.py                # Synthetic benchmark with known signal (Table 5)
├── setup.py                              # pip-installable package setup
├── requirements.txt, environment.yml     # tested Python environment
├── environment_R.txt, fetch_cohort.R     # R environment and data download script
├── data/                                 # example input CSVs and sample manifests
├── README_tool.md                        # Tool-specific documentation
├── results/                              # Tables from the scripts (label shuffling, classifiers, transfer, synthetic benchmark)
├── legacy_preprint/                      # Preprint notebook and outputs (in-sample); not part of the protocol
└── README.md
```

## Data

Public shotgun metagenomic datasets from the [`curatedMetagenomicData`](https://bioconductor.org/packages/release/data/experiment/html/curatedMetagenomicData.html) Bioconductor package (version 3.10.0, MetaPhlAn 3 profiles). No new data was collected. The exact samples used are listed in `data/*_sample_manifest.csv` (with NCBI accessions).

| Cohort | Source (PMID) | n | Task |
|---|---|---|---|
| Ferretti 2018 | 30001516 | 44 matched stool + oral subjects | Adult vs. newborn |
| Brito 2016 | 27409808 | 140 matched stool + oral subjects | Sex |
| HMP 2012 | 22699609 | 87 matched stool + tongue dorsum subjects | Sex (independent check) |

## Reusable Tool

The site-attribution method is available as a standalone Python tool, installable directly from this repo:

```bash
pip install git+https://github.com/Aseer47/oral-gut-microbiome-fusion
```

```python
from microbiome_site_attribution import build_fused_matrix, site_attribution_score

X_raw = build_fused_matrix({"stool": stool_df, "oralcavity": oral_df}, apply_clr=False, apply_variance_filter=False)
result = site_attribution_score(X_raw, y, site_prefixes={"stool": "stool__", "oralcavity": "oralcavity__"})
print(result.summary())
result.plot()
```

See [`README_tool.md`](README_tool.md) for full documentation.

## Methods Summary

- Per-site low-variance filter and CLR, fitted on training subjects only (inside each fold)
- Random Forest (also logistic regression and XGBoost in the protocol comparison), 5-fold stratified cross-validation repeated 5 times
- SHAP site attribution on held-out subjects (`TreeExplainer`), with a feature-to-site permutation test (1000 permutations, +1 corrected p)
- Robustness: label shuffling null, bootstrap with refitting, preprocessing and seed sensitivity, simulations with known site structure

## Citation

Ruthbah CA, Sadi TH, Jahan NES, Adib ANMT (2026). Interpretable Machine Learning Reveals Complementary Age-Related Signatures in the Oral and Gut Microbiome. bioRxiv. https://doi.org/10.64898/2026.09.09.750358
