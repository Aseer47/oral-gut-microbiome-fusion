"""
run_label_shuffle.py
====================
Label-shuffle null with 1000 shuffles for one cohort. In every shuffle the whole
pipeline (fold-wise preprocessing, Random Forest, held-out SHAP) is refitted
on shuffled labels. About 2 seconds per shuffle on 2 CPU cores.

Usage:  python run_label_shuffle.py ferretti [n_shuffles]
        (cohort = prefix of the files in data/: ferretti, brito or hmp)
Writes results/label_shuffle_<cohort>.csv
"""
import sys, os
import pandas as pd
from microbiome_site_attribution import build_fused_matrix, label_permutation_null

cohort = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
P = {"stool": "stool__", "oralcavity": "oralcavity__"}
stool = pd.read_csv(f"data/{cohort}_stool_abundance.csv", index_col=0)
oral = pd.read_csv(f"data/{cohort}_oral_abundance.csv", index_col=0)
y = pd.read_csv(f"data/{cohort}_labels.csv", index_col=0)["label"]
X = build_fused_matrix({"stool": stool, "oralcavity": oral}, apply_clr=False, apply_variance_filter=False)
res = label_permutation_null(X, y, P, n_permutations=n, n_jobs=1)
os.makedirs("results", exist_ok=True)
res.to_csv(f"results/label_shuffle_{cohort}.csv", index=False)
print(cohort, "mean AUC %.3f, max %.3f" % (res.auc.mean(), res.auc.max()))
