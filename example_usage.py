"""
example_usage.py
================
Minimal example of microbiome_site_attribution.py (v0.2.0) on synthetic data.
Replace the data section with your own tables: one CSV per body site
(rows = subjects, columns = taxa, relative abundance in percent) and a 0/1 label.
"""
import numpy as np
import pandas as pd
from microbiome_site_attribution import build_fused_matrix, evaluate_conditions, site_attribution_score

rng = np.random.RandomState(42)
n_subjects, n_taxa = 100, 200
ids = [f"subject_{i}" for i in range(n_subjects)]
cols = [f"taxon_{i}" for i in range(n_taxa)]
y = pd.Series(rng.randint(0, 2, n_subjects), index=ids)

def make_site(signal):
    a = rng.dirichlet(np.ones(n_taxa), size=n_subjects) * 100          # percent, rows sum to 100
    a[:, :10] *= np.where(y.values[:, None] == 1, 1 + signal, 1.0)       # label-dependent taxa
    return pd.DataFrame(a / a.sum(axis=1, keepdims=True) * 100, index=ids, columns=cols)

stool_df, oral_df = make_site(50.0), make_site(0.0)                       # signal only in stool

P = {"stool": "stool__", "oralcavity": "oralcavity__"}
X_raw = build_fused_matrix({"stool": stool_df, "oralcavity": oral_df},
                           apply_clr=False, apply_variance_filter=False)
print(evaluate_conditions(X_raw, y, P, n_repeats=1))
result = site_attribution_score(X_raw, y, P, n_repeats=1, n_permutations=200)
print(result.summary())
