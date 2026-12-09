"""
transfer_check.py
=================
Independent test of the sex model: train a Random Forest on the whole Brito cohort
(preprocessing fitted on Brito only) and score the HMP_2012 subjects (tongue dorsum and
stool), using the taxa found in both cohorts. Reports the AUC for stool, oral and fused
features. Writes results/transfer_brito_to_hmp.csv   (runs in under a minute)
"""
import os
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from microbiome_site_attribution import build_fused_matrix, SitePreprocessor

def load(c):
    s = pd.read_csv(f"data/{c}_stool_abundance.csv", index_col=0); o = pd.read_csv(f"data/{c}_oral_abundance.csv", index_col=0)
    y = pd.read_csv(f"data/{c}_labels.csv", index_col=0)["label"]
    return s, o, y

sb, ob, yb = load("brito"); sh, oh, yh = load("hmp")
shared = {"stool": sorted(set(sb.columns) & set(sh.columns)), "oralcavity": sorted(set(ob.columns) & set(oh.columns))}
Xb = build_fused_matrix({"stool": sb[shared["stool"]], "oralcavity": ob[shared["oralcavity"]]}, apply_clr=False, apply_variance_filter=False)
Xh = build_fused_matrix({"stool": sh[shared["stool"]], "oralcavity": oh[shared["oralcavity"]]}, apply_clr=False, apply_variance_filter=False)
yb, yh = yb.loc[Xb.index], yh.loc[Xh.index]
rows = []
for cond, prefixes in [("stool", ["stool__"]), ("oralcavity", ["oralcavity__"]), ("stool+oralcavity", ["stool__", "oralcavity__"])]:
    cols = [c for c in Xb.columns if any(c.startswith(p) for p in prefixes)]
    prep = SitePreprocessor().fit(Xb[cols])
    Tb = prep.transform(Xb[cols]); Th = prep.transform(Xh[cols]).reindex(columns=Tb.columns).fillna(0)
    m = RandomForestClassifier(500, random_state=0, n_jobs=2).fit(Tb, yb)
    rows.append(dict(condition=cond, auc_on_hmp=roc_auc_score(yh, m.predict_proba(Th)[:, 1]), n_train=len(yb), n_test=len(yh),
                     shared_stool=len(shared["stool"]), shared_oral=len(shared["oralcavity"])))
    print(rows[-1])
os.makedirs("results", exist_ok=True)
pd.DataFrame(rows).to_csv("results/transfer_brito_to_hmp.csv", index=False)
