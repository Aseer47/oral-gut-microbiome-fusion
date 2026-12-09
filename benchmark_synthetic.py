"""
benchmark_synthetic.py
======================
Synthetic benchmark with a known ground truth, used to show what the SHAP
site share can and cannot distinguish. Four scenarios (100 subjects, 100 features
per site, 10 informative features per site, 10 random seeds each):

  stool_only     the label depends on a latent factor seen only in stool
  complementary  the label depends on two latent factors, one seen in stool and
                 a different one seen in the oral table
  redundant      the label depends on one latent factor seen in BOTH sites
  null           the label is random

Features are already Gaussian, so no CLR or variance filter is applied.
Run:  python benchmark_synthetic.py        (takes about 10 minutes on 2 cores)
Writes results/synthetic_benchmark.csv
"""
import numpy as np, pandas as pd
from microbiome_site_attribution import SitePreprocessor, evaluate_conditions, site_attribution_score

P = {"stool": "stool__", "oralcavity": "oralcavity__"}
IDENTITY = SitePreprocessor(apply_variance_filter=False, apply_clr=False)


def simulate(scenario, n=100, p=100, k=10, seed=0):
    r = np.random.RandomState(seed)
    z1, z2 = r.randn(n), r.randn(n)
    if scenario == "stool_only":
        latent, z_oral = z1, None
    elif scenario == "complementary":
        latent, z_oral = z1 + z2, z2
    elif scenario == "redundant":
        latent, z_oral = z1, z1
    else:
        latent, z_oral = None, None
    y = (r.rand(n) < 1 / (1 + np.exp(-2 * latent))).astype(int) if latent is not None else r.randint(0, 2, n)
    S, O = r.randn(n, p), r.randn(n, p)
    if scenario != "null":
        S[:, :k] += z1[:, None]
        if z_oral is not None:
            O[:, :k] += z_oral[:, None]
    ids = [f"s{i}" for i in range(n)]
    cols = [f"stool__f{i}" for i in range(p)] + [f"oralcavity__f{i}" for i in range(p)]
    return pd.DataFrame(np.hstack([S, O]), index=ids, columns=cols), pd.Series(y, index=ids)


if __name__ == "__main__":
    import os
    rows = []
    for scenario in ["stool_only", "complementary", "redundant", "null"]:
        for seed in range(10):
            X, y = simulate(scenario, seed=seed)
            auc = evaluate_conditions(X, y, P, n_repeats=1, random_state=seed, preprocessor=IDENTITY).set_index("condition")["mean_auc"]
            res = site_attribution_score(X, y, P, n_repeats=1, n_permutations=100, random_state=seed,
                                         preprocessor=IDENTITY, verbose=False)
            rows.append(dict(scenario=scenario, seed=seed, auc_stool=auc["stool"], auc_oral=auc["oralcavity"],
                             auc_fused=auc["stool+oralcavity"], oral_share=res.site_contribution_pct["oralcavity"],
                             p_value=res.p_value))
        print(scenario, "done", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/synthetic_benchmark.csv", index=False)
    print(df.groupby("scenario").agg(["mean", "std"]).round(3).to_string())
