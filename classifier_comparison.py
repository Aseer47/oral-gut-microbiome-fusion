"""
classifier_comparison.py
========================
Other classifiers and hyperparameter tuning, with preprocessing fitted inside every
training fold (SitePreprocessor).

Part 1: Random Forest, L1 logistic regression and XGBoost for stool, oral and fused
        features, 5-fold CV x 5 repeats, for the cohorts named on the command line.
Part 2: Nested cross-validation with hyperparameter tuning (inner 3-fold grid search,
        outer 5-fold) for RF, XGBoost, L2 logistic regression and an RBF SVM.

Usage:  python classifier_comparison.py brito ferretti     (about 15 minutes on 2 cores)
        python classifier_comparison.py brito tuned          (adds Part 2 for brito)
Writes results/classifier_comparison.csv and results/classifier_tuned_brito.csv
"""
import sys, os
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from microbiome_site_attribution import build_fused_matrix, SitePreprocessor

SITES = ["stool", "oralcavity"]


def load(cohort):
    stool = pd.read_csv(f"data/{cohort}_stool_abundance.csv", index_col=0)
    oral = pd.read_csv(f"data/{cohort}_oral_abundance.csv", index_col=0)
    y = pd.read_csv(f"data/{cohort}_labels.csv", index_col=0)["label"]
    X = build_fused_matrix({"stool": stool, "oralcavity": oral}, apply_clr=False, apply_variance_filter=False)
    return X, y.loc[X.index]


def conditions(X):
    cols = lambda s: [c for c in X.columns if c.startswith(s + "__")]
    return {"stool": X[cols("stool")], "oralcavity": X[cols("oralcavity")], "stool+oralcavity": X}


def models():
    return {
        "LogReg_L1": lambda: Pipeline([("s", StandardScaler()), ("c", LogisticRegression(penalty="l1", solver="liblinear", max_iter=2000, random_state=42))]),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=2),
        "XGBoost": lambda: XGBClassifier(n_estimators=200, max_depth=3, eval_metric="logloss", random_state=42, n_jobs=2),
    }


def part1(cohort):
    X, y = load(cohort)
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(X, y))
    rows = []
    for cond, Xc in conditions(X).items():
        for name, make in models().items():
            aucs = []
            for tr, te in splits:
                prep = SitePreprocessor().fit(Xc.iloc[tr])
                m = make().fit(prep.transform(Xc.iloc[tr]), y.iloc[tr])
                aucs.append(roc_auc_score(y.iloc[te], m.predict_proba(prep.transform(Xc.iloc[te]))[:, 1]))
            rows.append(dict(cohort=cohort, condition=cond, classifier=name, mean_auc=np.mean(aucs), sd_auc=np.std(aucs)))
            print(rows[-1], flush=True)
    return rows


def part2(cohort):
    X, y = load(cohort)
    rows = []
    for cond, Xc in conditions(X).items():
        sites = tuple(sorted({c.split("__")[0] for c in Xc.columns}, key=SITES.index))
        cfg = {
            "RF_tuned": (RandomForestClassifier(random_state=0, n_jobs=2), {"c__n_estimators": [300], "c__max_depth": [None, 5], "c__min_samples_leaf": [1, 3], "c__max_features": ["sqrt", 0.3]}),
            "XGB_tuned": (XGBClassifier(eval_metric="logloss", random_state=0, n_jobs=2), {"c__max_depth": [2, 3], "c__learning_rate": [0.03, 0.1], "c__n_estimators": [100, 300]}),
            "LogReg_L2_tuned": (Pipeline([("s", StandardScaler()), ("l", LogisticRegression(max_iter=5000))]), {"c__l__C": [0.001, 0.01, 0.1, 1]}),
            "SVM_rbf_tuned": (Pipeline([("s", StandardScaler()), ("l", SVC(kernel="rbf"))]), {"c__l__C": [0.1, 1, 10], "c__l__gamma": ["scale", 0.001]}),
        }
        for name, (est, grid) in cfg.items():
            aucs = []
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=11).split(Xc, y):
                pipe = Pipeline([("prep", SitePreprocessor()), ("c", est)])
                gs = GridSearchCV(pipe, grid, cv=StratifiedKFold(3, shuffle=True, random_state=5), scoring="roc_auc", n_jobs=2).fit(Xc.iloc[tr], y.iloc[tr])
                best = gs.best_estimator_
                score = best.predict_proba(Xc.iloc[te])[:, 1] if hasattr(best, "predict_proba") else best.decision_function(Xc.iloc[te])
                aucs.append(roc_auc_score(y.iloc[te], score))
            rows.append(dict(cohort=cohort, condition=cond, classifier=name, mean_auc=np.mean(aucs), sd_auc=np.std(aucs)))
            print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    args = sys.argv[1:]
    os.makedirs("results", exist_ok=True)
    cohorts = [a for a in args if a in ("ferretti", "brito", "hmp")]
    if cohorts:
        rows = sum((part1(c) for c in cohorts), [])
        pd.DataFrame(rows).to_csv("results/classifier_comparison.csv", index=False)
    if "tuned" in args:
        pd.DataFrame(part2("brito")).to_csv("results/classifier_tuned_brito.csv", index=False)
