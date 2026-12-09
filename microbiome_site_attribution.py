"""
microbiome_site_attribution.py  (version 0.2.0)
===============================================
A standalone Python module for SHAP-based site-attribution analysis
of paired multi-site microbiome data.

This implements the site-contribution framework described in:

    Ruthbah, C.A., Sadi, T.H., Jahan, N.E.S., & Adib, A.N.M.T. (2026).
    Interpretable Machine Learning Reveals Complementary Age-Related
    Signatures in the Oral and Gut Microbiome. bioRxiv.
    https://doi.org/10.64898/2026.09.09.750358

The core idea: when a machine learning model is trained on features from
multiple body sites (e.g., stool and oral cavity), accuracy alone cannot
determine whether a second site carries complementary information or merely
repeats the first. This module uses SHAP (SHapley Additive exPlanations) to
attribute predictive importance to each site of origin within a single fused
model.

What changed in version 0.2.0
-----------------------------
* Preprocessing (low-variance filter and CLR) is now fitted on the training
  subjects of each cross-validation fold only (class SitePreprocessor), so no
  information from held-out subjects is used to choose features.
* SHAP values are computed on held-out subjects only (cv=5 by default),
  and the site split is averaged over repeated cross-validation.
* The permutation test uses 1000 permutations by default and reports a
  p-value with the +1 correction, (1 + k) / (1 + n_permutations).
* New helpers: evaluate_conditions(), label_permutation_null(),
  bootstrap_refit(), sensitivity_analysis().
* Passing cv=None reproduces the earlier in-sample behaviour (model fitted
  and explained on all subjects). This is descriptive only.

Quick start
-----------
    from microbiome_site_attribution import build_fused_matrix, site_attribution_score

    # Raw relative abundances, subjects as rows, one table per site
    X_raw = build_fused_matrix({"stool": stool_df, "oralcavity": oral_df},
                               apply_clr=False, apply_variance_filter=False)

    result = site_attribution_score(
        X_raw, y,
        site_prefixes={"stool": "stool__", "oralcavity": "oralcavity__"},
    )
    print(result.summary())
    result.plot()

Requirements
------------
    numpy, pandas, scikit-learn, shap, matplotlib (xgboost optional)
    Install: pip install -r requirements.txt
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional, List, Tuple

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

warnings.filterwarnings("ignore")

__version__ = "0.2.0"


# --------------------------------------------------------------------------
# Result object
# --------------------------------------------------------------------------

@dataclass
class SiteAttributionResult:
    """
    Holds the output of a site_attribution_score() call.

    Attributes
    ----------
    site_contribution_pct : dict
        Percentage of total mean absolute SHAP importance attributed to
        each site. Keys are site names, values are percentages (sum to 100).

    site_contribution_abs : dict
        Raw total mean absolute SHAP importance per site.

    p_value : float or None
        Permutation p-value for the site-contribution asymmetry, computed as
        (1 + k) / (1 + n_permutations), where k is the number of permutations
        whose largest site share is at least as large as the observed one.
        None if n_permutations=0.

    null_distribution : np.ndarray or None
        Largest-site-share values under the null (random feature-to-site
        reassignment). None if n_permutations=0.

    n_subjects : int
        Number of subjects.

    n_features_per_site : dict
        Number of features per site (features retained at least once).

    dominant_site : str
        The site with the highest SHAP contribution percentage.

    model_used : str
        The model class name used for SHAP computation.

    evaluation : str
        Description of how SHAP values were obtained.

    cv_auc_mean, cv_auc_sd : float or None
        Mean and standard deviation of the held-out AUC across folds
        (None when cv=None).

    fold_share_mean, fold_share_sd : dict or None
        Mean and standard deviation across folds of each site's percentage
        (None when cv=None).
    """
    site_contribution_pct: Dict[str, float]
    site_contribution_abs: Dict[str, float]
    p_value: Optional[float]
    null_distribution: Optional[np.ndarray]
    n_subjects: int
    n_features_per_site: Dict[str, int]
    dominant_site: str
    model_used: str
    evaluation: str = "in-sample (descriptive)"
    cv_auc_mean: Optional[float] = None
    cv_auc_sd: Optional[float] = None
    fold_share_mean: Optional[Dict[str, float]] = None
    fold_share_sd: Optional[Dict[str, float]] = None
    mean_abs_shap: Optional[pd.Series] = field(default=None, repr=False)
    _site_names: List[str] = field(default_factory=list, repr=False)

    def summary(self) -> str:
        """Return a human-readable text summary of the result."""
        lines = [
            "=" * 55,
            "  SHAP Site-Attribution Result",
            "=" * 55,
            f"  Subjects:    {self.n_subjects}",
            f"  Model:       {self.model_used}",
            f"  SHAP from:   {self.evaluation}",
        ]
        if self.cv_auc_mean is not None:
            lines.append(f"  Held-out AUC: {self.cv_auc_mean:.3f} +/- {self.cv_auc_sd:.3f}")
        lines += ["", "  Site contribution (% of total SHAP importance):"]
        for site, pct in self.site_contribution_pct.items():
            marker = " <-- dominant" if site == self.dominant_site else ""
            sd = ""
            if self.fold_share_sd is not None:
                sd = f" (fold SD {self.fold_share_sd[site]:.1f})"
            lines.append(f"    {site:<20s}: {pct:.1f}%{sd}{marker}")
        lines.append("")
        if self.p_value is not None:
            lines.append(f"  Permutation p-value: {self.p_value:.4f}")
            if self.p_value < 0.05:
                lines.append("  Interpretation: site-contribution asymmetry is")
                lines.append("  distinguishable from random feature-to-site")
                lines.append("  assignment (p < 0.05). This does not test accuracy.")
            else:
                lines.append("  Interpretation: site-contribution asymmetry is")
                lines.append("  not statistically significant at p < 0.05.")
                lines.append("  This does not show that the sites contribute")
                lines.append("  equally. It says the split is within what")
                lines.append("  random feature-to-site assignment can give.")
        else:
            lines.append("  Permutation test: not run (n_permutations=0)")
        lines.append("=" * 55)
        return "\n".join(lines)

    def plot(self,
             figsize: Tuple[int, int] = None,
             show_permutation: bool = True,
             save_path: Optional[str] = None):
        """
        Plot the site-contribution bar chart, and optionally the permutation
        null distribution alongside it.
        """
        show_perm = show_permutation and self.null_distribution is not None
        if figsize is None:
            figsize = (12, 4.5) if show_perm else (6, 4)
        if show_perm:
            fig, axes = plt.subplots(1, 2, figsize=figsize)
            ax_bar, ax_perm = axes[0], axes[1]
        else:
            fig, ax_bar = plt.subplots(figsize=figsize)

        sites = list(self.site_contribution_pct.keys())
        pcts = [self.site_contribution_pct[s] for s in sites]
        colors = ["#0072B2" if s != self.dominant_site else "#E69F00" for s in sites]
        ax_bar.bar(sites, pcts, color=colors)
        ax_bar.axhline(50, color="gray", linestyle="--", linewidth=1,
                       label="50% (equal contribution)")
        ax_bar.set_ylabel("% of total mean |SHAP value|")
        ax_bar.set_title(f"Site attribution (n = {self.n_subjects})")
        ax_bar.set_ylim(0, 100)
        ax_bar.legend(fontsize=8)

        if show_perm:
            max_pct = max(self.site_contribution_pct.values())
            ax_perm.hist(self.null_distribution, bins=20, color="gray",
                         edgecolor="black", alpha=0.7)
            ax_perm.axvline(max_pct, color="#D55E00", linestyle="--", linewidth=2,
                            label=f"Observed ({max_pct:.1f}%)")
            ax_perm.axvline(50, color="#0072B2", linestyle=":",
                            label="50% (no asymmetry)")
            ax_perm.set_title(f"Permutation null distribution\np = {self.p_value:.4f}")
            ax_perm.set_xlabel("Largest site share of SHAP importance (%)")
            ax_perm.set_ylabel("Count")
            ax_perm.legend(fontsize=8)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Figure saved to {save_path}")
        else:
            plt.show()


# --------------------------------------------------------------------------
# Preprocessing utilities
# --------------------------------------------------------------------------

def clr_transform(df: pd.DataFrame, pseudocount: float = 1e-6) -> pd.DataFrame:
    """
    Centered log-ratio (CLR) transformation of a compositional abundance
    table (subjects x taxa). A small pseudocount is added before the log to
    handle zeros. CLR is computed row by row, so it does not use information
    from other subjects.
    """
    df = df.copy() + pseudocount
    log_df = np.log(df)
    geometric_mean = log_df.mean(axis=1)
    return log_df.sub(geometric_mean, axis=0)


def filter_low_variance(df: pd.DataFrame,
                        min_variance: float = 1e-4) -> pd.DataFrame:
    """Remove taxa (columns) whose variance across subjects is below a threshold."""
    variances = df.var(axis=0)
    return df[variances[variances > min_variance].index]


def build_fused_matrix(
    site_tables: Dict[str, pd.DataFrame],
    apply_clr: bool = True,
    apply_variance_filter: bool = True,
    pseudocount: float = 1e-6,
    min_variance: float = 1e-4
) -> pd.DataFrame:
    """
    Build a fused feature matrix from per-site abundance tables.

    Only subjects present in ALL sites are kept, and column names are prefixed
    with the site name (for example "stool__taxon_A").

    For model evaluation, call this with apply_clr=False and
    apply_variance_filter=False to get the raw fused matrix, and let
    SitePreprocessor (or site_attribution_score) preprocess inside each fold.
    Preprocessing the full matrix here is suitable for inspection and plots
    only, because the variance filter then uses all subjects.
    """
    processed = {}
    for site, df in site_tables.items():
        if apply_variance_filter:
            df = filter_low_variance(df, min_variance)
        if apply_clr:
            df = clr_transform(df, pseudocount)
        processed[site] = df

    common_subjects = set(processed[list(processed.keys())[0]].index)
    for df in processed.values():
        common_subjects &= set(df.index)
    common_subjects = sorted(common_subjects)

    aligned = {site: df.loc[common_subjects].add_prefix(f"{site}__")
               for site, df in processed.items()}
    return pd.concat(aligned.values(), axis=1)


class SitePreprocessor(BaseEstimator, TransformerMixin):
    """
    scikit-learn transformer that applies, per body site, a low-variance
    filter and then CLR. It is fitted on training subjects only, so it can be
    placed inside a Pipeline and used with cross_val_score without leakage.

    Input columns must be named "<site>__<taxon>" (see build_fused_matrix).

    Parameters
    ----------
    min_variance : float
        Taxa with variance (on relative abundance) at or below this value in
        the training subjects are dropped. Default 1e-4.
    pseudocount : float
        Added before the log in the CLR step. Default 1e-6.
    apply_variance_filter, apply_clr : bool
        Switch either step off.
    """
    def __init__(self, min_variance=1e-4, pseudocount=1e-6,
                 apply_variance_filter=True, apply_clr=True):
        self.min_variance = min_variance
        self.pseudocount = pseudocount
        self.apply_variance_filter = apply_variance_filter
        self.apply_clr = apply_clr

    @staticmethod
    def _site_of(col):
        return str(col).split("__", 1)[0]

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.sites_ = list(dict.fromkeys(self._site_of(c) for c in X.columns))
        keep = []
        for s in self.sites_:
            cols = [c for c in X.columns if self._site_of(c) == s]
            if self.apply_variance_filter:
                v = X[cols].var(axis=0)
                cols = list(v[v > self.min_variance].index)
            keep += cols
        self.keep_ = keep
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        parts = []
        for s in self.sites_:
            cols = [c for c in self.keep_ if self._site_of(c) == s]
            if not cols:
                continue
            block = X[cols]
            parts.append(clr_transform(block, self.pseudocount) if self.apply_clr else block)
        out = pd.concat(parts, axis=1)
        return out.fillna(0)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.keep_)


# --------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------

def _align_labels(X, y):
    """Return labels as an array in the row order of X.
    If y is a pandas Series indexed by subject, it is matched to X by index
    (build_fused_matrix sorts subjects, so positional order can differ)."""
    if isinstance(y, pd.Series) and isinstance(X, pd.DataFrame):
        if set(X.index) <= set(y.index):
            return y.loc[X.index].to_numpy()
    return np.asarray(y)


def _shap_positive_class(model, X):
    """SHAP values for the positive class, as a (subjects x features) array."""
    try:
        import shap as shap_lib
    except ImportError:
        raise ImportError("shap is required. Install it with: pip install shap")
    raw = shap_lib.TreeExplainer(model).shap_values(X)
    if isinstance(raw, list):
        return np.array(raw[1])
    if hasattr(raw, "values"):
        raw = raw.values
    raw = np.asarray(raw)
    return raw[:, :, 1] if raw.ndim == 3 else raw


def _site_shares(mean_abs, feature_names, site_prefixes):
    imp = {}
    for site, prefix in site_prefixes.items():
        idx = [i for i, f in enumerate(feature_names) if f.startswith(prefix)]
        imp[site] = float(np.sum(np.asarray(mean_abs)[idx]))
    total = sum(imp.values())
    pct = {s: (100.0 * v / total if total > 0 else float("nan")) for s, v in imp.items()}
    return pct, imp


def _check_prefixes(columns, site_prefixes):
    columns = list(columns)
    sizes = {}
    for site, prefix in site_prefixes.items():
        n = sum(1 for c in columns if str(c).startswith(prefix))
        if n == 0:
            raise ValueError(
                f"Prefix '{prefix}' for site '{site}' matches no features in X_fused. "
                f"Check that column names begin with the correct prefix.")
        sizes[site] = n
    unmatched = [c for c in columns
                 if not any(str(c).startswith(p) for p in site_prefixes.values())]
    if unmatched:
        raise ValueError(
            f"{len(unmatched)} features don't match any prefix in site_prefixes. "
            f"Examples: {unmatched[:5]}. Every column must begin with one of: "
            f"{list(site_prefixes.values())}")
    return sizes


def _permutation_test(mean_abs, feature_names, site_prefixes, n_permutations, random_state):
    """Shuffle which features belong to which site (site sizes preserved)."""
    rng = np.random.RandomState(random_state)
    mean_abs = np.asarray(mean_abs)
    sizes = [sum(1 for f in feature_names if f.startswith(p)) for p in site_prefixes.values()]
    pct, _ = _site_shares(mean_abs, feature_names, site_prefixes)
    real_max = max(pct.values())
    null = np.empty(n_permutations)
    all_idx = np.arange(len(feature_names))
    for i in range(n_permutations):
        shuffled = rng.permutation(all_idx)
        pos, imp = 0, []
        for size in sizes:
            imp.append(mean_abs[shuffled[pos:pos + size]].sum())
            pos += size
        null[i] = 100.0 * max(imp) / sum(imp)
    p_value = (1 + np.sum(null >= real_max - 1e-12)) / (1 + n_permutations)
    return float(p_value), null


def _default_model(random_state, n_jobs):
    return RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=n_jobs)


def _fit_set_state(model, random_state):
    m = clone(model)
    try:
        m.set_params(random_state=random_state)
    except ValueError:
        pass
    return m


# --------------------------------------------------------------------------
# Core function
# --------------------------------------------------------------------------

def site_attribution_score(
    X_fused: pd.DataFrame,
    y: pd.Series,
    site_prefixes: Dict[str, str],
    model=None,
    n_permutations: int = 1000,
    random_state: int = 42,
    verbose: bool = True,
    cv: Optional[int] = 5,
    n_repeats: int = 5,
    preprocess: bool = True,
    preprocessor: Optional[SitePreprocessor] = None,
    n_jobs: Optional[int] = None,
) -> SiteAttributionResult:
    """
    SHAP-based site-attribution for a fused multi-site feature matrix, with a
    permutation test of the site-contribution asymmetry.

    With cv set (default 5), the matrix is split into stratified folds
    (repeated n_repeats times). In each fold the preprocessing and the model
    are fitted on the training subjects only, and SHAP values are computed on
    the held-out subjects only. Per-feature mean absolute SHAP values are
    averaged over all held-out subjects (a feature dropped by the filter in a
    fold contributes zero for that fold), summed by site, and expressed as
    percentages. The permutation test then shuffles which features belong to
    which site.

    Parameters
    ----------
    X_fused : pd.DataFrame
        Subjects x features, columns named "<site>__<taxon>". With
        preprocess=True (default) these must be RAW relative abundances
        (do not log-transform). With preprocess=False they are used as given.
    y : array-like
        Binary labels (0/1) aligned to the rows of X_fused.
    site_prefixes : dict
        e.g. {"stool": "stool__", "oralcavity": "oralcavity__"}.
    model : sklearn estimator, optional
        Unfitted classifier compatible with shap.TreeExplainer. Default: a
        Random Forest with 300 trees.
    n_permutations : int
        Permutations for the significance test (default 1000; 0 skips it).
    random_state : int
        Seed for fold assignment, model and permutations.
    cv : int or None
        Number of folds (default 5). None fits and explains on all subjects
        (descriptive only; SHAP values are then in-sample).
    n_repeats : int
        Number of repetitions of the cross-validation (default 5).
    preprocess : bool
        Apply SitePreprocessor inside each fold (default True).
    preprocessor : SitePreprocessor, optional
        A configured preprocessor, e.g. SitePreprocessor(min_variance=1e-3).
    n_jobs : int, optional
        Passed to the default Random Forest.

    Returns
    -------
    SiteAttributionResult
    """
    X = X_fused.copy()
    y_arr = _align_labels(X_fused, y)
    if len(X) != len(y_arr):
        raise ValueError("X_fused and y must have the same number of subjects.")
    feature_names_all = list(X.columns)
    _check_prefixes(feature_names_all, site_prefixes)
    if model is None:
        model = _default_model(random_state, n_jobs)
    prep0 = preprocessor if preprocessor is not None else SitePreprocessor()
    model_name = type(model).__name__

    sums, counts = {}, 0
    aucs, fold_pcts = [], []

    if cv is None:
        if verbose:
            print(f"Fitting {model_name} on all {len(X)} subjects (in-sample SHAP)...")
        Xp = clone(prep0).fit(X).transform(X) if preprocess else X.fillna(0)
        m = _fit_set_state(model, random_state).fit(Xp, y_arr)
        s = np.abs(_shap_positive_class(m, Xp))
        for name, v in zip(Xp.columns, s.mean(axis=0)):
            sums[name] = v
        counts = 1
        evaluation = "in-sample (descriptive)"
    else:
        splitter = RepeatedStratifiedKFold(n_splits=cv, n_repeats=n_repeats,
                                           random_state=random_state)
        if verbose:
            print(f"Held-out SHAP: {cv}-fold CV x {n_repeats} repeats, "
                  f"{len(X)} subjects, {len(feature_names_all)} input features...")
        for i, (tr, te) in enumerate(splitter.split(X, y_arr)):
            if preprocess:
                prep = clone(prep0).fit(X.iloc[tr])
                Xtr, Xte = prep.transform(X.iloc[tr]), prep.transform(X.iloc[te])
            else:
                Xtr, Xte = X.iloc[tr].fillna(0), X.iloc[te].fillna(0)
            m = _fit_set_state(model, random_state + i).fit(Xtr, y_arr[tr])
            aucs.append(roc_auc_score(y_arr[te], m.predict_proba(Xte)[:, 1]))
            s = np.abs(_shap_positive_class(m, Xte))
            names = list(Xte.columns)
            pct_f, _ = _site_shares(s.mean(axis=0), names, site_prefixes)
            fold_pcts.append(pct_f)
            for name, v in zip(names, s.sum(axis=0)):
                sums[name] = sums.get(name, 0.0) + v
            counts += len(te)
        evaluation = f"held-out subjects ({cv}-fold CV x {n_repeats} repeats)"

    feature_names = sorted(sums)
    denom = counts if cv is not None else 1
    mean_abs = np.array([sums[n] / denom for n in feature_names])
    pct, absolute = _site_shares(mean_abs, feature_names, site_prefixes)
    dominant = max(pct, key=pct.get)
    n_per_site = {s: sum(1 for f in feature_names if f.startswith(p))
                  for s, p in site_prefixes.items()}

    p_value, null = None, None
    if n_permutations and n_permutations > 0:
        if verbose:
            print(f"Running permutation test ({n_permutations} permutations)...")
        p_value, null = _permutation_test(mean_abs, feature_names, site_prefixes,
                                          n_permutations, random_state)
        if verbose:
            print(f"Permutation p-value: {p_value:.4f}")

    fold_mean = fold_sd = None
    if fold_pcts:
        fold_mean = {s: float(np.mean([f[s] for f in fold_pcts])) for s in site_prefixes}
        fold_sd = {s: float(np.std([f[s] for f in fold_pcts])) for s in site_prefixes}

    return SiteAttributionResult(
        site_contribution_pct=pct,
        site_contribution_abs=absolute,
        p_value=p_value,
        null_distribution=null,
        n_subjects=len(X),
        n_features_per_site=n_per_site,
        dominant_site=dominant,
        model_used=model_name,
        evaluation=evaluation,
        cv_auc_mean=float(np.mean(aucs)) if aucs else None,
        cv_auc_sd=float(np.std(aucs)) if aucs else None,
        fold_share_mean=fold_mean,
        fold_share_sd=fold_sd,
        mean_abs_shap=pd.Series(mean_abs, index=feature_names),
        _site_names=list(site_prefixes),
    )


# --------------------------------------------------------------------------
# Evaluation and robustness helpers
# --------------------------------------------------------------------------

def evaluate_conditions(X_raw, y, site_prefixes, model=None, cv=5, n_repeats=5,
                        random_state=42, preprocessor=None, n_jobs=None) -> pd.DataFrame:
    """
    Cross-validated AUC for each single site and for all sites together, with
    preprocessing fitted inside each training fold. X_raw must be the raw fused
    matrix (see build_fused_matrix(..., apply_clr=False, apply_variance_filter=False)).

    Returns a DataFrame with columns: condition, mean_auc, sd_auc, n_folds.
    """
    y_arr = _align_labels(X_raw, y)
    if model is None:
        model = _default_model(random_state, n_jobs)
    prep0 = preprocessor if preprocessor is not None else SitePreprocessor()
    conditions = {s: [c for c in X_raw.columns if str(c).startswith(p)]
                  for s, p in site_prefixes.items()}
    conditions["+".join(site_prefixes)] = list(X_raw.columns)
    splitter = RepeatedStratifiedKFold(n_splits=cv, n_repeats=n_repeats, random_state=random_state)
    splits = list(splitter.split(X_raw, y_arr))
    rows = []
    for name, cols in conditions.items():
        aucs = []
        for i, (tr, te) in enumerate(splits):
            prep = clone(prep0).fit(X_raw.iloc[tr][cols])
            Xtr, Xte = prep.transform(X_raw.iloc[tr][cols]), prep.transform(X_raw.iloc[te][cols])
            # same per-fold seed as site_attribution_score, so the fused AUC matches
            m = _fit_set_state(model, random_state + i).fit(Xtr, y_arr[tr])
            aucs.append(roc_auc_score(y_arr[te], m.predict_proba(Xte)[:, 1]))
        rows.append({"condition": name, "mean_auc": float(np.mean(aucs)),
                     "sd_auc": float(np.std(aucs)), "n_folds": len(aucs)})
    return pd.DataFrame(rows)


def label_permutation_null(X_raw, y, site_prefixes, n_permutations=20, cv=5,
                           random_state=0, model=None, n_jobs=None):
    """
    Refit the whole pipeline (preprocessing, model, held-out SHAP) after
    shuffling the labels, n_permutations times. Returns a DataFrame with the
    held-out AUC and the share of each site for every shuffle.
    """
    rng = np.random.RandomState(random_state)
    y_arr = _align_labels(X_raw, y)
    rows = []
    for i in range(n_permutations):
        res = site_attribution_score(X_raw, rng.permutation(y_arr), site_prefixes, model=model,
                                     n_permutations=0, random_state=random_state + i,
                                     verbose=False, cv=cv, n_repeats=1, n_jobs=n_jobs)
        row = {"permutation": i, "auc": res.cv_auc_mean}
        row.update({f"share_{s}": v for s, v in res.site_contribution_pct.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_refit(X_raw, y, site_prefixes, n_bootstrap=200, random_state=7,
                    model=None, preprocessor=None, n_jobs=None) -> dict:
    """
    Subject-level bootstrap in which preprocessing and the model are REFITTED on
    every bootstrap sample and evaluated (AUC and SHAP site shares) on the
    subjects left out of that sample (out-of-bag). Returns the mean and the 95%
    percentile interval of the AUC and of each site's share.
    """
    y_arr = _align_labels(X_raw, y)
    rng = np.random.RandomState(random_state)
    if model is None:
        model = _default_model(random_state, n_jobs)
    prep0 = preprocessor if preprocessor is not None else SitePreprocessor()
    aucs, shares = [], {s: [] for s in site_prefixes}
    for b in range(n_bootstrap):
        idx = rng.choice(len(y_arr), len(y_arr), replace=True)
        oob = np.setdiff1d(np.arange(len(y_arr)), idx)
        if len(np.unique(y_arr[oob])) < 2 or len(np.unique(y_arr[idx])) < 2:
            continue
        prep = clone(prep0).fit(X_raw.iloc[idx])
        Xtr, Xte = prep.transform(X_raw.iloc[idx]), prep.transform(X_raw.iloc[oob])
        m = _fit_set_state(model, random_state + b).fit(Xtr, y_arr[idx])
        aucs.append(roc_auc_score(y_arr[oob], m.predict_proba(Xte)[:, 1]))
        pct, _ = _site_shares(np.abs(_shap_positive_class(m, Xte)).mean(axis=0),
                              list(Xte.columns), site_prefixes)
        for s in site_prefixes:
            shares[s].append(pct[s])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"n_bootstrap": len(aucs),
            "auc_mean": float(np.mean(aucs)), "auc_ci95": ci(aucs),
            "share_mean": {s: float(np.mean(v)) for s, v in shares.items()},
            "share_ci95": {s: ci(v) for s, v in shares.items()},
            "fraction_first_site_above_50": {s: float(np.mean(np.array(v) > 50)) for s, v in shares.items()}}


def sensitivity_analysis(X_raw, y, site_prefixes, settings, cv=5, n_repeats=1,
                         n_permutations=1000, random_state=42, n_jobs=None) -> pd.DataFrame:
    """
    Repeat the held-out site-attribution analysis under different preprocessing
    settings or seeds. `settings` is a list of dicts with any of the keys
    min_variance, pseudocount, random_state. Returns AUC, site shares and the
    permutation p-value for each setting.
    """
    rows = []
    for st in settings:
        prep = SitePreprocessor(min_variance=st.get("min_variance", 1e-4),
                                pseudocount=st.get("pseudocount", 1e-6))
        rs = st.get("random_state", random_state)
        res = site_attribution_score(X_raw, y, site_prefixes, n_permutations=n_permutations,
                                     random_state=rs, verbose=False, cv=cv, n_repeats=n_repeats,
                                     preprocessor=prep, n_jobs=n_jobs)
        row = dict(st)
        row.update({"auc": res.cv_auc_mean, "p_value": res.p_value})
        row.update({f"share_{s}": v for s, v in res.site_contribution_pct.items()})
        row["n_features"] = sum(res.n_features_per_site.values())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Cross-cohort comparison utility
# --------------------------------------------------------------------------

def compare_cohorts(
    results: Dict[str, SiteAttributionResult],
    figsize: Tuple[int, int] = None,
    save_path: Optional[str] = None
):
    """
    Side-by-side bar chart of site-contribution percentages across cohorts.

    Example
    -------
        compare_cohorts({"Ferretti (n=44)": result_ferretti,
                         "Brito (n=140)": result_brito})
    """
    n_cohorts = len(results)
    if figsize is None:
        figsize = (5 * n_cohorts, 4)
    fig, axes = plt.subplots(1, n_cohorts, figsize=figsize, sharey=True)
    if n_cohorts == 1:
        axes = [axes]
    for ax, (cohort_name, result) in zip(axes, results.items()):
        sites = list(result.site_contribution_pct.keys())
        pcts = [result.site_contribution_pct[s] for s in sites]
        colors = ["#0072B2" if s != result.dominant_site else "#E69F00" for s in sites]
        ax.bar(sites, pcts, color=colors)
        ax.axhline(50, color="gray", linestyle="--", linewidth=1)
        ax.set_ylim(0, 100)
        p_str = f"p = {result.p_value:.4f}" if result.p_value is not None else ""
        ax.set_title(f"{cohort_name}\n{p_str}", fontsize=10)
        ax.set_ylabel("% of total SHAP importance" if ax == axes[0] else "")
        for i, pct in enumerate(pcts):
            ax.text(i, pct + 1.5, f"{pct:.1f}%", ha="center", fontsize=9)
    plt.suptitle("SHAP site attribution across cohorts", fontsize=12, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    else:
        plt.show()
