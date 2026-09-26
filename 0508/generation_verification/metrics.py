"""
Fidelity metrics for evaluating synthetic tabular traffic data against real traffic.

Metrics
-------
W1  : Mean normalised Wasserstein-1 distance (marginal fidelity, per feature per class).
PCD : Pairwise Correlation Difference — mean absolute error of Spearman correlation
      matrices (structural fidelity).  Follows SynthCity convention (NeurIPS 2023).
AUROC : Detection score — XGBoost discriminator AUROC separating real from synthetic.
        Score near 0.5 = indistinguishable; near 1.0 = easily separable.
"""

from __future__ import annotations
from typing import Dict, List, Tuple

import warnings
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_numeric_features(df: pd.DataFrame, label_col: str) -> List[str]:
    """Return numeric column names excluding the label column."""
    cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in cols if c != label_col]


def _align(real_df: pd.DataFrame, syn_df: pd.DataFrame,
           label_col: str) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Intersect numeric feature columns, drop NaN-only columns."""
    real_feats = set(_get_numeric_features(real_df, label_col))
    syn_feats  = set(_get_numeric_features(syn_df,  label_col))
    common = sorted(real_feats & syn_feats)
    real = real_df[common].dropna(axis=1, how="all")
    syn  = syn_df[common].dropna(axis=1, how="all")
    common = sorted(set(real.columns) & set(syn.columns))
    return real_df[common + [label_col]], syn_df[common + [label_col]], common


# ---------------------------------------------------------------------------
# Metric 1: Mean normalised Wasserstein-1 distance
# ---------------------------------------------------------------------------

def compute_w1(real_df: pd.DataFrame, syn_df: pd.DataFrame,
               label_col: str, feature_cols: List[str],
               max_rows: int = 30_000) -> float:
    """
    Marginal W1 median over all features, normalised by the per-feature
    1%-99% trimmed range on real data.  Unconditional (pooled over all classes).
    Median aggregation avoids inflation from extreme-scale outlier features.
    Subsample to `max_rows` rows upfront for large datasets.
    """
    w1_vals: List[float] = []

    real_sub = (real_df[feature_cols].sample(max_rows, random_state=42)
                if len(real_df) > max_rows else real_df[feature_cols])
    syn_sub  = (syn_df[feature_cols].sample(max_rows, random_state=42)
                if len(syn_df) > max_rows else syn_df[feature_cols])

    real_sub = real_sub.replace([np.inf, -np.inf], np.nan)
    syn_sub  = syn_sub.replace([np.inf, -np.inf], np.nan)

    for f in feature_cols:
        rv = real_sub[f].dropna().values
        sv = syn_sub[f].dropna().values
        if len(rv) < 2 or len(sv) < 2:
            continue
        scale = float(np.percentile(rv, 99) - np.percentile(rv, 1))
        if scale < 1e-6:
            continue
        w1_vals.append(wasserstein_distance(rv, sv) / scale)

    return float(np.median(w1_vals)) if w1_vals else float("nan")


# ---------------------------------------------------------------------------
# Metric 2: Pairwise Correlation Difference (PCD)
# ---------------------------------------------------------------------------

def compute_pcd(real_df: pd.DataFrame, syn_df: pd.DataFrame,
                feature_cols: List[str],
                max_rows: int = 30_000) -> float:
    """
    Mean absolute difference between the Spearman rank-correlation matrices of
    real and synthetic data (SynthCity convention).

    PCD = (1 / F^2) * ||C_real - C_syn||_1  (element-wise mean absolute error)
    Subsample to `max_rows` rows for large datasets.
    """
    r = (real_df[feature_cols].sample(max_rows, random_state=42)
         if len(real_df) > max_rows else real_df[feature_cols])
    s = (syn_df[feature_cols].sample(max_rows, random_state=42)
         if len(syn_df) > max_rows else syn_df[feature_cols])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C_real = r.corr(method="spearman").values
        C_syn  = s.corr(method="spearman").values

    C_real = np.nan_to_num(C_real, nan=0.0)
    C_syn  = np.nan_to_num(C_syn,  nan=0.0)
    return float(np.mean(np.abs(C_real - C_syn)))


# ---------------------------------------------------------------------------
# Metric 3: Detection AUROC
# ---------------------------------------------------------------------------

def compute_detection_auroc(real_df: pd.DataFrame, syn_df: pd.DataFrame,
                             feature_cols: List[str],
                             n_splits: int = 3,
                             max_rows: int = 30_000) -> float:
    """
    5-fold cross-validated AUROC of an XGBoost discriminator (real=1, syn=0).
    Subsample to `max_rows` per class for speed.
    """
    rng = np.random.RandomState(42)

    r = real_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values
    s = syn_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values

    if len(r) > max_rows:
        idx = rng.choice(len(r), max_rows, replace=False)
        r = r[idx]
    if len(s) > max_rows:
        idx = rng.choice(len(s), max_rows, replace=False)
        s = s[idx]

    X = np.vstack([r, s])
    y = np.array([1] * len(r) + [0] * len(s))

    clf = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        verbosity=0,
        n_jobs=4,
        random_state=42,
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aurocs: list[float] = []
    for train_idx, val_idx in skf.split(X, y):
        clf.fit(X[train_idx], y[train_idx])
        prob = clf.predict_proba(X[val_idx])[:, 1]
        aurocs.append(roc_auc_score(y[val_idx], prob))

    return float(np.mean(aurocs))


# ---------------------------------------------------------------------------
# Metric 4: TSTR — Train on Synthetic, Test on Real
# ---------------------------------------------------------------------------

def compute_tstr(real_df: pd.DataFrame, syn_df: pd.DataFrame,
                 label_col: str, feature_cols: List[str],
                 max_train: int = 30_000,
                 test_size: float = 0.20,
                 random_state: int = 42) -> Dict[str, float]:
    """
    Train on Synthetic, Test on Real (TSTR) — ML efficacy metric.

    Procedure
    ---------
    1. Split real data 80/20 (stratified).  The 20% hold-out is the shared test set.
    2. Train a Random Forest on synthetic data (capped at max_train rows).
       Evaluate on the real hold-out → tstr_ba.
    3. Train a Random Forest on real 80% (baseline).
       Evaluate on the same real hold-out → real_ba.

    tstr_ba ≈ real_ba  →  synthetic data is a good training proxy.
    tstr_ba << real_ba →  synthetic traffic diverges enough to hurt downstream classifiers.
    """
    rng = np.random.RandomState(random_state)

    # Prepare real data
    Xr = real_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values
    yr_raw = real_df[label_col].astype(str).values

    le = LabelEncoder()
    yr = le.fit_transform(yr_raw)

    # Need at least 2 samples per class for stratified split
    classes, counts = np.unique(yr, return_counts=True)
    valid_classes = classes[counts >= 2]
    mask = np.isin(yr, valid_classes)
    Xr, yr = Xr[mask], yr[mask]

    if len(np.unique(yr)) < 2:
        return {"tstr_ba": float("nan"), "real_ba": float("nan")}

    Xr_train, Xr_test, yr_train, yr_test = train_test_split(
        Xr, yr, test_size=test_size, stratify=yr, random_state=random_state
    )

    # Prepare synthetic data — intersect with real classes so RF labels match
    Xs = syn_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values
    ys_raw = syn_df[label_col].astype(str).values
    # Keep only classes seen in real data
    known = set(le.classes_)
    keep = np.array([l in known for l in ys_raw])
    n_dropped = int((~keep).sum())
    if n_dropped:
        dropped_labels = sorted(set(ys_raw[~keep]))
        warnings.warn(
            f"compute_tstr: dropping {n_dropped}/{len(ys_raw)} synthetic rows "
            f"whose label does not match any real class. Unmatched labels: "
            f"{dropped_labels[:10]}{'...' if len(dropped_labels) > 10 else ''}. "
            f"Known real classes: {sorted(known)}."
        )
    Xs, ys_raw = Xs[keep], ys_raw[keep]
    ys = le.transform(ys_raw)

    # Subsample synthetic to match real-train size for a fair comparison
    n_train = min(len(Xr_train), max_train)
    if len(Xs) > n_train:
        idx = rng.choice(len(Xs), n_train, replace=False)
        Xs, ys = Xs[idx], ys[idx]
    if len(Xr_train) > max_train:
        idx = rng.choice(len(Xr_train), max_train, replace=False)
        Xr_train, yr_train = Xr_train[idx], yr_train[idx]

    if len(Xs) < 2 or len(np.unique(ys)) < 2:
        return {"tstr_ba": float("nan"), "real_ba": float("nan")}

    rf_params = dict(
        n_estimators=100,
        max_depth=10,
        class_weight="balanced",
        n_jobs=4,
        random_state=random_state,
    )

    clf_syn = RandomForestClassifier(**rf_params)
    clf_syn.fit(Xs, ys)
    tstr_ba = float(balanced_accuracy_score(yr_test, clf_syn.predict(Xr_test)))

    clf_real = RandomForestClassifier(**rf_params)
    clf_real.fit(Xr_train, yr_train)
    real_ba = float(balanced_accuracy_score(yr_test, clf_real.predict(Xr_test)))

    return {"tstr_ba": round(tstr_ba, 4), "real_ba": round(real_ba, 4)}


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def compute_all_metrics(real_df: pd.DataFrame, syn_df: pd.DataFrame,
                        label_col: str) -> Dict[str, float]:
    """
    Compute W1, PCD, and Detection AUROC for a single real/synthetic pair.

    Parameters
    ----------
    real_df   : Real traffic DataFrame (must contain `label_col`).
    syn_df    : Synthetic traffic DataFrame (must contain `label_col`).
    label_col : Name of the class label column (shared between both DataFrames).

    Returns
    -------
    dict with keys: w1, pcd, detection_auroc
    """
    real_df, syn_df, feats = _align(real_df, syn_df, label_col)

    if not feats:
        return {"w1": float("nan"), "pcd": float("nan"), "detection_auroc": float("nan")}

    w1    = compute_w1(real_df, syn_df, label_col, feats)
    pcd   = compute_pcd(real_df, syn_df, feats)
    auroc = compute_detection_auroc(real_df, syn_df, feats)
    tstr  = compute_tstr(real_df, syn_df, label_col, feats)

    return {
        "w1":             round(w1, 4),
        "pcd":            round(pcd, 4),
        "detection_auroc": round(auroc, 4),
        "tstr_ba":        tstr["tstr_ba"],
        "real_ba":        tstr["real_ba"],
    }
