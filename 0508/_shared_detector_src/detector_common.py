# -*- coding: utf-8 -*-
"""
Shared utilities for all tabular detectors in 0508/.
Train on 70% real data only; evaluate on 30% real + all synthetic CSVs.
"""

import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


# ---------------------------------------------------------------------------
# Focal Loss
# ---------------------------------------------------------------------------
class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al., 2017) with optional class weights.

    FL(p_t) = -(1 - p_t)^gamma * log(p_t)

    gamma=0  →  equivalent to standard weighted cross-entropy (backward compat).
    gamma=2  →  standard focal setting; down-weights easy majority-class examples
                so the model focuses on hard minority-class samples.
    """

    def __init__(self, weight=None, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)                           # prob of the correct class
        focal = (1.0 - pt) ** self.gamma * ce
        if self.reduction == "mean":
            return focal.mean()
        if self.reduction == "sum":
            return focal.sum()
        return focal                                  # "none" → per-sample tensor


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LABEL_CANDIDATES = [
    " Label", "Label", "label", "attack", "class",
    "traffic_type", "flow_label", "Attack Type", "Category",
]
DROP_SUBSTRINGS = [
    "flow id", "flow_id", "flowid",
    "source ip", "src ip", "src_ip", " source ip",
    "destination ip", "dst ip", "dst_ip", "dest ip", " destination ip",
    # NOTE: timestamp/time columns are intentionally *not* dropped.
    # We keep them and attempt to convert them to numeric (see `clean_df`).
    "switch_id", "switch id", "handshake_state", "unnamed",
]


# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------
def set_seed(seed: int):
    np.random.seed(seed)
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Label detection & normalization
# ---------------------------------------------------------------------------
def detect_label_col(df, override=None):
    cols = list(df.columns)
    if override:
        if override in cols:
            return override
        lowered = {c.strip().lower(): c for c in cols}
        k = override.strip().lower()
        if k in lowered:
            return lowered[k]
        raise ValueError(f"Label column '{override}' not found.")
    for cand in LABEL_CANDIDATES:
        if cand in cols:
            return cand
    lowered = {c.strip().lower(): c for c in cols}
    for cand in LABEL_CANDIDATES:
        k = cand.strip().lower()
        if k in lowered:
            return lowered[k]
    for c in cols:
        lc = c.strip().lower()
        if any(t in lc for t in ["label", "class", "attack", "category", "traffic"]):
            return c
    raise ValueError(f"Could not auto-detect label column. Example columns: {cols[:30]}")


def normalize_numeric_labels(series):
    s = series.astype(str).str.strip()
    u = set(s.unique())
    if u.issubset({"0", "1", "2", "3", "4", "0.0", "1.0", "2.0", "3.0", "4.0"}):
        mapping = {
            "0": "Benign", "0.0": "Benign",
            "1": "Attack", "1.0": "Attack",
            "2": "Attack_TCP", "2.0": "Attack_TCP",
            "3": "Attack_UDP", "3.0": "Attack_UDP",
            "4": "Attack_ICMP", "4.0": "Attack_ICMP",
        }
        s = s.map(lambda v: mapping.get(v, v))
    return s


def clean_df(df, label_col=None, label_override=None):
    df = df.copy()
    if label_override is not None:
        lc = detect_label_col(df, override=label_override)
    elif label_col is not None:
        lc = detect_label_col(df, override=label_col)
    else:
        lc = detect_label_col(df)
    labels = normalize_numeric_labels(df[lc])
    df = df.drop(columns=[lc], errors="ignore")

    df.columns = [str(c).strip() for c in df.columns]
    for col in list(df.columns):
        low = col.strip().lower()
        if any(s in low for s in DROP_SUBSTRINGS):
            df.drop(columns=[col], inplace=True, errors="ignore")

    # Timestamp splitting with cyclic encoding.
    # Raw integers (hour=23 vs hour=0) look far apart to MinMaxScaler but are adjacent in time.
    # sin/cos pairs remove this discontinuity: hour 23 and hour 0 are correctly close.
    # year and day are kept as raw integers (not cyclic).
    for col in list(df.columns):
        low = str(col).strip().lower()
        if ("timestamp" in low) or ("time" in low):
            col_s = df[col]
            dt = None
            if col_s.dtype == object:
                dt = pd.to_datetime(col_s, errors="coerce", utc=True)
            elif pd.api.types.is_numeric_dtype(col_s):
                median_val = col_s.median()
                if pd.notna(median_val) and median_val > 1e9:
                    dt = pd.to_datetime(col_s, unit='s', utc=True, errors='coerce')
            if dt is not None and dt.notna().any():
                # Raw components (kept for backward compat with 322-feat models)
                df[col + "_year"]       = dt.dt.year.astype(np.float64)
                df[col + "_month"]      = dt.dt.month.astype(np.float64)
                df[col + "_day"]        = dt.dt.day.astype(np.float64)
                df[col + "_hour"]       = dt.dt.hour.astype(np.float64)
                df[col + "_minute"]     = dt.dt.minute.astype(np.float64)
                df[col + "_second"]     = dt.dt.second.astype(np.float64)
                # Cyclic sin/cos: removes boundary discontinuity (hour 23 ↔ 0, etc.)
                _month  = dt.dt.month.astype(np.float64)
                _hour   = dt.dt.hour.astype(np.float64)
                _minute = dt.dt.minute.astype(np.float64)
                _second = dt.dt.second.astype(np.float64)
                df[col + "_month_sin"]  = np.sin(2 * np.pi * _month  / 12)
                df[col + "_month_cos"]  = np.cos(2 * np.pi * _month  / 12)
                df[col + "_hour_sin"]   = np.sin(2 * np.pi * _hour   / 24)
                df[col + "_hour_cos"]   = np.cos(2 * np.pi * _hour   / 24)
                df[col + "_minute_sin"] = np.sin(2 * np.pi * _minute / 60)
                df[col + "_minute_cos"] = np.cos(2 * np.pi * _minute / 60)
                df[col + "_second_sin"] = np.sin(2 * np.pi * _second / 60)
                df[col + "_second_cos"] = np.cos(2 * np.pi * _second / 60)
                df.drop(columns=[col], inplace=True)

    # Physics-grounded ratio features: relationships that linear tokenization can't derive
    # from individual columns (bytes_per_packet, fwd/bwd asymmetry, IAT regularity, etc.).
    # Only added when the required source columns are present (safe for all datasets).
    _c = set(df.columns)
    def _div(a, b, fill=0.0):
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(np.abs(b) > 1e-12, a / b, fill).astype(np.float64)

    if 'fwd_packets_count' in _c and 'bwd_packets_count' in _c:
        df['ratio__fwd_bwd_packets'] = _div(
            df['fwd_packets_count'].values, df['bwd_packets_count'].values + 1)
    if 'fwd_total_payload_bytes' in _c and 'bwd_total_payload_bytes' in _c:
        df['ratio__fwd_bwd_bytes'] = _div(
            df['fwd_total_payload_bytes'].values, df['bwd_total_payload_bytes'].values + 1)
    if 'total_payload_bytes' in _c and 'packets_count' in _c:
        df['ratio__bytes_per_pkt'] = _div(
            df['total_payload_bytes'].values, df['packets_count'].values + 1)
    if 'fwd_total_payload_bytes' in _c and 'fwd_packets_count' in _c:
        df['ratio__fwd_bytes_per_pkt'] = _div(
            df['fwd_total_payload_bytes'].values, df['fwd_packets_count'].values + 1)
    if 'bwd_total_payload_bytes' in _c and 'bwd_packets_count' in _c:
        df['ratio__bwd_bytes_per_pkt'] = _div(
            df['bwd_total_payload_bytes'].values, df['bwd_packets_count'].values + 1)
    if 'packet_IAT_std' in _c and 'packets_IAT_mean' in _c:
        df['ratio__iat_cv'] = _div(
            df['packet_IAT_std'].values, np.abs(df['packets_IAT_mean'].values) + 1e-8)
    if 'fwd_packets_IAT_std' in _c and 'fwd_packets_IAT_mean' in _c:
        df['ratio__fwd_iat_cv'] = _div(
            df['fwd_packets_IAT_std'].values, np.abs(df['fwd_packets_IAT_mean'].values) + 1e-8)
    if 'total_header_bytes' in _c and 'total_payload_bytes' in _c:
        df['ratio__header_payload'] = _div(
            df['total_header_bytes'].values, df['total_payload_bytes'].values + 1)
    if 'active_mean' in _c and 'idle_mean' in _c:
        df['ratio__active_idle'] = _div(
            df['active_mean'].values, np.abs(df['idle_mean'].values) + 1e-8)
    if 'syn_flag_counts' in _c and 'rst_flag_counts' in _c:
        df['ratio__syn_rst'] = _div(
            df['syn_flag_counts'].values, df['rst_flag_counts'].values + 1)

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.select_dtypes(include=[np.number])
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.drop(columns=df.columns[df.isna().all()].tolist(), inplace=True)
    df.drop(columns=df.columns[df.nunique(dropna=False) <= 1].tolist(), inplace=True)
    for col in df.columns:
        med = df[col].median()
        df[col].fillna(med if pd.notna(med) else 0.0, inplace=True)

    return df, labels, lc


# ---------------------------------------------------------------------------
# Preprocessing — train on REAL ONLY
# ---------------------------------------------------------------------------
def preprocess_train(real_df, seed=42, label_col_override=None, min_class_samples=2):
    """Train split from real data only.

    Returns:
        X_train, X_test, y_train, y_test, le, scaler, feature_names, meta
    """
    xr_df, yr_raw, label_col = clean_df(real_df, label_override=label_col_override)

    # Drop phantom label classes with fewer than min_class_samples rows.
    # A single malformed row (e.g. label="0" among "DDos Attack"/"Normal") would
    # create a spurious 3rd class, making balanced_accuracy collapse to 1/n_classes
    # on any synthetic data that reproduces the artifact.
    label_counts = yr_raw.astype(str).value_counts()
    valid_labels = label_counts[label_counts >= min_class_samples].index
    dropped = set(label_counts.index) - set(valid_labels)
    if dropped:
        warnings.warn(
            f"Dropping {len(dropped)} rare label class(es) with < {min_class_samples} samples: "
            f"{sorted(dropped)}. These are likely data artifacts."
        )
        mask = yr_raw.astype(str).isin(valid_labels)
        yr_raw = yr_raw[mask]
        xr_df = xr_df[mask]

    le = LabelEncoder()
    le.fit(yr_raw.astype(str))
    yr = le.transform(yr_raw.astype(str))

    feature_names = sorted(xr_df.columns)
    if not feature_names:
        raise ValueError("No numeric features in real data after cleaning.")

    Xr = xr_df[feature_names].values

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            Xr, yr, test_size=0.3, stratify=yr, random_state=seed
        )
    except ValueError as e:
        warnings.warn(
            f"Stratified split failed ({e}); falling back to unstratified split."
        )
        X_train, X_test, y_train, y_test = train_test_split(
            Xr, yr, test_size=0.3, random_state=seed
        )

    # ── Sanitize inf/NaN before scaling ─────────────────────────────────────
    # Some datasets (e.g. BCCC cov_* features: std/mean) blow up to ±inf
    # when the mean ≈ 0.  MinMaxScaler silently maps finite values to 0 when
    # data_max_=inf, corrupting those features.  Replace inf→NaN→column median
    # so all features remain in a valid numeric range.
    X_train = X_train.astype(np.float64)
    X_test  = X_test.astype(np.float64)
    inf_mask_tr = np.isinf(X_train)
    if inf_mask_tr.any():
        n_inf = inf_mask_tr.sum()
        warnings.warn(f"preprocess_train: replacing {n_inf} inf values with column medians.")
        X_train[inf_mask_tr] = np.nan
    nan_mask_tr = np.isnan(X_train)
    if nan_mask_tr.any():
        col_medians = np.nanmedian(X_train, axis=0)
        col_medians = np.where(np.isnan(col_medians), 0.0, col_medians)
        idx = np.where(nan_mask_tr)
        X_train[idx] = col_medians[idx[1]]
    # Apply same medians to test set (use train medians to avoid leakage)
    inf_mask_te = np.isinf(X_test)
    if inf_mask_te.any():
        X_test[inf_mask_te] = np.nan
    nan_mask_te = np.isnan(X_test)
    if nan_mask_te.any():
        col_medians = np.nanmedian(X_train, axis=0)  # train medians
        col_medians = np.where(np.isnan(col_medians), 0.0, col_medians)
        idx = np.where(nan_mask_te)
        X_test[idx] = col_medians[idx[1]]

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    meta = {
        "seed": int(seed),
        "test_size": 0.3,
        "label_col": label_col,
        "n_real_total": int(len(Xr)),
        "n_real_train": int(len(X_train)),
        "n_real_test": int(len(X_test)),
        "n_features": int(len(feature_names)),
    }

    return X_train, X_test, y_train, y_test, le, scaler, feature_names, meta


# ---------------------------------------------------------------------------
# Zero-indicator feature augmentation
# ---------------------------------------------------------------------------
def compute_zero_indicator_mask(X_scaled_train: np.ndarray,
                                 threshold: float = 0.3) -> np.ndarray:
    """Return a boolean mask over features where >threshold fraction of
    scaled training values are (near-)zero.

    For BCCC: ~60-90 % of packet/flow features are exactly 0 for non-attack
    traffic (zero-inflated).  XGBoost exploits this via exact splits at x=0;
    the standard linear FT-Transformer tokeniser must learn it implicitly.
    Adding explicit binary indicators gives the transformer the same
    information for free.

    Use the *scaled* training matrix (after MinMaxScaler) so the threshold
    is scale-invariant.  For zero-inflated features the scaler maps raw-0
    to scaled-0 exactly (data_min_ = 0), so (scaled == 0) ↔ (raw == 0).
    """
    zero_frac = (np.abs(X_scaled_train) < 1e-6).mean(axis=0)
    return zero_frac > threshold


def apply_zero_indicators(X: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Append binary is_nonzero columns for each feature flagged by *mask*.

    The appended columns are 1.0 where the original (scaled) feature is
    non-zero, 0.0 otherwise.  They are appended to the *right* of X so the
    original feature indices are unchanged.

    Works for both training and evaluation (including synthetic) data —
    the *mask* must come from the training distribution and be saved to disk
    so the eval script can apply identical augmentation.
    """
    if mask.sum() == 0:
        return X
    indicators = (np.abs(X[:, mask]) >= 1e-6).astype(np.float32)
    return np.hstack([X, indicators])


# ---------------------------------------------------------------------------
# Preprocessing — final eval (real 30% test + synthetic)
# ---------------------------------------------------------------------------
def preprocess_eval(real_df, syn_df, feature_names, scaler, classes, seed=42, label_col_override=None, clip_nonneg=False):
    """Re-produce the same real 30% test split (same seed) and transform synthetic.

    Args:
        clip_nonneg: if True, clip synthetic features to [0, inf) before scaling.
                     Corrects physically-impossible negative values from some generators
                     (e.g. CTGAN, TabSyn produce negative byte/packet counts).
    Returns:
        X_test, y_test, Xs, y_syn, le
    """
    xr_df, yr_raw, label_col = clean_df(real_df, label_override=label_col_override)
    xs_df, ys_raw, _ = clean_df(syn_df, label_col=label_col, label_override=label_col_override)

    le = LabelEncoder()
    le.fit(list(classes))

    known = set(str(c) for c in classes)
    yr_str = yr_raw.astype(str).map(lambda v: v if v in known else str(classes[0]))
    y_real_all = le.transform(yr_str)

    ys_str = ys_raw.astype(str).map(lambda v: v if v in known else str(classes[0]))
    y_syn = le.transform(ys_str)

    for feat in feature_names:
        if feat not in xr_df.columns:
            xr_df[feat] = 0.0
        if feat not in xs_df.columns:
            xs_df[feat] = 0.0

    Xr = xr_df[feature_names].values
    Xs = xs_df[feature_names].values

    try:
        _, X_test, _, y_test = train_test_split(
            Xr, y_real_all, test_size=0.3, stratify=y_real_all, random_state=seed
        )
    except ValueError as e:
        warnings.warn(
            f"Stratified split failed ({e}); falling back to unstratified split."
        )
        _, X_test, _, y_test = train_test_split(
            Xr, y_real_all, test_size=0.3, random_state=seed
        )

    X_test = scaler.transform(X_test).astype(np.float32)
    if clip_nonneg:
        Xs = np.clip(Xs, 0, None)
    Xs = scaler.transform(Xs).astype(np.float32)

    return X_test, y_test, Xs, y_syn, le


def preprocess_eval_from_manifest(real_df, syn_df, feature_names, scaler, classes,
                                   train_row_ids, test_row_ids,
                                   label_col_override=None, clip_nonneg=False,
                                   min_class_samples=2):
    """Manifest-driven counterpart to preprocess_eval(): TRTR uses the EXACT
    manifest test partition (not a freshly re-derived train_test_split,
    which would NOT match the standardized protocol's row-id-based split --
    see split_manifest.py). TRTS (synthetic) handling is unchanged from
    preprocess_eval() -- synthetic CSVs carry no train/val/test partition
    concept, so there is no leakage risk in cleaning them independently.

    Real-test features are cleaned via ONE clean_df(real_df) call (matching
    how feature_names/scaler were originally fit) then sliced by
    test_row_ids -- never a second, separately-scoped clean_df(test-only)
    call, which would let clean_df's per-call constant-column drop silently
    zero out a real feature that merely happens to be constant within the
    test partition alone (see preprocess_train_from_manifest's docstring
    and the BCCC-MLP bug it fixes). NaN imputation uses TRAIN-partition
    medians recomputed from real_df (deterministic given the same seed/
    manifest -- reproducing a derived quantity from the train partition
    only, not deriving anything new from val/test/synthetic data). Scaling
    uses the ALREADY-FITTED scaler passed in (loaded from the checkpoint's
    scaler.pkl) -- it is never refit here.

    Returns: X_test, y_test, Xs, y_syn, le
    """
    if "dataset_row_id" not in real_df.index.names and real_df.index.name != "dataset_row_id":
        raise ValueError(
            "real_df must be indexed by dataset_row_id (see "
            "_shared_split_src.split_manifest.load_canonical()); "
            f"got index name {real_df.index.name!r}"
        )

    xr_df, yr_raw, label_col = clean_df(real_df, label_override=label_col_override)
    xr_df.index = real_df.index
    yr_raw.index = real_df.index

    label_counts = yr_raw.astype(str).value_counts()
    valid_labels = label_counts[label_counts >= min_class_samples].index
    dropped = set(label_counts.index) - set(valid_labels)
    if dropped:
        mask = yr_raw.astype(str).isin(valid_labels)
        yr_raw = yr_raw[mask]
        xr_df = xr_df[mask]

    xs_df, ys_raw, _ = clean_df(syn_df, label_col=label_col, label_override=label_col_override)

    le = LabelEncoder()
    le.fit(list(classes))
    known = set(str(c) for c in classes)

    ys_str = ys_raw.astype(str).map(lambda v: v if v in known else str(classes[0]))
    y_syn = le.transform(ys_str)

    for feat in feature_names:
        if feat not in xr_df.columns:
            xr_df[feat] = 0.0
        if feat not in xs_df.columns:
            xs_df[feat] = 0.0

    def _select(row_ids):
        ids = np.intersect1d(row_ids, xr_df.index.to_numpy())
        X = xr_df.loc[ids, feature_names].values.astype(np.float64)
        y_str = yr_raw.loc[ids].astype(str).map(lambda v: v if v in known else str(classes[0]))
        y = le.transform(y_str)
        return X, y

    X_train, _ = _select(train_row_ids)
    X_test, y_test = _select(test_row_ids)

    X_train[np.isinf(X_train)] = np.nan
    X_test[np.isinf(X_test)] = np.nan
    train_col_medians = np.nanmedian(X_train, axis=0)
    train_col_medians = np.where(np.isnan(train_col_medians), 0.0, train_col_medians)
    nan_mask = np.isnan(X_test)
    if nan_mask.any():
        idx = np.where(nan_mask)
        X_test[idx] = train_col_medians[idx[1]]

    X_test = scaler.transform(X_test).astype(np.float32)

    Xs = xs_df[feature_names].values
    if clip_nonneg:
        Xs = np.clip(Xs, 0, None)
    Xs = scaler.transform(Xs).astype(np.float32)

    return X_test, y_test, Xs, y_syn, le


# ---------------------------------------------------------------------------
# Metrics & saving
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, le):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "report": classification_report(y_true, y_pred, labels=list(range(len(le.classes_))), target_names=list(le.classes_), output_dict=True, zero_division=0),
        "classes": list(le.classes_),
    }


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def save_confusion(cm, classes, title, path):
    cm = np.asarray(cm)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap="Blues")
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, rotation=35, ha="right")
    plt.yticks(ticks, classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def save_summary_csv(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False)


def require_files(paths, *, description):
    missing = [str(p) for p in paths if not os.path.exists(p)]
    if missing:
        joined = "\n  - ".join(missing)
        raise FileNotFoundError(f"Missing {description}:\n  - {joined}")


def resolve_torch_weights(model_dir):
    best_path = os.path.join(model_dir, "model_best.pt")
    require_files([best_path], description="best detector checkpoint")
    return best_path


def resolve_joblib_model(model_dir):
    best_path = os.path.join(model_dir, "model_best.joblib")
    require_files([best_path], description="best detector checkpoint")
    return best_path


def save_training_curve(history, path, title):
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="train")
    plt.plot(history["val_loss"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# PyTorch utilities
# ---------------------------------------------------------------------------
def make_loader(X, y, batch_size, shuffle):
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


@torch.no_grad()
def predict_torch(model, X, batch_size=1024, device="cpu"):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.tensor(X[i:i+batch_size], dtype=torch.float32, device=device)
        out.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(out)


def train_torch_model(model, X_train, y_train, seed=42, batch_size=512, max_epochs=100,
                      patience=10, lr=1e-3, weight_decay=1e-5, device="cpu",
                      focal_gamma: float = 0.0):
    """Train a PyTorch model on X_train/y_train with early stopping on train loss.

    focal_gamma: exponent for Focal Loss.
        0.0  → standard class-weighted cross-entropy (default, backward-compatible).
        2.0  → recommended focal setting; improves minority-class recall significantly.
    """
    set_seed(seed)
    train_loader = make_loader(X_train, y_train, batch_size, shuffle=True)

    model = model.to(device)
    n_classes = int(np.max(y_train)) + 1
    counts = np.bincount(y_train, minlength=n_classes).astype(float)
    cls_w = counts.sum() / (len(counts) * (counts + 1e-9))
    cls_w = cls_w / cls_w.sum() * len(counts)
    cls_w_t = torch.tensor(cls_w, dtype=torch.float32, device=device)

    criterion = FocalLoss(weight=cls_w_t, gamma=focal_gamma, reduction="mean")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_state = None
    best_train = float("inf")
    wait = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_n = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * len(yb)
            tr_n += len(yb)

        tr = tr_loss / max(tr_n, 1)
        history["train_loss"].append(tr)
        history["val_loss"].append(tr)

        if tr < best_train:
            best_train = tr
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


# ---------------------------------------------------------------------------
# Standardized protocol (additive, backward-compatible): manifest-driven
# split + validation-balanced-accuracy checkpoint selection.
#
# Everything above this point (clean_df, preprocess_train, preprocess_eval,
# train_torch_model, ...) is UNCHANGED and still used, unmodified, by every
# existing training script and experiment variant. The two functions below
# are NEW, additive entry points used only by the "_standardized" training
# scripts written for the behavioural-detector protocol standardization --
# no existing script calls these, and no existing behavior changes.
# ---------------------------------------------------------------------------

def preprocess_train_from_manifest(real_df, train_row_ids, val_row_ids,
                                    label_col_override=None, min_class_samples=2,
                                    test_row_ids=None):
    """Manifest-driven counterpart to preprocess_train(): instead of doing
    its own internal train_test_split, this joins `real_df` (which MUST
    have a `dataset_row_id` index, as produced by
    _shared_split_src/split_manifest.py's load_canonical()) against the
    externally-supplied train/val row-ID arrays. This is what guarantees
    MLP, TabTransformer, and D2Former see the EXACT same rows in each split
    for a given dataset -- the row-ID arrays are the single source of
    truth, built once per dataset, not re-derived per detector.

    Scaler is fit on the train partition ONLY (never val or test) --
    matches preprocess_train()'s leakage-free contract, just against an
    externally-fixed partition instead of an internally re-derived one.

    test_row_ids (optional): if given, ALSO extracts X_test/y_test from the
    SAME cleaned xr_df/yr_raw computed for train/val (never a second,
    separately-scoped clean_df(test_df) call). This matters because
    clean_df() drops per-call-constant columns (`nunique(dropna=False) <=
    1`); calling it a second time on the test partition alone can silently
    drop a real, train-informative feature that merely happens to be
    constant within that particular slice (e.g. BCCC's derived
    timestamp_year/month features are constant within the test partition's
    narrower time window), which then gets zero-filled and corrupts that
    feature for every test row. Extracting test rows from the SAME xr_df
    that produced feature_names/scaler guarantees identical column
    definitions across train/val/test. Test rows are imputed with TRAIN
    medians and transformed with the TRAIN-fit scaler, exactly like val.

    Returns (test_row_ids=None, unchanged): X_train, y_train, X_val, y_val, le, scaler, feature_names, meta
    Returns (test_row_ids given): X_train, y_train, X_val, y_val, X_test, y_test, le, scaler, feature_names, meta
    """
    if "dataset_row_id" not in real_df.index.names and real_df.index.name != "dataset_row_id":
        raise ValueError(
            "real_df must be indexed by dataset_row_id (see "
            "_shared_split_src.split_manifest.load_canonical()); "
            f"got index name {real_df.index.name!r}"
        )

    xr_df, yr_raw, label_col = clean_df(real_df, label_override=label_col_override)
    xr_df.index = real_df.index  # clean_df preserves row order/index; reassert explicitly
    yr_raw.index = real_df.index

    label_counts = yr_raw.astype(str).value_counts()
    valid_labels = label_counts[label_counts >= min_class_samples].index
    dropped = set(label_counts.index) - set(valid_labels)
    if dropped:
        warnings.warn(
            f"Dropping {len(dropped)} rare label class(es) with < {min_class_samples} samples: "
            f"{sorted(dropped)}."
        )
        mask = yr_raw.astype(str).isin(valid_labels)
        yr_raw = yr_raw[mask]
        xr_df = xr_df[mask]

    le = LabelEncoder()
    le.fit(yr_raw.astype(str))

    feature_names = sorted(xr_df.columns)
    if not feature_names:
        raise ValueError("No numeric features in real data after cleaning.")

    def _select(row_ids):
        ids = np.intersect1d(row_ids, xr_df.index.to_numpy())
        X = xr_df.loc[ids, feature_names].values
        y = le.transform(yr_raw.loc[ids].astype(str))
        return X, y

    X_train, y_train = _select(train_row_ids)
    X_val, y_val = _select(val_row_ids)
    X_test = y_test = None
    if test_row_ids is not None:
        X_test, y_test = _select(test_row_ids)

    # Sanitize inf/NaN using TRAIN medians only (never val's/test's own
    # medians), matching preprocess_train()'s leakage-free convention for
    # its test split (detector_common.py:298-325).
    X_train = X_train.astype(np.float64)
    X_val = X_val.astype(np.float64)
    X_train[np.isinf(X_train)] = np.nan
    X_val[np.isinf(X_val)] = np.nan
    if X_test is not None:
        X_test = X_test.astype(np.float64)
        X_test[np.isinf(X_test)] = np.nan
    train_col_medians = np.nanmedian(X_train, axis=0)
    train_col_medians = np.where(np.isnan(train_col_medians), 0.0, train_col_medians)
    _to_fix = [X_train, X_val] + ([X_test] if X_test is not None else [])
    for X_ in _to_fix:
        nan_mask = np.isnan(X_)
        if nan_mask.any():
            idx = np.where(nan_mask)
            X_[idx] = train_col_medians[idx[1]]

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    if X_test is not None:
        X_test = scaler.transform(X_test).astype(np.float32)

    meta = {
        "seed": 42,
        "label_col": label_col,
        "n_real_total": int(len(real_df)),
        "n_real_train": int(len(X_train)),
        "n_real_val": int(len(X_val)),
        "n_features": int(len(feature_names)),
        "split_source": "manifest",
    }
    if X_test is not None:
        meta["n_real_test"] = int(len(X_test))

    if test_row_ids is not None:
        return X_train, y_train, X_val, y_val, X_test, y_test, le, scaler, feature_names, meta
    return X_train, y_train, X_val, y_val, le, scaler, feature_names, meta


def train_torch_model_valselect(model, X_train, y_train, X_val, y_val, seed=42,
                                 batch_size=512, max_epochs=300, patience=30,
                                 lr=1e-3, weight_decay=1e-5, device="cpu",
                                 focal_gamma: float = 0.0):
    """Standardized-protocol counterpart to train_torch_model(): checkpoint
    is selected by MAXIMUM real-validation balanced accuracy (equivalently
    minimum 1 - val_BA), per instruction #6 -- never train loss, never
    real-test performance, never synthetic performance. X_val/y_val must
    come from preprocess_train_from_manifest() (or an equivalent
    manifest-joined val partition), never from the test partition.
    """
    set_seed(seed)
    train_loader = make_loader(X_train, y_train, batch_size, shuffle=True)

    model = model.to(device)
    n_classes = int(max(np.max(y_train), np.max(y_val))) + 1
    counts = np.bincount(y_train, minlength=n_classes).astype(float)
    cls_w = counts.sum() / (len(counts) * (counts + 1e-9))
    cls_w = cls_w / cls_w.sum() * len(counts)
    cls_w_t = torch.tensor(cls_w, dtype=torch.float32, device=device)

    criterion = FocalLoss(weight=cls_w_t, gamma=focal_gamma, reduction="mean")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_state = None
    best_val_loss = float("inf")  # 1 - val_BA; lower is better
    wait = 0
    history = {"train_loss": [], "val_loss": [], "val_balanced_accuracy": []}

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_n = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * len(yb)
            tr_n += len(yb)

        tr = tr_loss / max(tr_n, 1)
        history["train_loss"].append(tr)

        y_val_pred = predict_torch(model, X_val, batch_size=1024, device=device)
        val_ba = balanced_accuracy_score(y_val, y_val_pred)
        val_loss = 1.0 - val_ba
        history["val_loss"].append(val_loss)
        history["val_balanced_accuracy"].append(val_ba)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if wait >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history
