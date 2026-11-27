# -*- coding: utf-8 -*-

import os
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class PreparedData:
    X_scaled: np.ndarray
    y: np.ndarray
    scaler: "StandardScaler"
    label_encoder: "LabelEncoder"
    label_col: str
    feature_names: List[str]
    continuous_idx: np.ndarray
    static_idx: np.ndarray
    feature_min: np.ndarray
    feature_max: np.ndarray
    nonnegative_idx: np.ndarray
    integer_idx: np.ndarray
    export_labels_as_original_numeric: bool
    name_to_original_label: Dict[str, object]
    timestamp_cols: List[str] = field(default_factory=list)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def load_csvs(paths: Sequence[str], max_rows: Optional[int] = None) -> pd.DataFrame:
    """Load one or more CSVs. max_rows is applied after shuffling to ensure class coverage."""
    if not paths:
        raise ValueError("No CSV paths provided")
    dfs = []
    for p in paths:
        df = pd.read_csv(p)
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0]
    # Shuffle before capping so sorted files (e.g. CICDDoS2019) get all classes represented.
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)
    if max_rows is not None and len(combined) > max_rows:
        combined = combined.iloc[:max_rows].reset_index(drop=True)
    return combined


def _detect_label_col(df: pd.DataFrame, label_col: Optional[str]) -> str:
    if label_col is not None:
        if label_col not in df.columns:
            raise ValueError(f"label_col='{label_col}' not found in columns")
        return label_col

    candidates = [c for c in df.columns if "label" in str(c).lower()]
    if not candidates:
        raise ValueError(
            "Could not detect label column (no column name contains 'label'). "
            "Pass --label_col explicitly."
        )
    # Prefer exact/clean matches first
    for preferred in ["label", " Label", " label", "LABEL"]:
        for c in candidates:
            if str(c) == preferred:
                return c
    return candidates[0]


def _map_numeric_labels_to_names(y_raw: pd.Series) -> Tuple[pd.Series, bool, Dict[str, object]]:
    """Map numeric 0/1 labels to Benign/Attack.

    Returns: (mapped_series, did_map, name_to_original_label)

    We keep export_labels_as_original_numeric=False for now (labels become strings).
    """

    y_str = y_raw.astype(str).str.strip()

    # Common case in these SDN dumps: 0/1 or 0.0/1.0
    numeric_like = y_str.replace({"0.0": "0", "1.0": "1"})
    uniq = set(numeric_like.unique().tolist())
    if uniq.issubset({"0", "1"}):
        mapping = {"0": "Benign", "1": "Attack"}
        mapped = numeric_like.map(mapping)
        return mapped, True, {}

    return y_str, False, {}


def _drop_obvious_non_features(df: pd.DataFrame) -> List[str]:
    drop_cols: List[str] = []
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in {"flow_id", "flow id", "flowid", "unnamed"}:
            drop_cols.append(c)
            continue
        # Drop host/address identifiers, but keep detector features like
        # dt, timestamp, src_port, dst_port, tcp.srcport, and tcp.dstport.
        if any(token in cl for token in ["source ip", "src ip", "src_ip", "ip.src"]):
            drop_cols.append(c)
            continue
        if any(token in cl for token in ["destination ip", "dst ip", "dest ip", "dst_ip", "ip.dst"]):
            drop_cols.append(c)
            continue
    df.drop(columns=drop_cols, inplace=True, errors="ignore")
    return drop_cols


def _coerce_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    # Drop all-NaN columns
    all_nan = out.columns[out.isna().all()].tolist()
    if all_nan:
        out.drop(columns=all_nan, inplace=True)
    # Fill remaining NaNs with median
    if out.shape[1] > 0:
        out = out.fillna(out.median(numeric_only=True))
    return out


def _infer_static_indices(X_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Heuristic split of features into continuous vs static/discrete.

    A feature is treated as static if it has a small number of unique values.
    """

    n_rows, n_cols = X_raw.shape
    if n_cols == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    static = []
    cont = []
    for j in range(n_cols):
        col = X_raw[:, j]
        # Unique count on rounded values to stabilize floating noise
        uniq = np.unique(np.round(col.astype(np.float64), 6))
        u = len(uniq)
        # Static if low cardinality or very low ratio
        if u <= 20 or (u <= 100 and u / max(n_rows, 1) <= 0.01):
            static.append(j)
        else:
            cont.append(j)

    return np.array(cont, dtype=int), np.array(static, dtype=int)


def preprocess(df: pd.DataFrame, label_col: Optional[str] = None) -> PreparedData:
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    print(f"\n  Loading {getattr(df, 'attrs', {}).get('source', 'dataframe')} ...")

    label_col = _detect_label_col(df, label_col)
    y_raw = df[label_col]
    y_mapped, did_map, name_to_original_label = _map_numeric_labels_to_names(y_raw)

    le = LabelEncoder()
    y = le.fit_transform(y_mapped)

    df.drop(columns=[label_col], inplace=True)

    dropped = _drop_obvious_non_features(df)
    if dropped:
        print(f"  Dropped   : {dropped}")

    # Convert datetime-like string columns to Unix seconds float so generators
    # can learn the timestamp distribution alongside other features.
    timestamp_cols: List[str] = []
    for c in list(df.columns):
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        parsed = pd.to_datetime(df[c], errors='coerce', infer_datetime_format=True)
        if len(parsed) > 0 and parsed.notna().mean() > 0.5:
            valid = parsed.notna()
            unix_sec = pd.Series(np.nan, index=parsed.index, dtype=np.float64)
            unix_sec[valid] = parsed[valid].astype(np.int64) / 1e9
            df[c] = unix_sec
            timestamp_cols.append(str(c))
            print(f"  Timestamp : {str(c)!r} → Unix seconds float")

    feat_df = _coerce_numeric_frame(df)

    feature_names = [str(c) for c in feat_df.columns]
    X_raw = feat_df.values.astype(np.float32)

    cont_idx, static_idx = _infer_static_indices(X_raw)
    feature_min = np.nanmin(X_raw, axis=0).astype(np.float32)
    feature_max = np.nanmax(X_raw, axis=0).astype(np.float32)
    nonnegative_idx = np.where(feature_min >= 0.0)[0].astype(int)
    integer_idx = []
    for j in range(X_raw.shape[1]):
        col = X_raw[:, j].astype(np.float64)
        finite = np.isfinite(col)
        if finite.any() and np.allclose(col[finite], np.round(col[finite]), atol=1e-6):
            integer_idx.append(j)
    integer_idx = np.asarray(integer_idx, dtype=int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw).astype(np.float32)

    print(f"\n  Raw shape : {len(df):,} rows × {len(df.columns) + 1:,} cols")
    print(f"  Label col : {label_col!r}")
    if did_map:
        print(f"  Note      : Numeric labels mapped → {list(le.classes_)}")
    print(f"  Features  : {len(feature_names)} (continuous={len(cont_idx)}, static={len(static_idx)})")
    print(f"  Classes   : {list(le.classes_)}")

    # Class distribution
    try:
        counts = np.bincount(y)
        total = counts.sum()
        print("\n  Class distribution:")
        for i, cname in enumerate(le.classes_):
            pct = 100.0 * counts[i] / max(total, 1)
            print(f"    {cname:<50} → {counts[i]:>10,}  ({pct:>4.1f}%)")
    except Exception:
        pass

    print(f"\n  Final X   : {X_scaled.shape}")

    return PreparedData(
        X_scaled=X_scaled,
        y=y.astype(np.int64),
        scaler=scaler,
        label_encoder=le,
        label_col=str(label_col),
        feature_names=feature_names,
        continuous_idx=cont_idx,
        static_idx=static_idx,
        feature_min=feature_min,
        feature_max=feature_max,
        nonnegative_idx=nonnegative_idx,
        integer_idx=integer_idx,
        export_labels_as_original_numeric=False,
        name_to_original_label=name_to_original_label,
        timestamp_cols=timestamp_cols,
    )


def nearest_neighbor_static_fill(
    X_real_sc: np.ndarray,
    y_real: np.ndarray,
    X_syn_sc: np.ndarray,
    y_syn: np.ndarray,
    continuous_idx: np.ndarray,
    static_idx: np.ndarray,
    max_real_nn_rows: int = 10000,
) -> np.ndarray:
    """Replace static features in synthetic samples with nearest real neighbors (class-conditional).

    Operates fully in *scaled* space, so the caller can later inverse-transform via restore_dataframe.
    """

    if static_idx is None or len(static_idx) == 0:
        return X_syn_sc

    X_out = np.array(X_syn_sc, copy=True)

    # If continuous_idx empty, fall back to copying a random real row's static features per class.
    use_cont = continuous_idx is not None and len(continuous_idx) > 0

    # Fit per-class NN over continuous features
    from sklearn.neighbors import NearestNeighbors

    for cid in np.unique(y_syn):
        real_mask = y_real == cid
        syn_mask = y_syn == cid
        if not np.any(syn_mask):
            continue
        if not np.any(real_mask):
            # nothing to match against
            continue

        syn_rows = np.where(syn_mask)[0]
        real_rows = X_real_sc[real_mask]
        # Cap real rows used for NN to avoid OOM on large classes (e.g. 284K → 10K).
        # Quality loss is minimal: we only need representative static feature values.
        if len(real_rows) > max_real_nn_rows:
            subset = np.random.choice(len(real_rows), max_real_nn_rows, replace=False)
            real_rows_nn = real_rows[subset]
        else:
            real_rows_nn = real_rows
        if use_cont:
            nn = NearestNeighbors(n_neighbors=1, algorithm="auto")
            # Guard real data against NaN (replace with feature mean = 0 in scaled space)
            X_real_cont = np.nan_to_num(real_rows_nn[:, continuous_idx], nan=0.0)
            nn.fit(X_real_cont)
            # Guard synthetic query against NaN
            X_syn_cont = np.nan_to_num(X_out[syn_rows][:, continuous_idx], nan=0.0)
            idx = nn.kneighbors(X_syn_cont, return_distance=False).reshape(-1)
            # Use fancy indexing to modify X_out in-place (boolean mask chaining creates copies)
            X_out[np.ix_(syn_rows, static_idx)] = real_rows_nn[idx][:, static_idx]
        else:
            choice = np.random.randint(0, real_rows_nn.shape[0], size=len(syn_rows))
            X_out[np.ix_(syn_rows, static_idx)] = real_rows_nn[choice][:, static_idx]

    return X_out


def restore_dataframe(
    X_scaled: np.ndarray,
    prepared: PreparedData,
    force_string_labels: bool,
    y: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    # Clip extreme values in scaled space before inverse_transform to prevent float32 overflow.
    # TabDDPM can generate values far outside the training range; ±10σ covers any real sample.
    X_scaled = np.clip(np.nan_to_num(X_scaled, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
    X_raw = prepared.scaler.inverse_transform(X_scaled).astype(np.float32)
    if len(prepared.nonnegative_idx) > 0:
        X_raw[:, prepared.nonnegative_idx] = np.maximum(X_raw[:, prepared.nonnegative_idx], 0.0)
    if len(prepared.integer_idx) > 0:
        X_raw[:, prepared.integer_idx] = np.round(X_raw[:, prepared.integer_idx])
    if getattr(prepared, "feature_min", None) is not None and getattr(prepared, "feature_max", None) is not None:
        X_raw = np.minimum(np.maximum(X_raw, prepared.feature_min), prepared.feature_max)
    df = pd.DataFrame(X_raw, columns=prepared.feature_names)

    # Convert Unix-seconds back to ISO datetime strings for timestamp columns.
    # Clip to [feature_min, feature_max] range before converting so generated
    # timestamps stay within the real data's capture window.
    ts_cols = getattr(prepared, 'timestamp_cols', None) or []
    if ts_cols:
        import datetime as _dt_mod
        for c in ts_cols:
            if c in df.columns:
                col_idx = prepared.feature_names.index(c)
                ts_min = float(prepared.feature_min[col_idx])
                ts_max = float(prepared.feature_max[col_idx])
                df[c] = df[c].apply(
                    lambda v, _m=_dt_mod, mn=ts_min, mx=ts_max: _m.datetime.utcfromtimestamp(
                        float(np.clip(v, mn, mx))
                    ).strftime('%Y-%m-%d %H:%M:%S.%f')
                )

    if y is None:
        y = prepared.y

    labels = prepared.label_encoder.inverse_transform(np.asarray(y).astype(int))
    if force_string_labels:
        labels = pd.Series(labels).astype(str)

    df[prepared.label_col] = labels

    # Put label first for readability
    cols = [prepared.label_col] + [c for c in df.columns if c != prepared.label_col]
    return df[cols]


def save_loss_plot(losses: Sequence[float], title: str, out_dir: str) -> None:
    try:
        import matplotlib.pyplot as plt

        os.makedirs(out_dir, exist_ok=True)
        plt.figure(figsize=(6, 4))
        plt.plot(losses)
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "loss.png"), dpi=160)
        plt.close()
    except Exception:
        return


def save_dist_plot(
    X_real_sc: np.ndarray,
    X_syn_sc: np.ndarray,
    feature_names: Sequence[str],
    out_dir: str,
    title: str,
    max_features: int = 8,
) -> None:
    try:
        import matplotlib.pyplot as plt

        os.makedirs(out_dir, exist_ok=True)
        n_feat = min(int(max_features), len(feature_names))
        if n_feat <= 0:
            return

        plt.figure(figsize=(12, 2.2 * n_feat))
        for i in range(n_feat):
            ax = plt.subplot(n_feat, 1, i + 1)
            ax.hist(X_real_sc[:, i], bins=50, alpha=0.5, density=True, label="Real")
            ax.hist(X_syn_sc[:, i], bins=50, alpha=0.5, density=True, label="Synthetic")
            ax.set_title(str(feature_names[i]))
            if i == 0:
                ax.legend(loc="upper right")
        plt.suptitle(title)
        plt.tight_layout(rect=(0, 0, 1, 0.98))
        plt.savefig(os.path.join(out_dir, "dist.png"), dpi=160)
        plt.close()
    except Exception:
        return


def snap_static_to_support(X_syn_sc, X_real_sc, static_idx):
    """[extended fix] Replace NN row-copying.
    For each low-cardinality ("static") feature independently, map the GENERATED value to the
    nearest value observed for that feature in the real training rows (its marginal support).
    Values come from the generator; only discretisation is applied. No real row is copied."""
    X_out = np.array(X_syn_sc, copy=True)
    if static_idx is None or len(static_idx) == 0:
        return X_out
    for j in static_idx:
        sup = np.unique(np.round(np.nan_to_num(X_real_sc[:, j]).astype(np.float64), 6))
        v = np.nan_to_num(X_out[:, j]).astype(np.float64)
        pos = np.clip(np.searchsorted(sup, v), 1, len(sup) - 1) if len(sup) > 1 else np.zeros(len(v), int)
        if len(sup) > 1:
            left, right = sup[pos - 1], sup[pos]
            X_out[:, j] = np.where(np.abs(v - left) <= np.abs(right - v), left, right)
        else:
            X_out[:, j] = sup[0]
    return X_out
