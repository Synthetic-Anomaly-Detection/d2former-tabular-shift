#!/usr/bin/env python3
"""
Per-class CTGAN generator — fixes the Suspicious class collapse problem on BCCC.

Why per-class?
  Joint training: CTGAN sees Attack(32.6%) + Benign(58.9%) + Suspicious(8.4%) together.
  In 227D space, the minority Suspicious cluster gets absorbed into the nearest major
  cluster during training → 0 Suspicious rows in output.

  Per-class: each CTGAN sees only ONE class, learns that distribution fully,
  then we sample proportionally and combine. Every class is guaranteed in the output.

Designed to work with the cleaned data from preprocess_bccc.py:
  - Expects log1p-transformed features already in the CSV
  - Saves output in same scale (log1p), consistent with BCCC_merged_clean.csv
    so the detector trained on clean data can evaluate correctly.

Usage:
  python ctgan_perclass.py \\
    --data BCCC_merged_clean.csv \\
    --multiply_factor 1.0 \\
    --output output_ctgan_clean/synthetic_bccc_ctgan_clean.csv \\
    --epochs 150 \\
    --batch_size 500
"""

import argparse
import os
import sys
import random
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SHARED_SRC = os.path.dirname(os.path.abspath(__file__))
if SHARED_SRC not in sys.path:
    sys.path.insert(0, SHARED_SRC)

from generator_common import set_seed, _detect_label_col

HAS_SDV = False
HAS_PKG_CTGAN = False

try:
    from sdv.metadata import SingleTableMetadata
    from sdv.single_table import CTGANSynthesizer as SDV_CTGAN
    HAS_SDV = True
except Exception:
    pass

try:
    from ctgan import CTGAN as PKG_CTGAN
    HAS_PKG_CTGAN = True
except Exception:
    pass

if not (HAS_SDV or HAS_PKG_CTGAN):
    raise ImportError("Install 'sdv' or 'ctgan': pip install sdv")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data",            required=True, help="Path to BCCC_merged_clean.csv")
    p.add_argument("--output",          required=True, help="Output synthetic CSV path")
    p.add_argument("--multiply_factor", type=float, default=1.0,
                   help="Scale synthetic size relative to real (default 1.0 = same size)")
    p.add_argument("--epochs",          type=int, default=150)
    p.add_argument("--batch_size",      type=int, default=500)
    p.add_argument("--max_rows_per_class", type=int, default=None,
                   help="Cap rows per class used for training (speed vs quality trade-off)")
    p.add_argument("--max_train_rows",  type=int, default=None,
                   help="Cap total rows loaded from CSV (stratified shuffle) to reduce RAM usage.")
    p.add_argument("--seed",            type=int, default=42)
    p.add_argument("--no_sdv",          action="store_true",
                   help="Force raw ctgan package instead of SDV (faster, avoids GMM column expansion)")
    p.add_argument("--quantile_match",  action="store_true",
                   help="Post-process: match synthetic feature distributions to real data per class")
    return p.parse_args()


def train_ctgan_sdv(df_class, label_col, epochs, batch_size):
    """Train CTGANSynthesizer (SDV) on a single-class dataframe.

    Forces all numeric columns to sdtype='numerical' so SDV does NOT
    treat zero-inflated / low-cardinality columns as discrete.
    The label column (constant within class) is declared categorical.
    Non-numeric/metadata columns (e.g. 'activity') are dropped before fitting.
    """
    import numpy as np

    # Drop non-numeric, non-label columns (metadata like 'activity')
    keep_cols = [c for c in df_class.columns
                 if c == label_col or pd.api.types.is_numeric_dtype(df_class[c])]
    df_fit = df_class[keep_cols].copy()

    meta = SingleTableMetadata()
    meta.detect_from_dataframe(df_fit)

    # Override SDV's auto-detection: force every numeric column to 'numerical'
    # so CTGAN doesn't treat zero-inflated features as discrete.
    for col in df_fit.columns:
        if col == label_col:
            meta.update_column(col, sdtype="categorical")
        elif pd.api.types.is_numeric_dtype(df_fit[col]):
            meta.update_column(col, sdtype="numerical")

    synth = SDV_CTGAN(metadata=meta, epochs=epochs, batch_size=batch_size,
                      verbose=False)
    synth.fit(df_fit)
    return synth, keep_cols


def train_ctgan_pkg(df_class, label_col, epochs, batch_size):
    """Train ctgan.CTGAN on a single-class dataframe."""
    discrete_cols = [c for c in df_class.columns
                     if df_class[c].dtype == object or c == label_col]
    model = PKG_CTGAN(epochs=epochs, batch_size=batch_size, verbose=False)
    model.fit(df_class, discrete_columns=discrete_cols)
    return model


def sample_ctgan(model, n, label_col, class_name, use_sdv):
    """Sample n rows, enforce the label value."""
    if use_sdv:
        syn = model.sample(num_rows=n)
    else:
        syn = model.sample(n)
    # Overwrite label column (CTGAN may generate wrong values since it's constant)
    if label_col in syn.columns:
        syn[label_col] = class_name
    else:
        syn[label_col] = class_name
    return syn


def main():
    args = parse_args()
    set_seed(args.seed)

    print(f"Loading {args.data} ...")
    df = pd.read_csv(args.data)
    label_col = _detect_label_col(df, None)
    # Record original class counts BEFORE any subsampling so that multiply_factor
    # is applied relative to the real dataset size, not the training subset size.
    original_classes = df[label_col].value_counts()
    # Pre-sample to reduce RAM before per-class capping (stratified to preserve class distribution)
    if args.max_train_rows and len(df) > args.max_train_rows:
        df = df.groupby(label_col, group_keys=False).apply(
            lambda g: g.sample(
                n=max(1, int(len(g) / len(df) * args.max_train_rows)),
                random_state=args.seed,
            )
        ).sample(frac=1, random_state=args.seed).reset_index(drop=True)
        print(f"  [max_train_rows={args.max_train_rows}] Sampled to {len(df):,} rows (training only; output size based on original {len(original_classes.index)} classes)")
    classes = df[label_col].value_counts()
    print(f"  Shape: {df.shape}, Label: {label_col!r}")
    print(f"  Class distribution:\n{classes.to_string()}")
    total_real = original_classes.sum()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    use_sdv = HAS_SDV and not args.no_sdv  # prefer SDV unless --no_sdv

    import numpy as np
    import datetime as _dt_mod

    # Sanitize: replace inf→NaN→median (cov features blow up when mean≈0)
    num_cols_all = df.select_dtypes(include=[np.number]).columns.tolist()
    df[num_cols_all] = df[num_cols_all].replace([np.inf, -np.inf], np.nan)
    col_medians = df[num_cols_all].median()
    df[num_cols_all] = df[num_cols_all].fillna(col_medians)
    print(f"Sanitized inf/NaN in {len(num_cols_all)} numeric columns")

    # Convert datetime-like string columns to Unix seconds float so CTGAN can
    # learn the timestamp distribution. Converted back to ISO string after sampling.
    ts_col_names = []
    ts_col_bounds = {}  # {col: (min_sec, max_sec)} from training data
    for c in df.columns:
        if c == label_col or pd.api.types.is_numeric_dtype(df[c]):
            continue
        parsed = pd.to_datetime(df[c], errors='coerce', infer_datetime_format=True)
        if len(parsed) > 0 and parsed.notna().mean() > 0.5:
            valid = parsed.notna()
            unix_sec = pd.Series(np.nan, index=parsed.index, dtype=np.float64)
            unix_sec[valid] = parsed[valid].astype(np.int64) / 1e9
            # Use valid-only min/max to exclude NaT sentinels (-9.22e18)
            ts_col_bounds[c] = (float(unix_sec[valid].min()), float(unix_sec[valid].max()))
            df[c] = unix_sec
            ts_col_names.append(c)
            print(f"  Timestamp: {c!r} → Unix seconds float "
                  f"[{ts_col_bounds[c][0]:.0f}, {ts_col_bounds[c][1]:.0f}]")

    synthetic_parts = []

    # Checkpoint dir: same location as output, one file per class.
    # Allows resuming without re-training completed classes if a later class fails.
    ckpt_dir = os.path.dirname(os.path.abspath(args.output))
    ckpt_base = os.path.splitext(os.path.basename(args.output))[0]

    for class_name, class_count in classes.items():
        # Resume from checkpoint if available
        ckpt_file = os.path.join(ckpt_dir, f"{ckpt_base}_ckpt_{class_name}.csv")
        if os.path.exists(ckpt_file):
            print(f"\n[{class_name}] Checkpoint found — skipping training, loading {ckpt_file}")
            synthetic_parts.append(pd.read_csv(ckpt_file, low_memory=False))
            continue

        df_class = df[df[label_col] == class_name].copy().reset_index(drop=True)

        # Optionally cap training rows per class (faster, slight quality trade-off)
        if args.max_rows_per_class and len(df_class) > args.max_rows_per_class:
            df_class = df_class.sample(n=args.max_rows_per_class,
                                        random_state=args.seed).reset_index(drop=True)
            print(f"\n[{class_name}] Capped training to {args.max_rows_per_class:,} rows")

        n_train = len(df_class)
        if n_train < 2:
            print(f"\n[{class_name}] Only {n_train} row(s) — skipping (too small for CTGAN)")
            continue

        # Target synthetic count: proportional to ORIGINAL real class size × multiply_factor
        # (use original_classes so max_train_rows subsampling doesn't shrink the output)
        n_target = max(1, int(original_classes.get(class_name, class_count) * args.multiply_factor))

        print(f"\n[{class_name}] Training CTGAN on {n_train:,} rows → sampling {n_target:,} ...")

        # Drop label column from features during training, add back after sampling
        # (keeps CTGAN from wasting capacity on a constant column)
        feat_df = df_class.drop(columns=[label_col])

        if use_sdv:
            model, keep_cols = train_ctgan_sdv(df_class, label_col, args.epochs, args.batch_size)
            syn = sample_ctgan(model, n_target, label_col, class_name, use_sdv=True)
            # Restore any dropped metadata cols as NaN so output schema is consistent
            for c in df.columns:
                if c not in syn.columns:
                    syn[c] = np.nan
        else:
            feat_df_for_pkg = df_class.copy()
            discrete_cols = [c for c in feat_df_for_pkg.columns
                             if feat_df_for_pkg[c].dtype == object or c == label_col]
            # Guard: fill any residual NaN in continuous cols before CTGAN fit.
            # Global fillna(median) above can miss columns whose median is itself NaN
            # (e.g. a feature that is all-NaN for a specific class subset).
            continuous_cols = [c for c in feat_df_for_pkg.columns if c not in discrete_cols]
            nan_count = feat_df_for_pkg[continuous_cols].isnull().sum().sum()
            if nan_count > 0:
                print(f"  Warning: {nan_count} residual NaN in continuous cols — filling with column median (0 fallback)")
                per_col_median = feat_df_for_pkg[continuous_cols].median().fillna(0)
                feat_df_for_pkg[continuous_cols] = feat_df_for_pkg[continuous_cols].fillna(per_col_median)
            model = PKG_CTGAN(epochs=args.epochs, batch_size=args.batch_size, verbose=False)
            model.fit(feat_df_for_pkg, discrete_columns=discrete_cols)
            syn_raw = model.sample(n_target)
            syn_raw[label_col] = class_name
            syn = syn_raw

        print(f"  Sampled {len(syn):,} rows for class {class_name!r}")
        # Save checkpoint so a later failure doesn't force re-training this class
        syn.to_csv(ckpt_file, index=False)
        print(f"  Checkpoint saved → {ckpt_file}")
        synthetic_parts.append(syn)

    # Combine all classes
    df_syn = pd.concat(synthetic_parts, ignore_index=True)
    # Shuffle so classes are not in blocks
    df_syn = df_syn.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    # Clip numeric columns to non-negative where original was non-negative
    # (CTGAN can generate small negatives for features that should be >= 0)
    num_cols = df_syn.select_dtypes(include=[np.number]).columns
    for c in num_cols:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]) and df[c].min() >= 0:
            df_syn[c] = df_syn[c].clip(lower=0.0)

    # Convert Unix-seconds back to ISO datetime strings for timestamp columns.
    # Clip to training data's [min, max] range to prevent out-of-range timestamps.
    for c in ts_col_names:
        if c in df_syn.columns:
            mn, mx = ts_col_bounds.get(c, (0.0, 2e10))
            # Use the valid max as fallback for NaN (SDV may generate NaN for rows
            # corresponding to missing-value slots in the training data)
            fallback_ts = max(mn, mx)
            df_syn[c] = df_syn[c].apply(
                lambda v, _m=_dt_mod, mn=mn, mx=mx, fb=fallback_ts: _m.datetime.utcfromtimestamp(
                    float(np.clip(fb if (v != v) else v, mn, mx))
                ).strftime('%Y-%m-%d %H:%M:%S.%f')
            )

    df_syn.to_csv(args.output, index=False)
    print(f"\nSaved synthetic data → {args.output}")
    print(f"  Shape: {df_syn.shape}")
    print(f"  Synthetic class distribution:\n{df_syn[label_col].value_counts().to_string()}")
    print(f"  Real class distribution:\n{classes.to_string()}")

    if args.quantile_match:
        print(f"\n[QM] Applying quantile matching using {args.data} ...")
        df_real_qm = pd.read_csv(args.data)
        df_syn_qm  = pd.read_csv(args.output, low_memory=False)
        feat_cols = [c for c in df_syn_qm.columns
                     if c != label_col and pd.api.types.is_numeric_dtype(df_syn_qm[c])]
        for cls in df_syn_qm[label_col].unique():
            mask_s = df_syn_qm[label_col] == cls
            mask_r = df_real_qm[label_col] == cls
            if not mask_r.any():
                continue
            for c in feat_cols:
                if c not in df_real_qm.columns:
                    continue
                x_r = pd.to_numeric(df_real_qm.loc[mask_r, c], errors="coerce").dropna().values
                x_s = pd.to_numeric(df_syn_qm.loc[mask_s, c], errors="coerce").values
                if len(x_r) < 2:
                    continue
                real_sorted = np.sort(x_r[np.isfinite(x_r)])
                n_r = len(real_sorted)
                ranks = np.argsort(np.argsort(x_s))
                q = ranks / max(len(x_s) - 1, 1)
                real_idx = np.clip((q * (n_r - 1)).astype(int), 0, n_r - 1)
                df_syn_qm.loc[mask_s, c] = real_sorted[real_idx].astype(x_s.dtype)
        df_syn_qm.to_csv(args.output, index=False, float_format="%.8f")
        print(f"[QM] Saved quantile-matched output → {args.output}")


if __name__ == "__main__":
    main()
