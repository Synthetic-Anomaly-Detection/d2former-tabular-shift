"""
Post-process a synthetic CSV by quantile-matching each feature per class
to match the real data's marginal distribution.

Preserves cross-feature correlations from the generator (rank ordering within
each class is unchanged) but corrects absolute value ranges so the detector
can classify correctly.

Usage:
  python quantile_match_perclass.py \
    --real   BCCC_merged.csv \
    --syn    synthetic_bccc_tabsyn_perclass.csv \
    --output synthetic_bccc_tabsyn_perclass_qm.csv
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path


def detect_label_col(df):
    for cand in ["label", "Label", "class", "Class", "attack_type", "category"]:
        if cand in df.columns:
            return cand
    # fallback: any column containing 'label'
    hits = [c for c in df.columns if "label" in c.lower()]
    if hits:
        return hits[0]
    raise ValueError("Cannot find label column")


def quantile_match_1d(x_real: np.ndarray, x_syn: np.ndarray, n_quantiles: int = 1000) -> np.ndarray:
    """Map x_syn values so their quantile distribution matches x_real."""
    if len(x_real) < 2 or np.std(x_real) == 0:
        return x_syn.copy()

    # Sort real values to get empirical CDF
    real_sorted = np.sort(x_real)
    n_real = len(real_sorted)

    # For each synthetic value, find its quantile rank within the synthetic distribution,
    # then map to the corresponding quantile in the real distribution.
    n_syn = len(x_syn)
    ranks = np.argsort(np.argsort(x_syn))  # rank of each element (0-indexed)
    # Normalize ranks to [0, 1]
    q = ranks / max(n_syn - 1, 1)
    # Map to real quantile indices
    real_idx = np.clip((q * (n_real - 1)).astype(int), 0, n_real - 1)
    return real_sorted[real_idx].astype(x_syn.dtype)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real",   required=True, help="Real dataset CSV")
    parser.add_argument("--syn",    required=True, help="Synthetic CSV to correct")
    parser.add_argument("--output", required=True, help="Output corrected CSV")
    parser.add_argument("--n_quantiles", type=int, default=1000)
    args = parser.parse_args()

    print(f"Loading real data: {args.real}")
    df_real = pd.read_csv(args.real, low_memory=False)
    label_col_real = detect_label_col(df_real)

    print(f"Loading synthetic data: {args.syn}")
    df_syn = pd.read_csv(args.syn, low_memory=False)
    label_col_syn = detect_label_col(df_syn)

    print(f"Real shape: {df_real.shape}  label={label_col_real!r}")
    print(f"Syn  shape: {df_syn.shape}  label={label_col_syn!r}")

    # Numeric feature columns (exclude label, timestamp-like strings)
    feature_cols = []
    for c in df_syn.columns:
        if c == label_col_syn:
            continue
        if pd.api.types.is_numeric_dtype(df_syn[c]):
            feature_cols.append(c)

    print(f"\nMatching {len(feature_cols)} numeric features per class ...")

    df_out = df_syn.copy()

    classes = df_syn[label_col_syn].unique()
    for cls in classes:
        mask_syn  = df_syn[label_col_syn] == cls
        mask_real = df_real[label_col_real] == cls

        n_syn_cls  = mask_syn.sum()
        n_real_cls = mask_real.sum()
        if n_real_cls == 0:
            print(f"  [{cls}] no real rows — skipping")
            continue

        print(f"  [{cls}]  syn={n_syn_cls:,}  real={n_real_cls:,}")

        for c in feature_cols:
            if c not in df_real.columns:
                continue
            x_real = pd.to_numeric(df_real.loc[mask_real, c], errors="coerce").dropna().values
            x_syn  = pd.to_numeric(df_syn.loc[mask_syn,  c], errors="coerce").values

            if len(x_real) < 2:
                continue

            x_matched = quantile_match_1d(x_real, x_syn, args.n_quantiles)
            df_out.loc[mask_syn, c] = x_matched

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.output, index=False, float_format="%.8f")
    print(f"\nSaved → {args.output}")
    print(f"Shape: {df_out.shape}")
    print(f"Label distribution:\n{df_out[label_col_syn].value_counts().to_string()}")


if __name__ == "__main__":
    main()
