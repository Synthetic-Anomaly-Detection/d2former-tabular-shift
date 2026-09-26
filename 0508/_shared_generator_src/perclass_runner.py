"""
Generic per-class runner for any tabular generator.

For each class in the dataset:
  1. Saves a temp CSV containing only that class's rows
  2. Runs the specified generator script on that single-class CSV
     (generator sees it as an unconditional problem → no class-conditional collapse)
  3. Reads the per-class output, re-attaches the label
  4. Combines all classes and shuffles

Usage:
  python perclass_runner.py \
    --data BCCC_merged.csv \
    --generator tabsyn_ddos.py \
    --output output_tabsyn_perclass/synthetic_bccc_tabsyn_perclass.csv \
    --multiply_factor 1.0 \
    --gen_args "--epochs 250 --batch_size 512"
"""
import argparse, os, sys, subprocess, tempfile, shutil
import numpy as np
import pandas as pd

SHARED_SRC = os.path.dirname(os.path.abspath(__file__))
if SHARED_SRC not in sys.path:
    sys.path.insert(0, SHARED_SRC)
from generator_common import _detect_label_col, set_seed


def _quantile_match_1d(x_real: np.ndarray, x_syn: np.ndarray) -> np.ndarray:
    """Map x_syn quantile distribution to match x_real."""
    if len(x_real) < 2 or np.nanstd(x_real) == 0:
        return x_syn.copy()
    real_sorted = np.sort(x_real[np.isfinite(x_real)])
    if len(real_sorted) == 0:
        return x_syn.copy()
    n_real = len(real_sorted)
    n_syn = len(x_syn)
    ranks = np.argsort(np.argsort(x_syn))
    q = ranks / max(n_syn - 1, 1)
    real_idx = np.clip((q * (n_real - 1)).astype(int), 0, n_real - 1)
    return real_sorted[real_idx].astype(x_syn.dtype)


def _apply_quantile_match(output_path: str, real_data_path: str) -> None:
    """Post-process synthetic CSV: match each feature's per-class distribution to real data."""
    print(f"\n[QM] Loading real data for quantile matching: {real_data_path}")
    df_real = pd.read_csv(real_data_path, low_memory=False)
    from generator_common import _detect_label_col
    label_col_real = _detect_label_col(df_real, None)

    df_syn = pd.read_csv(output_path, low_memory=False)
    label_col_syn = _detect_label_col(df_syn, None)

    feat_cols = [c for c in df_syn.columns
                 if c != label_col_syn and pd.api.types.is_numeric_dtype(df_syn[c])]
    print(f"[QM] Matching {len(feat_cols)} features for {df_syn[label_col_syn].nunique()} classes ...")

    for cls in df_syn[label_col_syn].unique():
        mask_syn  = df_syn[label_col_syn] == cls
        mask_real = df_real[label_col_real] == cls
        if not mask_real.any():
            continue
        for c in feat_cols:
            if c not in df_real.columns:
                continue
            x_real = pd.to_numeric(df_real.loc[mask_real, c], errors="coerce").dropna().values
            x_syn  = pd.to_numeric(df_syn.loc[mask_syn, c], errors="coerce").values
            if len(x_real) < 2:
                continue
            df_syn.loc[mask_syn, c] = _quantile_match_1d(x_real, x_syn)

    tmp_path = output_path + ".qm_tmp"
    df_syn.to_csv(tmp_path, index=False, float_format="%.8f")
    os.replace(tmp_path, output_path)  # atomic overwrite — avoids truncated file on crash
    print(f"[QM] Saved quantile-matched output → {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",            required=True, help="Full dataset CSV")
    parser.add_argument("--generator",       required=True, help="Generator script name (in _shared_generator_src/)")
    parser.add_argument("--output",          required=True, help="Final combined output CSV")
    parser.add_argument("--multiply_factor", type=float, default=1.0)
    parser.add_argument("--gen_args",        default="", help="Extra args to pass to generator (quoted string)")
    parser.add_argument("--seed",            type=int, default=42)
    parser.add_argument("--max_rows_per_class", type=int, default=None,
                        help="Cap training rows per class (for large datasets)")
    parser.add_argument("--quantile_match",  action="store_true",
                        help="Post-process: match synthetic feature distributions to real data per class")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print(f"Loading {args.data} ...")
    df = pd.read_csv(args.data, low_memory=False)
    label_col = _detect_label_col(df, None)
    classes = df[label_col].value_counts()
    total = len(df)
    print(f"Shape: {df.shape}  Label: {label_col!r}")
    print(f"Classes:\n{classes.to_string()}")

    gen_script = os.path.join(SHARED_SRC, args.generator)
    if not os.path.exists(gen_script):
        raise FileNotFoundError(f"Generator script not found: {gen_script}")

    tmpdir = tempfile.mkdtemp(prefix="perclass_")
    print(f"\nTemp dir: {tmpdir}")
    all_parts = []

    try:
        for cls_name in classes.index:
            df_cls = df[df[label_col] == cls_name].copy().reset_index(drop=True)
            n_real = len(df_cls)
            n_gen  = max(1, int(n_real * args.multiply_factor))
            print(f"\n{'='*60}")
            print(f"Class: {cls_name!r}  real={n_real:,}  generate={n_gen:,}")

            # Cap training rows if requested (for large datasets like CIC with 20M rows)
            if args.max_rows_per_class and len(df_cls) > args.max_rows_per_class:
                df_cls = df_cls.sample(n=args.max_rows_per_class, random_state=args.seed)
                print(f"  [max_rows_per_class={args.max_rows_per_class}] Capped to {len(df_cls):,} rows")

            # Save class-specific CSV (with label column so the generator can find it)
            cls_csv = os.path.join(tmpdir, f"class_{cls_name}.csv")
            df_cls.to_csv(cls_csv, index=False)

            # Output path for this class
            cls_out = os.path.join(tmpdir, f"synth_{cls_name}.csv")

            # Build command
            cmd = [
                sys.executable, gen_script,
                "--data", cls_csv,
                "--output", cls_out,
                "--multiply_factor", str(args.multiply_factor),
            ]
            if args.gen_args.strip():
                import shlex
                cmd.extend(shlex.split(args.gen_args))

            print(f"Running: {' '.join(cmd)}")
            result = subprocess.run(cmd, check=True, text=True)

            # Load output and ensure label is correct
            if not os.path.exists(cls_out):
                raise FileNotFoundError(f"Generator did not produce output: {cls_out}")
            df_out = pd.read_csv(cls_out, low_memory=False)

            # Enforce the correct label (generator may produce mixed labels on 1-class data)
            if label_col in df_out.columns:
                df_out[label_col] = cls_name
            else:
                df_out[label_col] = cls_name

            all_parts.append(df_out)
            print(f"  Loaded {len(df_out):,} synthetic rows for {cls_name!r}")

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    df_syn = pd.concat(all_parts, ignore_index=True).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    df_syn.to_csv(args.output, index=False, float_format="%.8f")
    print(f"\nSaved combined output → {args.output}")
    print(f"Shape: {df_syn.shape}")
    print(f"Synthetic class distribution:\n{df_syn[label_col].value_counts().to_string()}")

    if args.quantile_match:
        _apply_quantile_match(args.output, args.data)


if __name__ == "__main__":
    main()
