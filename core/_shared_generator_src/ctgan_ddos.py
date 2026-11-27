# -*- coding: utf-8 -*-
"""
CTGAN baseline for DDoS tabular synthesis.
Uses the shared preprocessing logic and the SDV CTGANSynthesizer when available.
Generation count is proportional to real class distribution via --multiply_factor.
"""

import argparse
import os
import sys
import warnings
from collections import Counter

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHARED_SRC = os.path.dirname(os.path.abspath(__file__))
if SHARED_SRC not in sys.path:
    sys.path.insert(0, SHARED_SRC)

from generator_common import load_csvs, preprocess, restore_dataframe, save_dist_plot, set_seed, _detect_label_col

warnings.filterwarnings("ignore")

import pandas as pd

HAS_SDV = False
HAS_PKG_CTGAN = False

try:
    from sdv.metadata import SingleTableMetadata
    from sdv.single_table import CTGANSynthesizer as SDV_CTGAN

    HAS_SDV = True
except Exception:
    SingleTableMetadata = None
    SDV_CTGAN = None

try:
    from ctgan import CTGAN as PKG_CTGAN

    HAS_PKG_CTGAN = True
except Exception:
    PKG_CTGAN = None

if not (HAS_SDV or HAS_PKG_CTGAN):  # pragma: no cover
    raise ImportError(
        "CTGAN requires either 'sdv' or 'ctgan'. "
        "Install one of: pip install sdv  OR  pip install ctgan"
    )


class Config:
    OUTPUT_DIR = "./output_ctgan"
    CHECKPOINT_DIR = "./checkpoints_ctgan"
    EPOCHS = 300
    BATCH_SIZE = 500
    SEED = 42


cfg = Config()
set_seed(cfg.SEED)


def save_ctgan_loss_artifacts(loss_df, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    if loss_df is None:
        with open(os.path.join(out_dir, "training_loss_note.txt"), "w") as f:
            f.write("Training loss was not available from the selected CTGAN backend.\n")
        return

    if not isinstance(loss_df, pd.DataFrame):
        try:
            loss_df = pd.DataFrame(loss_df)
        except Exception:
            with open(os.path.join(out_dir, "training_loss_note.txt"), "w") as f:
                f.write("Training loss existed but could not be converted to a table.\n")
            return

    loss_path = os.path.join(out_dir, "training_loss.csv")
    loss_df.to_csv(loss_path, index=False)

    numeric_cols = loss_df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        with open(os.path.join(out_dir, "training_loss_note.txt"), "w") as f:
            f.write("Training loss table was saved, but no numeric columns were available for plotting.\n")
        return

    x_col = None
    for c in ["Epoch", "epoch", "epochs", "step", "Step"]:
        if c in loss_df.columns:
            x_col = c
            break

    plt.figure(figsize=(8, 5))
    x = loss_df[x_col] if x_col is not None else np.arange(1, len(loss_df) + 1)
    for c in numeric_cols:
        if c == x_col:
            continue
        plt.plot(x, loss_df[c], label=c)
    if len([c for c in numeric_cols if c != x_col]) == 0:
        c0 = numeric_cols[0]
        plt.plot(x, loss_df[c0], label=c0)
    plt.xlabel(x_col if x_col is not None else "step")
    plt.ylabel("loss")
    plt.title("CTGAN Training Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_loss.png"), dpi=160)
    plt.close()


def sample_per_class(backend: str, synthesizer, label_col, class_value, n):
    chunk_size = 50000

    def iter_chunks(total):
        remaining = int(total)
        while remaining > 0:
            take = min(chunk_size, remaining)
            yield take
            remaining -= take

    if backend == "sdv":
        try:
            from sdv.sampling import Condition

            parts = []
            for take in iter_chunks(n):
                cond = Condition({label_col: class_value}, num_rows=take)
                parts.append(synthesizer.sample_from_conditions([cond]))
            return pd.concat(parts, ignore_index=True)
        except Exception:
            # Backwards-compatible fallback for older SDV APIs.
            parts = []
            for take in iter_chunks(n):
                conditions = pd.DataFrame({label_col: [class_value] * take})
                parts.append(synthesizer.sample_from_conditions([conditions]))
            return pd.concat(parts, ignore_index=True)

    parts = []
    for take in iter_chunks(n):
        parts.append(synthesizer.sample(take, condition_column=label_col, condition_value=class_value))
    return pd.concat(parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="CTGAN for DDoS generation")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--label_col", default=None)
    parser.add_argument(
        "--max_train_rows",
        type=int,
        default=None,
        help="Optional cap on training rows to speed up SDV preprocessing/fit.",
    )
    parser.add_argument("--multiply_factor", type=float, default=1.0,
                        help="Generate (class_count * multiply_factor) samples per class.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=500)
    parser.add_argument(
        "--backend",
        choices=["sdv", "ctgan"],
        default="sdv" if HAS_SDV else "ctgan",
        help="Which CTGAN implementation to use. 'sdv' is default when available.",
    )
    parser.add_argument(
        "--pac",
        type=int,
        default=10,
        help="Only used for the 'ctgan' backend. Batch size must be divisible by pac.",
    )
    parser.add_argument("--output", default="./output_ctgan/synthetic_ddos.csv")
    parser.add_argument(
        "--max_rows_per_class",
        type=int,
        default=None,
        help="Cap training rows per class to reduce memory and ensure minority classes are represented.",
    )
    parser.add_argument("--generate_only", action="store_true",
                        help="Load checkpoints_ctgan/ctgan.pkl and only generate synthetic data.")
    parser.add_argument("--force_string_labels", action="store_true")
    args = parser.parse_args()

    backend = args.backend
    if backend == "sdv" and not HAS_SDV:
        raise ImportError("Requested --backend sdv, but 'sdv' is not installed")
    if backend == "ctgan" and not HAS_PKG_CTGAN:
        raise ImportError("Requested --backend ctgan, but 'ctgan' is not installed")

    cfg.EPOCHS = args.epochs
    cfg.BATCH_SIZE = args.batch_size
    cfg.OUTPUT_DIR = os.path.dirname(os.path.abspath(args.output)) or cfg.OUTPUT_DIR

    pac = args.pac if backend == "ctgan" else 10
    if pac > 0 and cfg.BATCH_SIZE % pac != 0:
        adjusted = (cfg.BATCH_SIZE // pac) * pac
        if adjusted < pac:
            adjusted = pac
        print(f"Adjusting batch_size {cfg.BATCH_SIZE} -> {adjusted} to be divisible by pac={pac}")
        cfg.BATCH_SIZE = adjusted

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    print(f"\n{'='*62}")
    print("  CTGAN — DDoS Generation")
    print(f"  Files          : {args.data}")
    print(f"  Epochs         : {cfg.EPOCHS}")
    print(f"  multiply_factor: {args.multiply_factor}")
    print(f"{'='*62}")

    df = load_csvs(args.data, max_rows=args.max_train_rows)
    if args.max_train_rows and len(df) >= args.max_train_rows:
        print(f"  [max_train_rows] Loaded {len(df):,} rows (capped at {args.max_train_rows:,})")

    # Per-class cap: compute original distribution first, then cap for training.
    # Keeps minority classes present and prevents OOM on heavily imbalanced datasets.
    original_class_counts_raw = None
    if args.max_rows_per_class is not None:
        raw_lc = _detect_label_col(df, args.label_col)
        raw_labels = df[raw_lc].astype(str).str.strip().replace({"0.0": "0", "1.0": "1"})
        original_class_counts_raw = dict(raw_labels.value_counts())
        parts = []
        for cv, grp in df.groupby(raw_lc):
            n_cap = min(len(grp), args.max_rows_per_class)
            parts.append(grp.sample(n=n_cap, random_state=42) if len(grp) > n_cap else grp)
        df = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"  [max_rows_per_class={args.max_rows_per_class}] Training on {len(df):,} rows "
              f"({len(parts)} classes represented)")

    prepared = preprocess(df, args.label_col)
    del df

    # Compute per-class generation targets.
    # If per-class capping was applied, use the original (uncapped) counts so generation
    # reflects the real data distribution, not the down-sampled training distribution.
    if original_class_counts_raw is not None:
        # Map encoded class names back to raw label strings.
        # _map_numeric_labels_to_names maps "0"/"1" -> "Benign"/"Attack"; reverse for lookup.
        reverse_numeric_map = {"Benign": "0", "Attack": "1"}
        class_counts = Counter()
        for cid, cname in enumerate(prepared.label_encoder.classes_):
            raw_count = original_class_counts_raw.get(
                cname, original_class_counts_raw.get(reverse_numeric_map.get(cname, ""), 0)
            )
            class_counts[cid] = max(1, raw_count)
    else:
        class_counts = Counter(prepared.y.tolist())

    generate_per_class = {cid: max(1, int(count * args.multiply_factor))
                          for cid, count in class_counts.items()}
    print("Class distribution and generation targets:")
    for cid, cname in enumerate(prepared.label_encoder.classes_):
        real_n = class_counts.get(cid, 0)
        gen_n = generate_per_class.get(cid, 0)
        print(f"  {cname}: real={real_n:,}  generate={gen_n:,}")

    train_df = restore_dataframe(prepared.X_scaled, prepared, args.force_string_labels, prepared.y)

    cuda_flag = os.environ.get("CUDA_VISIBLE_DEVICES", "") != ""
    loss_df = None
    checkpoint = os.path.join(cfg.CHECKPOINT_DIR, "ctgan.pkl")
    if args.generate_only:
        if backend != "sdv":
            raise ValueError("--generate_only is currently supported for --backend sdv CTGAN checkpoints")
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Missing checkpoint for --generate_only: {checkpoint}")
        print(f"  Loading checkpoint: {checkpoint}")
        synthesizer = SDV_CTGAN.load(checkpoint)
    elif backend == "sdv":
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(train_df)
        synthesizer = SDV_CTGAN(
            metadata,
            epochs=cfg.EPOCHS,
            batch_size=cfg.BATCH_SIZE,
            verbose=True,
            cuda=cuda_flag,
        )
        synthesizer.fit(train_df)
        try:
            loss_df = synthesizer.get_loss_values()
        except Exception:
            loss_df = None
        try:
            synthesizer.save(os.path.join(cfg.CHECKPOINT_DIR, "ctgan.pkl"))
        except Exception:
            pass
    else:
        if args.pac <= 0:
            raise ValueError("--pac must be a positive integer")
        if cfg.BATCH_SIZE % args.pac != 0:
            adjusted = max(args.pac, (cfg.BATCH_SIZE // args.pac) * args.pac)
            print(
                f"[ctgan backend] Adjusting batch_size {cfg.BATCH_SIZE} -> {adjusted} to be divisible by pac={args.pac}"
            )
            cfg.BATCH_SIZE = adjusted
        synthesizer = PKG_CTGAN(
            epochs=cfg.EPOCHS,
            batch_size=cfg.BATCH_SIZE,
            pac=args.pac,
            verbose=True,
            cuda=cuda_flag,
        )
        synthesizer.fit(train_df, discrete_columns=[prepared.label_col])
        try:
            raw_losses = getattr(synthesizer, "loss_values", None)
            if raw_losses is None:
                raw_losses = getattr(synthesizer, "losses", None)
            if raw_losses is not None:
                loss_df = pd.DataFrame(raw_losses)
        except Exception:
            loss_df = None

    save_ctgan_loss_artifacts(loss_df, cfg.OUTPUT_DIR)

    rows = []
    for cid, cname in enumerate(prepared.label_encoder.classes_):
        label_value = prepared.name_to_original_label.get(cname, cname) if prepared.export_labels_as_original_numeric and not args.force_string_labels else cname
        n_gen = generate_per_class.get(cid, 1)
        print(f"\n  Generating class '{label_value}'  ({n_gen:,} samples)")
        try:
            sampled = sample_per_class(backend, synthesizer, prepared.label_col, label_value, n_gen)
        except Exception as _e:
            # Tiny class (e.g. 1 real row) — CTGAN cannot produce samples; copy real rows.
            print(f"  [fallback] CTGAN sampling failed ({_e}); resampling real training rows.")
            real_rows = train_df[train_df[prepared.label_col].astype(str) == str(label_value)]
            if len(real_rows) == 0:
                real_rows = train_df.iloc[:1]
            sampled = real_rows.sample(n=n_gen, replace=True, random_state=42).reset_index(drop=True)
            sampled[prepared.label_col] = label_value
        rows.append(sampled)

    synth = pd.concat(rows, ignore_index=True)
    synth.to_csv(args.output, index=False, float_format="%.8f")
    print(f"\n  Saved → {args.output}")

    X_syn_raw = synth[prepared.feature_names].apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(np.float32)
    X_syn_sc = prepared.scaler.transform(X_syn_raw)
    save_dist_plot(prepared.X_scaled, X_syn_sc, prepared.feature_names, cfg.OUTPUT_DIR, "Real vs Synthetic (CTGAN)")
    print(f"\nDone. Rows: {len(synth):,}")


if __name__ == "__main__":
    main()
