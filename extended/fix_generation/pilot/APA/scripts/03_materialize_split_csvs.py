"""
03_materialize_split_csvs.py
------------------------------
Materializes physical CSV files restricted to the canonical split indices
AND the leakage-safe feature set (audit/FEATURE_COLS.json), so that every
existing, UNMODIFIED generator/detector script can be pointed at these
files via its normal --data/--real CLI arg and automatically:
  (a) never see the untouched 30% real test partition, and
  (b) never see the label-shortcut columns (tcp.srcport, ip.src,
      frame.time, and constant columns) identified in the feature audit.

No shared production code (_shared_detector_src / _shared_generator_src)
is modified -- this keeps the pilot fully isolated from other concurrent
work on this repo.

Outputs (under splits/):
  APA_dev.csv        - 105,840 rows (FEATURE_COLS + Label). Used as --data /
                        --real input for ALL generator and detector training
                        in this pilot. Each script derives its own internal
                        train/val split within this file (not bit-identical
                        across scripts, but bounded strictly within dev --
                        no leakage risk since test rows are physically absent).
  APA_test.csv        - 45,360 rows (FEATURE_COLS + Label). Untouched real
                        test partition, evaluation-only.
  APA_dev_train.csv   - 84,672 rows, the pilot's OWN dev_train_idx subset,
                        used only by pilot-authored code (provenance filter,
                        threshold tuning) that needs exact index control.
  APA_dev_val.csv     - 21,168 rows, ditto for dev_val_idx.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PILOT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PILOT_ROOT.parent
REAL_CSV = DATASET_ROOT / "data" / "APA-DDoS-Dataset.csv"
SPLITS_DIR = PILOT_ROOT / "splits"
AUDIT_DIR = PILOT_ROOT / "audit"


def main():
    with open(AUDIT_DIR / "FEATURE_COLS.json") as f:
        fc = json.load(f)
    feature_cols, label_col = fc["feature_cols"], fc["label_col"]

    df = pd.read_csv(REAL_CSV, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df[label_col] = df[label_col].astype(str).str.strip()
    keep_cols = feature_cols + [label_col]
    df = df[keep_cols]

    idx = {
        name: np.load(SPLITS_DIR / f"{name}.npy")
        for name in ["dev_idx", "test_idx", "dev_train_idx", "dev_val_idx"]
    }

    out_map = {
        "dev_idx": "APA_dev.csv",
        "test_idx": "APA_test.csv",
        "dev_train_idx": "APA_dev_train.csv",
        "dev_val_idx": "APA_dev_val.csv",
    }
    for name, fname in out_map.items():
        sub = df.iloc[idx[name]]
        out_path = SPLITS_DIR / fname
        sub.to_csv(out_path, index=False)
        print(f"{fname}: {len(sub):,} rows, cols={list(sub.columns)} -> {out_path}")

    # Sanity: dev and test files share no rows (checked by value, not just
    # count, using a hash of each row's feature+label tuple).
    dev_df = pd.read_csv(SPLITS_DIR / "APA_dev.csv")
    test_df = pd.read_csv(SPLITS_DIR / "APA_test.csv")
    dev_hashes = set(pd.util.hash_pandas_object(dev_df, index=False))
    test_hashes = set(pd.util.hash_pandas_object(test_df, index=False))
    overlap = dev_hashes & test_hashes
    print(f"\nRow-value overlap between APA_dev.csv and APA_test.csv: {len(overlap)} "
          f"(0 expected; note: identical rows CAN legitimately collide if two "
          f"real flows happen to share all feature+label values, so a small "
          f"nonzero count here is not necessarily a split bug -- cross-check "
          f"against index disjointness, which is already guaranteed by construction).")


if __name__ == "__main__":
    main()
