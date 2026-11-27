"""
03_materialize_split_csvs.py (BCCC)
--------------------------------------
Mirrors APA's 03_materialize_split_csvs.py: restricts the real CSV to
(a) the leakage-safe feature set from the audit and (b) each canonical
split's row indices, so every existing generator/detector script can be
pointed at these files via its normal --data/--real CLI arg with zero
code changes, and automatically never see test_idx rows or excluded
columns.

Outputs (under splits/): BCCC_dev.csv, BCCC_test.csv, BCCC_dev_train.csv,
BCCC_dev_val.csv, BCCC_dev_attack_only.csv (Benign rows removed, for
attack-only generator fitting per Part C.2/C.3 of the plan).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PILOT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PILOT_ROOT.parent
REAL_CSV = DATASET_ROOT / "data" / "BCCC_merged_iat_fixed_clean.csv"
SPLITS_DIR = PILOT_ROOT / "splits"
AUDIT_DIR = PILOT_ROOT / "audit"
BENIGN_LABEL = "Benign"


def main():
    with open(AUDIT_DIR / "FEATURE_COLS.json") as f:
        fc = json.load(f)
    feature_cols, label_col = fc["feature_cols"], fc["label_col"]

    print(f"Loading {REAL_CSV} with {len(feature_cols)} feature cols + label ...")
    usecols = feature_cols + [label_col]
    df = pd.read_csv(REAL_CSV, usecols=usecols, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df[label_col] = df[label_col].astype(str).str.strip()
    df = df[usecols]
    print(f"  Loaded {len(df):,} rows")

    idx = {
        name: np.load(SPLITS_DIR / f"{name}.npy")
        for name in ["dev_idx", "test_idx", "dev_train_idx", "dev_val_idx"]
    }

    out_map = {
        "dev_idx": "BCCC_dev.csv",
        "test_idx": "BCCC_test.csv",
        "dev_train_idx": "BCCC_dev_train.csv",
        "dev_val_idx": "BCCC_dev_val.csv",
    }
    dev_df = None
    for name, fname in out_map.items():
        sub = df.iloc[idx[name]]
        out_path = SPLITS_DIR / fname
        sub.to_csv(out_path, index=False)
        print(f"{fname}: {len(sub):,} rows -> {out_path}")
        if name == "dev_idx":
            dev_df = sub

    attack_only = dev_df[dev_df[label_col] != BENIGN_LABEL]
    attack_only.to_csv(SPLITS_DIR / "BCCC_dev_attack_only.csv", index=False)
    print(f"BCCC_dev_attack_only.csv: {len(attack_only):,} rows "
          f"({dict(attack_only[label_col].value_counts())})")


if __name__ == "__main__":
    main()
