"""
02_make_canonical_split.py (BCCC)
------------------------------------
Part C: canonical leakage-free split for BCCC, mirroring the APA pilot's
01_make_canonical_split.py exactly (same seed, same 70/30 dev/test
fraction, same 80/20 dev_train/dev_val fraction within dev).

Produces (under splits/): dev_idx.npy, test_idx.npy, dev_train_idx.npy,
dev_val_idx.npy, split_manifest.json, SPLIT_CHECKSUM.txt.

The untouched test_idx partition must never be used for: detector
training, detector validation, generator training, provenance-filter
training, or threshold selection (enforced downstream the same way as
APA -- by materializing dev-only / test-only CSVs and pointing every
script's --data/--real at the dev-only file only).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PILOT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PILOT_ROOT.parent
REAL_CSV = DATASET_ROOT / "data" / "BCCC_merged_iat_fixed_clean.csv"
LABEL_COL = "label"

SEED = 42
TEST_FRAC = 0.30
DEV_VAL_FRAC = 0.20

SPLITS_DIR = PILOT_ROOT / "splits"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def main():
    if not REAL_CSV.exists():
        sys.exit(f"Real CSV not found: {REAL_CSV}")

    df = pd.read_csv(REAL_CSV, usecols=[LABEL_COL], low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()

    n = len(df)
    all_idx = np.arange(n)
    labels = df[LABEL_COL].values

    dev_idx, test_idx = train_test_split(
        all_idx, test_size=TEST_FRAC, random_state=SEED, stratify=labels
    )
    dev_labels = labels[dev_idx]
    dev_train_idx, dev_val_idx = train_test_split(
        dev_idx, test_size=DEV_VAL_FRAC, random_state=SEED, stratify=dev_labels
    )

    dev_idx = np.sort(dev_idx).astype(np.int64)
    test_idx = np.sort(test_idx).astype(np.int64)
    dev_train_idx = np.sort(dev_train_idx).astype(np.int64)
    dev_val_idx = np.sort(dev_val_idx).astype(np.int64)

    assert set(dev_idx) & set(test_idx) == set()
    assert set(dev_train_idx) | set(dev_val_idx) == set(dev_idx)
    assert set(dev_train_idx) & set(dev_val_idx) == set()
    assert len(dev_idx) + len(test_idx) == n

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(SPLITS_DIR / "dev_idx.npy", dev_idx)
    np.save(SPLITS_DIR / "test_idx.npy", test_idx)
    np.save(SPLITS_DIR / "dev_train_idx.npy", dev_train_idx)
    np.save(SPLITS_DIR / "dev_val_idx.npy", dev_val_idx)

    def class_counts(idx):
        vc = pd.Series(labels[idx]).value_counts()
        return {str(k): int(v) for k, v in vc.items()}

    manifest = {
        "source_csv": str(REAL_CSV),
        "source_csv_sha256": sha256_file(REAL_CSV),
        "label_col": LABEL_COL,
        "n_total": int(n),
        "seed": SEED,
        "test_frac": TEST_FRAC,
        "dev_val_frac_of_dev": DEV_VAL_FRAC,
        "splits": {
            "dev_idx":       {"n": int(len(dev_idx)),       "class_counts": class_counts(dev_idx)},
            "test_idx":      {"n": int(len(test_idx)),      "class_counts": class_counts(test_idx)},
            "dev_train_idx": {"n": int(len(dev_train_idx)), "class_counts": class_counts(dev_train_idx)},
            "dev_val_idx":   {"n": int(len(dev_val_idx)),   "class_counts": class_counts(dev_val_idx)},
        },
        "usage_rules": {
            "test_idx": "NEVER used for detector training, detector validation, "
                         "generator training, provenance-filter training, or "
                         "threshold selection. Real-test-only, evaluation-only.",
            "dev_idx": "Generators are fit ONLY on rows in dev_idx (not test_idx). "
                       "Detectors are trained/early-stopped only within dev_idx.",
        },
    }
    checksum = sha256_arrays(dev_idx, test_idx, dev_train_idx, dev_val_idx)
    manifest["split_checksum_sha256"] = checksum

    with open(SPLITS_DIR / "split_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    with open(SPLITS_DIR / "SPLIT_CHECKSUM.txt", "w") as f:
        f.write(checksum + "\n")

    print(json.dumps(manifest, indent=2))
    print(f"\nSaved split indices + manifest to {SPLITS_DIR}")


if __name__ == "__main__":
    main()
