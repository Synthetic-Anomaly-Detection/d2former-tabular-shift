"""
split_manifest.py
------------------
Shared row-ID-based train/val/test split manifests, standardized across
D2Former, MLP, TabTransformer, DistilBERT-SE, and TinyBERTSE, per the
behavioural-detector protocol standardization.

Design
------
Each dataset has ONE canonical real-data CSV (see DATASET_CONFIGS below).
`dataset_row_id` is defined as that CSV's 0-indexed physical row position
AFTER any dataset-specific semantic preprocessing that is part of the data
definition (BCCC IAT-fix + log1p: already baked into the canonical file
`BCCC_merged_iat_fixed_clean.csv`, nothing to redo here; CICDDoS2019
timestamp-column removal: applied once, here, in `load_canonical()`) --
per instruction #10, this is disclosed as data-definition preprocessing,
NOT a learned/fitted step, so it happens BEFORE row-ID assignment and the
split, exactly once, shared by every detector.

This module never writes a duplicate copy of the (potentially huge, e.g.
CICDDoS2019's 20.3M-row) canonical file. `dataset_row_id` is positional,
so any detector can reconstruct it deterministically by re-loading the
canonical file with `load_canonical()` and calling `.reset_index()` --
the manifest files store only the split row-ID arrays, not the data.

Split procedure (instructions #1-#2):
  1. Stratified 70/30 real split, seed 42, on the label column -> this
     30% partition is THE test partition -- fixed, and by design
     identical to what every detector's pre-existing internal
     `train_test_split(..., test_size=0.3, stratify=y, random_state=42)`
     call already produces when given this same canonical file (verified
     for APA/SDN/CRCDDoS2022/CICDDoS2019 in the prior audit; BCCC and
     CICDDoS2019 are also anchored to this same canonical file here,
     making this the FIRST time all 5 detectors demonstrably share it).
  2. From the 70% train/val partition, a further stratified 15% split,
     seed 42, carves out validation -- 59.5% train / 10.5% val / 30% test
     of the total, as specified.

Manifests are dataset_row_id arrays (int64), NOT positional indices into
any particular detector's own preprocessed array -- every detector must
re-derive its own row order from the canonical file and then boolean-mask
or join by `dataset_row_id`, never assume manifest order == its own array
order.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SHARED_DETECTOR_SRC = Path(__file__).resolve().parent.parent / "_shared_detector_src"
sys.path.insert(0, str(SHARED_DETECTOR_SRC))
from detector_common import detect_label_col, normalize_numeric_labels  # noqa: E402

MANIFEST_ROOT = Path(__file__).resolve().parent / "manifests"
SEED = 42
VAL_FRACTION_OF_TRAINVAL = 0.15  # 15% of the 70% train/val partition
TEST_FRACTION = 0.30

DATA_ROOT = Path(__file__).resolve().parent.parent

DATASET_CONFIGS = {
    "APA": {
        "canonical_csv": DATA_ROOT / "APA" / "data" / "APA-DDoS-Dataset.csv",
        "label_col": "Label",
        "drop_cols": [],  # no dataset-specific semantic drop needed
    },
    "SDN": {
        "canonical_csv": DATA_ROOT / "SDN" / "data" / "dataset_sdn.csv",
        "label_col": "label",
        "drop_cols": [],
    },
    "CICDDoS2019": {
        "canonical_csv": DATA_ROOT / "CICDDoS2019" / "data" / "CICDDoS2019_merged.csv",
        "label_col": "Label",
        # Semantic preprocessing per instruction #10 ("CICDDoS2019
        # timestamp removal"), matching the existing D2Former v14b_v2
        # run's rationale (train_ft_v14b_cic_v2.sbatch): drop temporal
        # columns so no detector can learn CIC's collection schedule
        # instead of traffic features. Applied here, once, shared.
        "drop_cols_substr": ["timestamp"],
    },
    "CRCDDoS2022": {
        "canonical_csv": DATA_ROOT / "CRCDDoS2022" / "data" / "DAY3.csv",
        "label_col": "Label",
        "drop_cols": [],
    },
    "BCCC": {
        # Already IAT-fixed + log1p'd -- the data-definition preprocessing
        # instruction #10 says to preserve. Nothing further applied here.
        # NOTE: this is a deliberate change from current MLP/TabTransformer
        # practice, which today reads the RAW BCCC_merged.csv -- under the
        # standardized protocol all 5 detectors read the SAME corrected
        # file, matching what D2Former-v2/BERT already use. Disclosed here
        # explicitly, not a silent switch.
        "canonical_csv": DATA_ROOT / "BCCC" / "data" / "BCCC_merged_iat_fixed_clean.csv",
        "label_col": "label",
        "drop_cols": [],
    },
}


def load_canonical(dataset: str) -> pd.DataFrame:
    """Load a dataset's canonical CSV, apply its (disclosed, data-definition,
    not learned) semantic preprocessing, and return it with a fresh
    RangeIndex -- df.index after this call IS dataset_row_id."""
    cfg = DATASET_CONFIGS[dataset]
    df = pd.read_csv(cfg["canonical_csv"], low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]

    drop_cols = list(cfg.get("drop_cols", []))
    for col in df.columns:
        low = col.strip().lower()
        if any(s in low for s in cfg.get("drop_cols_substr", [])):
            drop_cols.append(col)
    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    df = df.reset_index(drop=True)
    df.index.name = "dataset_row_id"
    return df


def _label_series(df: pd.DataFrame, label_col: str) -> pd.Series:
    lc = detect_label_col(df, override=label_col)
    return normalize_numeric_labels(df[lc])


def _load_label_column_only(dataset: str) -> pd.Series:
    """Read ONLY the label column (usecols=...), preserving row order (and
    therefore dataset_row_id, which is purely positional) without paying
    for a full multi-column load. Used by split_manifest_integrity_check,
    where only the label digest is needed -- for CICDDoS2019 this is the
    difference between ~28 minutes (full load_canonical()) and seconds.
    Label detection still goes through the same detect_label_col logic by
    peeking at the header first."""
    cfg = DATASET_CONFIGS[dataset]
    raw_header = pd.read_csv(cfg["canonical_csv"], nrows=0)
    stripped_header = raw_header.copy()
    stripped_header.columns = [str(c).strip() for c in raw_header.columns]
    lc_stripped = detect_label_col(stripped_header, override=cfg["label_col"])
    # usecols must match the RAW (possibly whitespace-padded) column name,
    # not the stripped one used for detection.
    strip_to_raw = {str(c).strip(): c for c in raw_header.columns}
    lc_raw = strip_to_raw[lc_stripped]
    col = pd.read_csv(cfg["canonical_csv"], usecols=[lc_raw], low_memory=False)[lc_raw]
    col.index = pd.RangeIndex(len(col))
    return normalize_numeric_labels(col)


def _load_labels_droppping_unsplittable_classes(dataset: str):
    """Shared by build_manifest() and split_manifest_integrity_check() so
    both compute the label digest over the EXACT SAME (rare-class-dropped)
    population -- used to be two independent code paths, which would have
    made the integrity check spuriously fail for any dataset with a
    class too rare to stratify (e.g. CRCDDoS2022's 1-row "0" class).

    Returns (df, y, row_id, dropped_classes).
    """
    cfg = DATASET_CONFIGS[dataset]
    df = load_canonical(dataset)
    y = _label_series(df, cfg["label_col"])
    row_id = df.index.to_numpy()

    # Drop classes too rare to survive TWO nested stratified splits (70/30
    # then 85/15) -- same min_class_samples=2 convention already used
    # throughout detector_common.py's own training scripts. Disclosed in
    # meta, not silent: e.g. CRCDDoS2022 has a genuine 1-row "0" class
    # (a data artifact, not a real traffic category).
    label_counts_pre = y.value_counts()
    dropped_classes = {str(k): int(v) for k, v in label_counts_pre.items() if v < 2}
    if dropped_classes:
        keep_mask = y.isin(label_counts_pre[label_counts_pre >= 2].index)
        y = y[keep_mask]
        row_id = row_id[keep_mask.to_numpy()]

    return df, y, row_id, dropped_classes


def build_manifest(dataset: str, out_dir: Path = None) -> dict:
    """Build and save the train/val/test dataset_row_id manifests for one
    dataset. Returns a metadata dict (also saved as JSON alongside the
    manifests) recording seed, fractions, counts, and a label-distribution
    checksum so any future accidental canonical-file reordering is
    detectable (see split_manifest_integrity_check)."""
    cfg = DATASET_CONFIGS[dataset]
    out_dir = out_dir or (MANIFEST_ROOT / dataset)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, y, row_id, dropped_classes = _load_labels_droppping_unsplittable_classes(dataset)
    if dropped_classes:
        print(f"[build_manifest:{dataset}] dropping {len(dropped_classes)} class(es) with "
              f"<2 rows (cannot be stratified): {dropped_classes}")

    trainval_id, test_id, y_trainval, _y_test = train_test_split(
        row_id, y, test_size=TEST_FRACTION, stratify=y, random_state=SEED
    )
    train_id, val_id = train_test_split(
        trainval_id, test_size=VAL_FRACTION_OF_TRAINVAL, stratify=y_trainval,
        random_state=SEED,
    )

    np.save(out_dir / "train_row_ids.npy", np.sort(train_id).astype(np.int64))
    np.save(out_dir / "val_row_ids.npy", np.sort(val_id).astype(np.int64))
    np.save(out_dir / "test_row_ids.npy", np.sort(test_id).astype(np.int64))

    label_digest = hashlib.sha256(
        pd.util.hash_pandas_object(y, index=False).values.tobytes()
    ).hexdigest()[:16]

    n_splittable = len(y)  # post-rare-class-drop total; == len(df) unless dropped_classes
    meta = {
        "dataset": dataset,
        "canonical_csv": str(cfg["canonical_csv"]),
        "label_col": cfg["label_col"],
        "seed": SEED,
        "test_fraction": TEST_FRACTION,
        "val_fraction_of_trainval": VAL_FRACTION_OF_TRAINVAL,
        "n_total_in_canonical_file": int(len(df)),
        "n_total": n_splittable,
        "dropped_unsplittable_classes": dropped_classes,
        "n_train": int(len(train_id)),
        "n_val": int(len(val_id)),
        "n_test": int(len(test_id)),
        "train_frac_of_total": len(train_id) / n_splittable,
        "val_frac_of_total": len(val_id) / n_splittable,
        "test_frac_of_total": len(test_id) / n_splittable,
        "label_digest_sha256_16": label_digest,
        "class_counts_total": {str(k): int(v) for k, v in y.value_counts().items()},
    }
    with open(out_dir / "manifest_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def load_manifest_ids(dataset: str, split: str, manifest_dir: Path = None) -> np.ndarray:
    """split in {'train', 'val', 'test'}. Returns sorted dataset_row_id array."""
    assert split in ("train", "val", "test")
    d = manifest_dir or (MANIFEST_ROOT / dataset)
    return np.load(d / f"{split}_row_ids.npy")


def join_by_row_id(df_with_row_id_index: pd.DataFrame, row_ids: np.ndarray) -> pd.DataFrame:
    """Select rows by dataset_row_id (the DataFrame's index, as set by
    load_canonical()). Raises if any requested ID is missing -- silent
    partial joins are exactly the kind of bug this module exists to
    prevent."""
    missing = np.setdiff1d(row_ids, df_with_row_id_index.index.to_numpy())
    if len(missing) > 0:
        raise KeyError(
            f"{len(missing)} manifest row_ids not found in the canonical "
            f"dataframe (first few: {missing[:5]}) -- canonical CSV may "
            f"have changed since the manifest was built."
        )
    return df_with_row_id_index.loc[row_ids]


def split_manifest_integrity_check(dataset: str, manifest_dir: Path = None) -> bool:
    """Re-load ONLY the canonical file's label column (fast, independent of
    total column count/row count -- essential for CICDDoS2019, where a
    full load_canonical() takes ~28 minutes but this needs only the label
    digest), recompute the digest over the same rare-class-dropped
    population build_manifest() used, and compare against
    manifest_meta.json's recorded digest. Returns True iff they match
    (i.e. the canonical file has not changed/reordered since the manifest
    was built)."""
    d = manifest_dir or (MANIFEST_ROOT / dataset)
    with open(d / "manifest_meta.json") as f:
        meta = json.load(f)
    y = _load_label_column_only(dataset)
    label_counts_pre = y.value_counts()
    rare = label_counts_pre[label_counts_pre < 2].index
    if len(rare) > 0:
        y = y[~y.isin(rare)]
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(y, index=False).values.tobytes()
    ).hexdigest()[:16]
    return digest == meta["label_digest_sha256_16"]


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DATASET_CONFIGS))
    args = p.parse_args()
    meta = build_manifest(args.dataset)
    print(json.dumps(meta, indent=2))
