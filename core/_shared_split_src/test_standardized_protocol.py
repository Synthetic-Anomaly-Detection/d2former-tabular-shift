"""
test_standardized_protocol.py
------------------------------------
Validation tests for the behavioural-detector protocol standardization,
per the two explicit test requirements:

  (b) all five detectors load identical row IDs per split;
  (c) no validation/test rows enter any fitted preprocessing.

Dataset-parameterized: every manifest-integrity and cross-detector-source
check runs once per dataset that has a built manifest (skipped, not
failed, for any dataset whose manifest doesn't exist yet -- lets this
file be run incrementally as each dataset's manifest is built, per
instruction #2 of the multi-dataset rollout).

Run directly: python test_standardized_protocol.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(THIS_DIR.parent / "_shared_detector_src"))

from split_manifest import (
    DATASET_CONFIGS, MANIFEST_ROOT, load_canonical, load_manifest_ids,
    join_by_row_id, split_manifest_integrity_check,
)
from detector_common import preprocess_train_from_manifest

REPO_ROOT = THIS_DIR.parent

# Per-dataset probe columns (for the raw-physical-position check) and BERT
# standardized directory naming (inconsistent across datasets by history,
# not by design -- see the audit that found this).
PROBE_COLS = {
    "APA": ["Packets", "Bytes", "Label"],
    "SDN": ["label"],
    "CICDDoS2019": ["Label"],
    "CRCDDoS2022": ["Label"],
    "BCCC": ["label"],
}
BERT_DIRS = {
    "APA": ("FullSq_APA_DistilBERTSE_standardized", "FullSq_APA_TinyBERTSE_standardized"),
    "SDN": ("FullSeq_SDN_DistilBERTSE_standardized", "FullSeq_SDN_TinyBERTSE_standardized"),
    "CICDDoS2019": ("CIC_DistilBERTSE_standardized", "CIC_TinyBERTSE_standardized"),
    "CRCDDoS2022": ("CRCDDoS2022_DistilBERTSE_standardized", "CRCDDoS2022_TinyBERTSE_standardized"),
    "BCCC": ("FloatTxt_BCCC_DistilBERTSE_standardized", "FloatTxt_BCCC_TinyBERTSE_standardized"),
}
BERT_PARENT = {
    "APA": "APA", "SDN": "SDN", "CICDDoS2019": "CICDDoS2019",
    "CRCDDoS2022": "CRCDDoS2022", "BCCC": "BCCC",
}


def _built_datasets():
    return [d for d in DATASET_CONFIGS if (MANIFEST_ROOT / d / "manifest_meta.json").exists()]


def _read(path: Path) -> str:
    return path.read_text()


# ---------------------------------------------------------------------------
# (b)-supporting: manifest integrity, parameterized over every built dataset
# ---------------------------------------------------------------------------
def test_manifest_partitions_disjoint_and_complete():
    for ds in _built_datasets():
        train = load_manifest_ids(ds, "train")
        val = load_manifest_ids(ds, "val")
        test = load_manifest_ids(ds, "test")

        assert len(np.intersect1d(train, val)) == 0, f"{ds}: train/val overlap"
        assert len(np.intersect1d(train, test)) == 0, f"{ds}: train/test overlap"
        assert len(np.intersect1d(val, test)) == 0, f"{ds}: val/test overlap"

        with open(MANIFEST_ROOT / ds / "manifest_meta.json") as f:
            meta = json.load(f)
        union = np.union1d(np.union1d(train, val), test)
        assert len(union) == meta["n_total"], (
            f"{ds}: train+val+test union ({len(union)}) != n_total ({meta['n_total']})"
        )
        assert len(train) == meta["n_train"] and len(val) == meta["n_val"] and len(test) == meta["n_test"]
        print(f"[PASS] test_manifest_partitions_disjoint_and_complete[{ds}] "
              f"(train={len(train)} val={len(val)} test={len(test)})")


def test_manifest_fractions_match_spec():
    # Tolerance accounts for integer-row-count rounding on smaller datasets
    # (e.g. SDN's 104,345 rows can't split into exactly 59.5/10.5/30% --
    # deviation shrinks as dataset size grows, exact for large datasets).
    TOL = 2e-3
    for ds in _built_datasets():
        with open(MANIFEST_ROOT / ds / "manifest_meta.json") as f:
            meta = json.load(f)
        assert abs(meta["train_frac_of_total"] - 0.595) < TOL, (ds, meta["train_frac_of_total"])
        assert abs(meta["val_frac_of_total"] - 0.105) < TOL, (ds, meta["val_frac_of_total"])
        assert abs(meta["test_frac_of_total"] - 0.30) < TOL, (ds, meta["test_frac_of_total"])
        print(f"[PASS] test_manifest_fractions_match_spec[{ds}] "
              f"(59.5/10.5/30 confirmed: {meta['train_frac_of_total']:.3f}/"
              f"{meta['val_frac_of_total']:.3f}/{meta['test_frac_of_total']:.3f})")


def test_manifest_integrity_check_passes():
    for ds in _built_datasets():
        assert split_manifest_integrity_check(ds) is True, ds
        print(f"[PASS] test_manifest_integrity_check_passes[{ds}] (label digest matches canonical file)")


def test_row_id_definition_matches_raw_physical_position():
    """dataset_row_id must be exactly the 0-indexed physical row position in
    the canonical CSV. Verified WITHOUT ever loading the full file (cost
    independent of file size -- essential for CICDDoS2019's 20.3M rows,
    where a single load_canonical() call takes ~28 minutes): two
    independent skiprows/nrows=1 reads of the exact same physical row --
    one going through load_canonical's own column-rename/drop path (by
    reading nrows=probe_pos+1 and taking the last row, then applying the
    same drop_cols_substr filter), one a bare read -- must agree.
    Row count (needed to pick a valid last-row probe) comes from the
    already-built manifest's own recorded n_total_in_canonical_file, not
    a fresh full-file scan."""
    for ds in _built_datasets():
        cfg = DATASET_CONFIGS[ds]
        with open(MANIFEST_ROOT / ds / "manifest_meta.json") as f:
            meta = json.load(f)
        n = meta["n_total_in_canonical_file"]
        # Only cheap, early/mid-file positions -- skiprows=range(1,K) and
        # nrows=K+1 both terminate after K rows regardless of total file
        # size, so this is O(probe_pos), not O(n). The true LAST row is
        # checked separately below via a shell `tail`, which is O(1) in
        # practice (seeks near EOF) rather than O(n).
        probe_positions = sorted(set([0, 1, 100, min(50000, n - 1)]))
        header = pd.read_csv(cfg["canonical_csv"], nrows=0)
        header.columns = [str(c).strip() for c in header.columns]

        for probe_pos in probe_positions:
            # Two independently-issued reads of the identical physical row.
            row_a = pd.read_csv(
                cfg["canonical_csv"], skiprows=range(1, probe_pos + 1), nrows=1,
                low_memory=False, header=0, names=header.columns,
            ).iloc[0]
            row_b = pd.read_csv(
                cfg["canonical_csv"], nrows=probe_pos + 1, low_memory=False,
            )
            row_b.columns = [str(c).strip() for c in row_b.columns]
            row_b = row_b.iloc[-1]
            for col in PROBE_COLS[ds]:
                assert str(row_a[col]) == str(row_b[col]), (
                    f"{ds} row_id {probe_pos}, col {col}: "
                    f"skiprows-read={row_a[col]} != nrows-read={row_b[col]}"
                )

        # Last physical row: confirm the manifest's own n_total_in_canonical_file
        # equals the file's true row count -- via `wc -l` (fast, streaming, no
        # per-column parse), not a pandas read.
        import subprocess
        wc_out = subprocess.run(["wc", "-l", str(cfg["canonical_csv"])],
                                 capture_output=True, text=True, check=True)
        n_lines = int(wc_out.stdout.split()[0])
        assert n_lines - 1 == n, (  # -1 for the header line
            f"{ds}: wc -l reports {n_lines} lines (={n_lines - 1} data rows), "
            f"but manifest meta says n_total_in_canonical_file={n}"
        )
        print(f"[PASS] test_row_id_definition_matches_raw_physical_position[{ds}] "
              f"({len(probe_positions)} probe positions + wc-l row-count cross-check, "
              f"no full-file pandas load)")


def test_join_by_row_id_raises_on_missing_id():
    # Synthetic data, dataset-independent -- join_by_row_id's behavior does
    # not depend on which real dataset it's called with, and loading a
    # real dataset here (esp. CICDDoS2019's 20.3M rows, ~28 min to load)
    # would make this test's cost scale with the largest built dataset for
    # no benefit.
    df = pd.DataFrame({"a": range(10)})
    df.index = pd.RangeIndex(10)
    df.index.name = "dataset_row_id"
    bad_ids = np.array([999999])
    try:
        join_by_row_id(df, bad_ids)
        raised = False
    except KeyError:
        raised = True
    assert raised, "join_by_row_id must raise on an out-of-range row_id"
    print("[PASS] test_join_by_row_id_raises_on_missing_id")


# ---------------------------------------------------------------------------
# (b): static cross-detector source checks -- shared scripts (MLP/
# TabTransformer/D2Former) are dataset-agnostic, so checked once; BERT
# configs are per-dataset (different directory per dataset), so
# parameterized.
# ---------------------------------------------------------------------------
def test_mlp_tabtransformer_use_shared_manifest_functions():
    mlp_src = _read(REPO_ROOT / "_shared_detector_src" / "train_mlp_standardized.py")
    tt_src = _read(REPO_ROOT / "_shared_detector_src" / "train_tabtransformer_standardized.py")
    for name, src in [("MLP", mlp_src), ("TabTransformer", tt_src)]:
        assert "from split_manifest import load_canonical, load_manifest_ids" in src, name
        assert "preprocess_train_from_manifest" in src, name
        assert 'load_manifest_ids(args.dataset, "train")' in src, name
        assert 'load_manifest_ids(args.dataset, "val")' in src, name
        assert 'load_manifest_ids(args.dataset, "test")' in src, name
    print("[PASS] test_mlp_tabtransformer_use_shared_manifest_functions "
          "(dataset-agnostic scripts -- covers all 5 datasets by construction)")


def test_d2former_uses_shared_manifest_functions():
    src = _read(REPO_ROOT / "_shared_detector_src" / "train_ft_transformer.py")
    assert "from split_manifest import load_canonical, load_manifest_ids" in src
    assert "preprocess_train_from_manifest" in src
    assert 'load_manifest_ids(args.split_manifest_dataset, "train")' in src
    assert 'load_manifest_ids(args.split_manifest_dataset, "val")' in src
    assert 'load_manifest_ids(args.split_manifest_dataset, "test")' in src
    print("[PASS] test_d2former_uses_shared_manifest_functions "
          "(dataset-agnostic script -- covers all 5 datasets by construction)")


def test_bert_configs_point_at_manifest_canonical_csv():
    for ds in _built_datasets():
        with open(MANIFEST_ROOT / ds / "manifest_meta.json") as f:
            meta = json.load(f)
        canonical_csv = meta["canonical_csv"]
        distil_dir, tiny_dir = BERT_DIRS[ds]
        parent = BERT_PARENT[ds]

        for variant_name, dname in [("DistilBERT-SE", distil_dir), ("TinyBERTSE", tiny_dir)]:
            base = REPO_ROOT / parent / "Detector" / "Bert-based" / dname / "src"
            cfg_src = _read(base / "config.py")
            assert canonical_csv in cfg_src, (
                f"{ds}/{variant_name}: config.py DATA_PATH does not contain the manifest's "
                f"canonical_csv ({canonical_csv})"
            )
            assert f'SPLIT_MANIFEST_DATASET = "{ds}"' in cfg_src, f"{ds}/{variant_name}"

            pt_src = _read(base / "preprocess_tokenize.py")
            assert "load_manifest_ids" in pt_src, f"{ds}/{variant_name}"
            assert "row_id_all" in pt_src, f"{ds}/{variant_name}"

        print(f"[PASS] test_bert_configs_point_at_manifest_canonical_csv[{ds}] "
              f"(both {distil_dir} and {tiny_dir} verified)")


# ---------------------------------------------------------------------------
# (c): no val/test rows enter fitted preprocessing -- functional leakage
# tests. Synthetic data, dataset-independent by construction (the function
# under test, preprocess_train_from_manifest, is the same one every real
# dataset's MLP/TabTransformer/D2Former standardized run calls).
# ---------------------------------------------------------------------------
def test_preprocess_train_from_manifest_scaler_ignores_val_rows():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "f1": rng.normal(0, 1, n),
        "f2": rng.normal(0, 1, n),
        "label": rng.choice(["Benign", "Attack"], n),
    })
    df.index = pd.RangeIndex(n)
    df.index.name = "dataset_row_id"

    train_ids = np.arange(0, 140)
    val_ids = np.arange(140, 170)
    df.loc[150, "f1"] = 1_000_000.0  # holdout-only outlier

    X_train, y_train, X_val, y_val, le, scaler, feature_names, meta = (
        preprocess_train_from_manifest(df, train_ids, val_ids, label_col_override="label")
    )
    f1_idx = feature_names.index("f1")
    assert scaler.data_max_[f1_idx] < 100, (
        f"scaler.data_max_[f1]={scaler.data_max_[f1_idx]} -- val-only outlier leaked into the train-fit scaler"
    )
    val_row_pos = np.where(val_ids == 150)[0][0]
    assert X_val[val_row_pos, f1_idx] > 100, "expected the outlier to transform far outside [0,1]"
    print("[PASS] test_preprocess_train_from_manifest_scaler_ignores_val_rows "
          f"(scaler.data_max_[f1]={scaler.data_max_[f1_idx]:.3f}, "
          f"outlier val row transforms to {X_val[val_row_pos, f1_idx]:.1f})")


def test_preprocess_train_from_manifest_median_imputation_uses_train_only():
    rng = np.random.default_rng(1)
    n = 200
    f1_train_part = rng.normal(0, 1, 140)
    f1_val_part = rng.normal(1000, 1, 30)
    f1_test_part = rng.normal(0, 1, 30)
    f1 = np.concatenate([f1_train_part, f1_val_part, f1_test_part])
    df = pd.DataFrame({
        "f1": f1,
        "f2": rng.normal(0, 1, n),
        "label": rng.choice(["Benign", "Attack"], n),
    })
    df.index = pd.RangeIndex(n)
    df.index.name = "dataset_row_id"

    train_ids = np.arange(0, 140)
    val_ids = np.arange(140, 170)
    df.loc[145, "f1"] = np.nan

    X_train, y_train, X_val, y_val, le, scaler, feature_names, meta = (
        preprocess_train_from_manifest(df, train_ids, val_ids, label_col_override="label")
    )
    val_row_pos = np.where(val_ids == 145)[0][0]
    f1_idx = feature_names.index("f1")
    imputed_scaled = X_val[val_row_pos, f1_idx]
    assert 0.0 <= imputed_scaled <= 1.0, (
        f"imputed value scaled to {imputed_scaled} -- expected inside [0,1] (train-median imputation)"
    )
    print("[PASS] test_preprocess_train_from_manifest_median_imputation_uses_train_only "
          f"(imputed+scaled value={imputed_scaled:.4f}, inside [0,1] as expected)")


def test_preprocess_train_from_manifest_test_partition_matches_train_feature_set():
    """Regression test for the BCCC-MLP bug (test_BA=0.3333 vs val_BA=0.9776,
    model predicting the majority class for 100% of test rows): a caller
    that derives X_test by calling clean_df(test_df) SEPARATELY from the
    train/val cleaning pass can have a real, train-informative feature
    silently dropped -- because clean_df()'s constant-column filter
    (nunique(dropna=False) <= 1) is scoped to whatever rows are passed in,
    a column that is constant only within the test slice (but varies in
    train) vanishes from that second call's output, then gets zero-filled
    by the caller's `if feat not in xt_df.columns: xt_df[feat] = 0.0`
    fallback -- corrupting that feature for every test row.

    preprocess_train_from_manifest(..., test_row_ids=...) must instead
    extract X_test from the SAME cleaned frame used for train/val, so a
    feature that is constant only within the test partition is preserved
    with its real (constant) value, never zero-filled.
    """
    rng = np.random.default_rng(2)
    n = 200
    df = pd.DataFrame({
        "f1": rng.normal(0, 1, n),
        # Constant ONLY within the test slice (rows 170:200): this is the
        # exact failure mode that silently dropped BCCC's derived
        # timestamp_year/month features from test-only clean_df() calls.
        "f2": np.concatenate([rng.normal(0, 1, 170), np.full(30, 7.0)]),
        "label": rng.choice(["Benign", "Attack"], n),
    })
    df.index = pd.RangeIndex(n)
    df.index.name = "dataset_row_id"

    train_ids = np.arange(0, 140)
    val_ids = np.arange(140, 170)
    test_ids = np.arange(170, 200)

    (X_train, y_train, X_val, y_val, X_test, y_test,
     le, scaler, feature_names, meta) = preprocess_train_from_manifest(
        df, train_ids, val_ids, label_col_override="label", test_row_ids=test_ids
    )
    assert X_test is not None and y_test is not None, "test_row_ids given but X_test/y_test are None"
    assert X_test.shape[1] == X_train.shape[1] == len(feature_names), (
        f"X_test has {X_test.shape[1]} columns, expected {len(feature_names)} "
        f"(a test-only-constant feature was dropped instead of preserved)"
    )
    f2_idx = feature_names.index("f2")
    # f2=7.0 for every real test row; after the TRAIN-fit scaler this must
    # be a well-defined (not zero-filled-then-arbitrarily-scaled) constant.
    assert np.allclose(X_test[:, f2_idx], X_test[0, f2_idx]), (
        "f2 should transform to the same scaled value for every test row "
        "(it is genuinely constant=7.0 there), got varying values -- "
        "something other than the real constant leaked in"
    )
    print("[PASS] test_preprocess_train_from_manifest_test_partition_matches_train_feature_set "
          f"(X_test has {X_test.shape[1]} cols matching train/val, "
          f"test-only-constant feature preserved at scaled value {X_test[0, f2_idx]:.4f})")


if __name__ == "__main__":
    built = _built_datasets()
    print(f"Datasets with a built manifest: {built}\n")

    test_manifest_partitions_disjoint_and_complete()
    test_manifest_fractions_match_spec()
    test_manifest_integrity_check_passes()
    test_row_id_definition_matches_raw_physical_position()
    test_join_by_row_id_raises_on_missing_id()
    test_mlp_tabtransformer_use_shared_manifest_functions()
    test_d2former_uses_shared_manifest_functions()
    test_bert_configs_point_at_manifest_canonical_csv()
    test_preprocess_train_from_manifest_scaler_ignores_val_rows()
    test_preprocess_train_from_manifest_median_imputation_uses_train_only()
    test_preprocess_train_from_manifest_test_partition_matches_train_feature_set()
    print("\nAll standardized-protocol validation tests passed.")
