"""
test_v5_known_row_transform.py
-------------------------------------
Hand-computed known-row validation of the v5 BCCC representation
transform (12_check_validity_v5_original.py's load_gen_csv()), required
after a representation audit found the original generator files use a
different feature encoding (raw) than the pilot's real splits (log1p +
IAT-fixed). This test does NOT infer correctness from aggregate value
ranges -- it pins specific rows from the ACTUAL original generator file
and the ACTUAL transformed output file on disk, and asserts the
transformed value equals a value computed by hand from the raw one
using the documented rule (IAT-fix then log1p, exact column lists from
core/BCCC/data/bccc_iat_fixed_clean_meta.json).

Run directly: python test_v5_known_row_transform.py
Requires 12_check_validity_v5_original.py to have already been run
(reads its output, does not regenerate it).
"""
import numpy as np
import pandas as pd

ORIG_CTGAN = "/path/to/repo/core/BCCC/Generator/CTGAN/output_ctgan_perclass/synthetic_bccc_ctgan_perclass.csv"
TRANSFORMED_CTGAN = "/path/to/repo/core/BCCC/pilot_leakage_free/generators_v5_original/CTGAN_v5_raw_labeled.csv"
UNIX_THRESH = 1_500_000_000


def _load_pair(n=50):
    orig = pd.read_csv(ORIG_CTGAN, nrows=n, low_memory=False)
    orig.columns = [c.strip() for c in orig.columns]
    orig = orig.loc[:, ~orig.columns.duplicated(keep="first")]
    trans = pd.read_csv(TRANSFORMED_CTGAN, nrows=n, low_memory=False)
    return orig, trans


def test_log1p_count_column_known_row():
    orig, trans = _load_pair()
    raw_val = orig["packets_count"].iloc[0]
    expected = np.log1p(raw_val)
    actual = trans["packets_count"].iloc[0]
    assert raw_val == 14, f"fixture row changed on disk (expected raw=14, got {raw_val}) -- re-pin the fixture"
    assert np.isclose(actual, expected, atol=1e-9), (
        f"row 0 packets_count: raw={raw_val} log1p={expected} but transformed file has {actual}"
    )
    print(f"[PASS] test_log1p_count_column_known_row (raw={raw_val} -> log1p={expected:.6f}, matches file)")


def test_iat_column_below_threshold_gets_plain_log1p():
    orig, trans = _load_pair()
    lower_map = {c.lower(): c for c in orig.columns}
    raw_val = orig[lower_map["packets_iat_mean"]].iloc[0]
    assert raw_val < UNIX_THRESH, f"fixture row's packets_iat_mean ({raw_val}) unexpectedly corrupted -- re-pin"
    expected = np.log1p(raw_val)
    actual = trans["packets_iat_mean"].iloc[0]
    assert np.isclose(actual, expected, atol=1e-9), (
        f"row 0 packets_iat_mean: raw={raw_val} (below UNIX_THRESH, no IAT-fix expected) "
        f"log1p={expected} but transformed file has {actual}"
    )
    print(f"[PASS] test_iat_column_below_threshold_gets_plain_log1p (raw={raw_val:.4f} -> log1p={expected:.6f})")


def test_iat_corrupted_row_found_and_zeroed_then_log1p():
    """log1p(0) == 0, so a genuinely corrupted (>UNIX_THRESH) IAT value must
    end up as EXACTLY 0.0 in the transformed file, not log1p(1.7e9)~=21.25."""
    orig, trans = pd.read_csv(ORIG_CTGAN, low_memory=False), None
    orig.columns = [c.strip() for c in orig.columns]
    orig = orig.loc[:, ~orig.columns.duplicated(keep="first")]
    lower_map = {c.lower(): c for c in orig.columns}
    raw_col = orig[lower_map["packets_iat_mean"]]
    corrupted_mask = raw_col > UNIX_THRESH
    n_corrupted = int(corrupted_mask.sum())
    assert n_corrupted > 0, "expected at least one corrupted (>1.5e9) packets_iat_mean row in the original CTGAN file"

    first_corrupted_idx = corrupted_mask.idxmax()
    trans_full = pd.read_csv(
        "/path/to/repo/core/BCCC/pilot_leakage_free/generators_v5_original/CTGAN_v5_raw_labeled.csv",
        skiprows=range(1, first_corrupted_idx + 1), nrows=1, low_memory=False,
    )
    actual = trans_full["packets_iat_mean"].iloc[0]
    assert actual == 0.0, (
        f"row {first_corrupted_idx} had raw packets_iat_mean={raw_col.iloc[first_corrupted_idx]:.3e} "
        f"(>UNIX_THRESH) -- expected IAT-fix to zero it before log1p, giving exactly 0.0, got {actual}"
    )
    print(f"[PASS] test_iat_corrupted_row_found_and_zeroed_then_log1p "
          f"(row {first_corrupted_idx}: raw={raw_col.iloc[first_corrupted_idx]:.3e} -> fixed+log1p={actual})")


def test_non_log1p_column_passes_through_unchanged():
    orig, trans = _load_pair()
    lower_map = {c.lower(): c for c in orig.columns}
    raw_val = orig[lower_map["src_port"]].iloc[0]
    actual = trans["src_port"].iloc[0]
    assert raw_val == actual, (
        f"src_port is not a log1p_feature and should pass through unchanged: raw={raw_val} transformed={actual}"
    )
    print(f"[PASS] test_non_log1p_column_passes_through_unchanged (src_port={raw_val} in both)")


if __name__ == "__main__":
    test_log1p_count_column_known_row()
    test_iat_column_below_threshold_gets_plain_log1p()
    test_iat_corrupted_row_found_and_zeroed_then_log1p()
    test_non_log1p_column_passes_through_unchanged()
    print("\nAll known-row transform validation tests passed.")
