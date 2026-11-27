"""
test_v5_bccc_preprocessing.py
-----------------------------------
Validation tests for the BCCC-specific preprocessing fixes added to
12_check_validity_v5_original.py's load_gen_csv() after the first run
of that script surfaced two real problems (not bugs in the test, real
scale/corruption issues in the original files -- see that script's
module docstring for the full discovery narrative):

  1. IAT Unix-timestamp corruption fix (CICFlowMeter bug): values above
     UNIX_THRESH in the 21 iat_fixed_columns must be replaced with 0.
  2. log1p transform: applied ONLY to the exact 119-column
     log1p_features set from bccc_iat_fixed_clean_meta.json, applied
     AFTER the IAT fix (order matters -- an unfixed ~1.7e9 value would
     log1p to ~21.25, silently hiding the corruption instead of zeroing
     it).
  3. inf/-inf/NaN replacement with the file's own per-column median,
     applied after both of the above (matches
     preprocess_bccc_iat_fixed.py's Step 4 exactly).

Run directly: python test_v5_bccc_preprocessing.py
"""
import numpy as np
import pandas as pd

UNIX_THRESH = 1_500_000_000


def apply_v5_bccc_fixes(df, feature_cols, corrupted_iat_cols, log1p_features):
    """Reimplementation of load_gen_csv()'s transform body (post column
    resolution/subsetting), isolated for testing."""
    df = df.copy()

    n_iat_fixed = 0
    for c in corrupted_iat_cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce")
            mask = v > UNIX_THRESH
            n_iat_fixed += int(mask.sum())
            df.loc[mask, c] = 0

    for c in feature_cols:
        if c in log1p_features:
            v = pd.to_numeric(df[c], errors="coerce").clip(lower=0)
            df[c] = np.log1p(v)

    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    inf_mask = np.isinf(df[feature_cols].to_numpy(dtype="float64"))
    inf_count = int(inf_mask.sum())
    nan_count = int(df[feature_cols].isna().sum().sum())
    if inf_count > 0 or nan_count > 0:
        df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
        col_medians = df[feature_cols].median()
        df[feature_cols] = df[feature_cols].fillna(col_medians)

    return df, n_iat_fixed, inf_count, nan_count


def test_iat_corruption_replaced_with_zero():
    df = pd.DataFrame({"packets_iat_mean": [1_700_000_000.0, 3.0, 0.0]})
    out, n_fixed, _, _ = apply_v5_bccc_fixes(
        df, ["packets_iat_mean"], ["packets_iat_mean"], set()
    )
    assert n_fixed == 1
    assert out["packets_iat_mean"].tolist() == [0.0, 3.0, 0.0]
    print("[PASS] test_iat_corruption_replaced_with_zero")


def test_iat_values_below_threshold_untouched():
    df = pd.DataFrame({"packets_iat_mean": [1_499_999_999.0, 5.0]})
    out, n_fixed, _, _ = apply_v5_bccc_fixes(
        df, ["packets_iat_mean"], ["packets_iat_mean"], set()
    )
    assert n_fixed == 0
    assert out["packets_iat_mean"].tolist() == [1_499_999_999.0, 5.0]
    print("[PASS] test_iat_values_below_threshold_untouched")


def test_iat_fix_precedes_log1p():
    # if IAT-fix ran AFTER log1p, log1p(1.7e9) ~= 21.25 would survive
    # undetected; correct order must zero it out first.
    df = pd.DataFrame({"packets_iat_mean": [1_700_000_000.0]})
    out, n_fixed, _, _ = apply_v5_bccc_fixes(
        df, ["packets_iat_mean"], ["packets_iat_mean"], {"packets_iat_mean"}
    )
    assert n_fixed == 1
    assert out["packets_iat_mean"].iloc[0] == 0.0, "IAT fix must run before log1p, not after"
    print("[PASS] test_iat_fix_precedes_log1p")


def test_log1p_applied_only_to_named_columns():
    df = pd.DataFrame({"count_col": [3.0], "other_col": [3.0]})
    out, _, _, _ = apply_v5_bccc_fixes(
        df, ["count_col", "other_col"], [], {"count_col"}
    )
    assert out["count_col"].iloc[0] == np.log1p(3.0)
    assert out["other_col"].iloc[0] == 3.0, "non-log1p_features column must stay untransformed"
    print("[PASS] test_log1p_applied_only_to_named_columns")


def test_inf_replaced_with_column_median():
    df = pd.DataFrame({"rate_col": [1.0, 2.0, np.inf, 3.0]})
    out, _, n_inf, n_nan = apply_v5_bccc_fixes(df, ["rate_col"], [], set())
    assert n_inf == 1
    assert out["rate_col"].iloc[2] == pytest_approx_median([1.0, 2.0, 3.0])
    print("[PASS] test_inf_replaced_with_column_median")


def pytest_approx_median(values):
    return float(pd.Series(values).median())


def test_no_inf_or_nan_means_no_op():
    df = pd.DataFrame({"rate_col": [1.0, 2.0, 3.0]})
    out, _, n_inf, n_nan = apply_v5_bccc_fixes(df, ["rate_col"], [], set())
    assert n_inf == 0 and n_nan == 0
    assert out["rate_col"].tolist() == [1.0, 2.0, 3.0]
    print("[PASS] test_no_inf_or_nan_means_no_op")


if __name__ == "__main__":
    test_iat_corruption_replaced_with_zero()
    test_iat_values_below_threshold_untouched()
    test_iat_fix_precedes_log1p()
    test_log1p_applied_only_to_named_columns()
    test_inf_replaced_with_column_median()
    test_no_inf_or_nan_means_no_op()
    print("\nAll v5 BCCC-preprocessing validation tests passed.")
