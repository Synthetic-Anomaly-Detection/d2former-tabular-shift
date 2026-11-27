"""
test_v5_original_loading.py
----------------------------------
Validation tests for the v5-specific data-loading logic introduced in
APA's 14_check_validity_v5_original.py and BCCC's
12_check_validity_v5_original.py (both scripts share the identical
load_gen_csv() implementation; tested once here against a
reconstruction of that exact logic to avoid a runtime import of a
long-running __main__ script).

Covers:
  1. Case-insensitive column resolution (the real bug found in the
     original BCCC files: packets_IAT_* vs. expected packets_iat_*)
     correctly renames to the canonical (expected) spelling.
  2. An exact-case match is left untouched (no double-rename).
  3. A genuinely missing column (no case-insensitive match at all)
     still raises ValueError -- case-insensitive matching must not
     silently paper over a real schema gap.
  4. Duplicate columns (e.g. two "Label" columns, seen in 3 of the
     original APA files) are resolved to the first occurrence, not
     silently summed/averaged or left ambiguous.
  5. The returned frame only contains FEATURE_COLS + [LABEL_COL], in
     that exact column set (no stray extra columns carried through).
"""
import pandas as pd


def load_gen_csv_from_df(df: pd.DataFrame, feature_cols, label_col):
    """Reimplementation of the load_gen_csv() body (post pd.read_csv),
    isolated for testing without touching disk or a real generator file."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    lower_map = {c.lower(): c for c in df.columns}
    rename = {}
    for want in feature_cols + [label_col]:
        if want in df.columns:
            continue
        if want.lower() in lower_map:
            rename[lower_map[want.lower()]] = want
    df = df.rename(columns=rename)
    missing = [c for c in feature_cols + [label_col] if c not in df.columns]
    if missing:
        raise ValueError(f"missing expected columns {missing}")
    df[label_col] = df[label_col].astype(str).str.strip()
    return df[feature_cols + [label_col]]


def test_case_insensitive_rename():
    df = pd.DataFrame({
        "packets_IAT_mean": [1.0, 2.0],
        "packets_IAT_std": [0.1, 0.2],
        "Label": ["Benign", "Attack"],
    })
    out = load_gen_csv_from_df(df, ["packets_iat_mean", "packets_iat_std"], "Label")
    assert list(out.columns) == ["packets_iat_mean", "packets_iat_std", "Label"]
    assert out["packets_iat_mean"].tolist() == [1.0, 2.0]
    print("[PASS] test_case_insensitive_rename")


def test_exact_case_match_untouched():
    df = pd.DataFrame({"packets_iat_mean": [5.0], "Label": ["Benign"]})
    out = load_gen_csv_from_df(df, ["packets_iat_mean"], "Label")
    assert out["packets_iat_mean"].tolist() == [5.0]
    print("[PASS] test_exact_case_match_untouched")


def test_genuinely_missing_column_still_raises():
    df = pd.DataFrame({"some_other_col": [1.0], "Label": ["Benign"]})
    try:
        load_gen_csv_from_df(df, ["packets_iat_mean"], "Label")
        raised = False
    except ValueError as e:
        raised = "missing expected columns" in str(e)
    assert raised, "genuinely missing column must still raise ValueError"
    print("[PASS] test_genuinely_missing_column_still_raises")


def test_duplicate_columns_resolved_to_first():
    df = pd.DataFrame([[1.0, 2.0, "Benign"]], columns=["feat_a", "feat_a", "Label"])
    out = load_gen_csv_from_df(df, ["feat_a"], "Label")
    assert out.shape == (1, 2)
    assert out["feat_a"].iloc[0] == 1.0
    print("[PASS] test_duplicate_columns_resolved_to_first")


def test_output_column_set_exact():
    df = pd.DataFrame({
        "feat_a": [1.0], "feat_b": [2.0], "extra_unused_col": [99.0], "Label": ["Attack"],
    })
    out = load_gen_csv_from_df(df, ["feat_a", "feat_b"], "Label")
    assert list(out.columns) == ["feat_a", "feat_b", "Label"]
    print("[PASS] test_output_column_set_exact")


def test_mixed_case_and_exact_case_coexist():
    # one column needs case-insensitive resolution, another already matches exactly
    df = pd.DataFrame({
        "FWD_PACKETS_IAT_MAX": [3.0],
        "packets_iat_mean": [4.0],
        "Label": ["Benign"],
    })
    out = load_gen_csv_from_df(df, ["fwd_packets_iat_max", "packets_iat_mean"], "Label")
    assert out["fwd_packets_iat_max"].tolist() == [3.0]
    assert out["packets_iat_mean"].tolist() == [4.0]
    print("[PASS] test_mixed_case_and_exact_case_coexist")


if __name__ == "__main__":
    test_case_insensitive_rename()
    test_exact_case_match_untouched()
    test_genuinely_missing_column_still_raises()
    test_duplicate_columns_resolved_to_first()
    test_output_column_set_exact()
    test_mixed_case_and_exact_case_coexist()
    print("\nAll v5 data-loading validation tests passed.")
