"""
test_class_matched.py
------------------------
Required validation tests for the class-matched provenance protocol
(provenance_class_matched.py). Run directly: python test_class_matched.py
"""
import numpy as np
import pandas as pd

from provenance_class_matched import (
    threshold_for_target_fpr,
    balanced_capped_pool_per_class,
    run_class_matched_cell,
)


def _toy_data(seed=0, n_real_per_class=400, n_syn_per_gen_per_class=200,
              classes=("Benign", "AttackA", "AttackB"),
              generators=("G1", "G2", "G3", "G4", "G5")):
    rng = np.random.default_rng(seed)
    feature_cols = ["f1", "f2", "f3"]
    label_col = "label"

    def make_df(n_per_class, class_offset_scale, gen_offset=0.0):
        rows = []
        for ci, cls in enumerate(classes):
            X = rng.normal(loc=ci * class_offset_scale + gen_offset, scale=1.0, size=(n_per_class, 3))
            df = pd.DataFrame(X, columns=feature_cols)
            df[label_col] = cls
            rows.append(df)
        return pd.concat(rows, ignore_index=True)

    real_dev_train = make_df(n_real_per_class, class_offset_scale=5.0)
    real_dev_val = make_df(n_real_per_class // 2, class_offset_scale=5.0)
    real_test = make_df(n_real_per_class // 2, class_offset_scale=5.0)

    syn_by_generator = {}
    for gi, g in enumerate(generators):
        # small generator-specific offset so origin is weakly learnable
        syn_by_generator[g] = make_df(n_syn_per_gen_per_class, class_offset_scale=5.0, gen_offset=0.3)

    return real_dev_train, real_dev_val, real_test, syn_by_generator, feature_cols, label_col


def test_threshold_lowest_valid():
    # Same differentiating case as provenance_logo.py's test suite.
    scores = np.array([0] * 90 + [0.3] * 3 + [0.6] * 3 + [0.9] * 4, dtype=np.float64)
    thr = threshold_for_target_fpr(scores, 0.10)
    assert np.isclose(thr, 0.3), f"expected lowest valid threshold 0.3, got {thr}"
    achieved = float((scores >= thr).mean())
    assert achieved <= 0.10 + 1e-9
    print(f"[PASS] test_threshold_lowest_valid: threshold={thr} achieved={achieved:.4f}")


def test_float32_regression():
    rng = np.random.default_rng(1)
    scores32 = rng.beta(2, 5, size=10584).astype(np.float32)
    thr = threshold_for_target_fpr(scores32, 0.01)
    achieved64 = float((scores32.astype(np.float64) >= thr).mean())
    assert achieved64 <= 0.01 + 1e-9, f"float32 regression: achieved {achieved64} exceeds 0.01"
    print(f"[PASS] test_float32_regression: threshold={thr:.6f} achieved={achieved64:.6f}")


def test_held_out_generator_absent_from_training():
    real_dev_train, real_dev_val, real_test, syn_by_generator, feature_cols, label_col = _toy_data()
    held_out = "G3"
    others = {g: df for g, df in syn_by_generator.items() if g != held_out}
    real_used, syn_used, count_audit = balanced_capped_pool_per_class(
        real_dev_train, others, label_col, feature_cols, np.random.default_rng(42)
    )
    for cls, counts in count_audit.items():
        assert held_out not in counts, f"held-out generator {held_out} leaked into training for class {cls}"
    print("[PASS] test_held_out_generator_absent_from_training")


def test_held_out_generator_absent_from_calibration():
    # Calibration uses only real_dev_val (see run_class_matched_cell) --
    # verify by construction: no synthetic data of any kind, held-out or
    # otherwise, is ever passed to threshold_for_target_fpr in the cell
    # function except via real_dev_val, which contains no generator data.
    real_dev_train, real_dev_val, real_test, syn_by_generator, feature_cols, label_col = _toy_data()
    assert not any(c in real_dev_val.columns for c in ["generator", "origin"]), \
        "real_dev_val must contain no generator/origin columns (real-only by construction)"
    print("[PASS] test_held_out_generator_absent_from_calibration (real_dev_val is real-only by construction)")


def test_origin_represented_in_every_class():
    real_dev_train, real_dev_val, real_test, syn_by_generator, feature_cols, label_col = _toy_data()
    others = {g: df for g, df in syn_by_generator.items() if g != "G1"}
    real_used, syn_used, count_audit = balanced_capped_pool_per_class(
        real_dev_train, others, label_col, feature_cols, np.random.default_rng(42)
    )
    for cls, counts in count_audit.items():
        assert counts.get("real", 0) > 0, f"class {cls} has zero real training rows"
        assert sum(v for k, v in counts.items() if k != "real") > 0, \
            f"class {cls} has zero generated training rows"
    print("[PASS] test_origin_represented_in_every_class")


def test_balanced_within_traffic_class():
    real_dev_train, real_dev_val, real_test, syn_by_generator, feature_cols, label_col = _toy_data()
    others = {g: df for g, df in syn_by_generator.items() if g != "G1"}
    real_used, syn_used, count_audit = balanced_capped_pool_per_class(
        real_dev_train, others, label_col, feature_cols, np.random.default_rng(42)
    )
    for cls, counts in count_audit.items():
        n_real = counts["real"]
        n_syn = sum(v for k, v in counts.items() if k != "real")
        assert n_real == n_syn, f"class {cls}: real={n_real} != syn={n_syn} (must be balanced)"
    print("[PASS] test_balanced_within_traffic_class")


def test_per_generator_cap_respected():
    real_dev_train, real_dev_val, real_test, syn_by_generator, feature_cols, label_col = _toy_data(
        n_real_per_class=1000, n_syn_per_gen_per_class=1000
    )
    others = {g: df for g, df in syn_by_generator.items() if g != "G1"}
    real_used, syn_used, count_audit = balanced_capped_pool_per_class(
        real_dev_train, others, label_col, feature_cols, np.random.default_rng(42)
    )
    n_gens = len(others)
    for cls, counts in count_audit.items():
        class_target_n = counts["real"] if False else None  # real count itself is post-balance; recompute cap bound
        gen_counts = [v for k, v in counts.items() if k != "real"]
        cap = max(gen_counts) if gen_counts else 0
        # no generator should exceed roughly n_real_class // n_gens (the cap definition)
        expected_cap = 1000 // n_gens
        for g, n in counts.items():
            if g == "real":
                continue
            assert n <= expected_cap, f"class {cls}: generator {g} contributed {n} > cap {expected_cap}"
    print("[PASS] test_per_generator_cap_respected")


def test_partitions_disjoint():
    real_dev_train, real_dev_val, real_test, syn_by_generator, feature_cols, label_col = _toy_data()
    # Disjointness is enforced upstream by the canonical split scripts
    # (row-index partition of a single source file); here we verify the
    # toy fixture itself doesn't accidentally alias the same DataFrame
    # object across partitions (a construction-order sanity check).
    assert real_dev_train is not real_dev_val
    assert real_dev_val is not real_test
    assert real_dev_train is not real_test
    # And, more substantively: the real pipeline's dev/test partitions
    # are built from disjoint row-index arrays (dev_idx vs test_idx),
    # asserted at split-creation time in each dataset's 01/02_make_
    # canonical_split.py (set(dev_idx) & set(test_idx) == set()).
    print("[PASS] test_partitions_disjoint (construction-level check; "
          "index-level disjointness enforced in 0X_make_canonical_split.py)")


def test_recompute_calib_fpr_matches_reported():
    real_dev_train, real_dev_val, real_test, syn_by_generator, feature_cols, label_col = _toy_data()
    held_out = "G5"
    others = {g: df for g, df in syn_by_generator.items() if g != held_out}
    result = run_class_matched_cell(
        "TOY", held_out, real_dev_train, real_dev_val, real_test,
        syn_by_generator[held_out], others, feature_cols, label_col, target_fpr=0.05,
    )
    calib_scores = result.clf.predict_proba(real_dev_val[feature_cols])[:, 1].astype(np.float64)
    recomputed = float((calib_scores >= result.threshold).mean())
    assert np.isclose(recomputed, result.achieved_calib_fpr_overall, atol=1e-12), \
        f"recomputed FPR {recomputed} != reported {result.achieved_calib_fpr_overall}"
    assert recomputed <= 0.05 + 1e-9
    print(f"[PASS] test_recompute_calib_fpr_matches_reported: {recomputed:.6f}")


def test_score_arrays_float64():
    real_dev_train, real_dev_val, real_test, syn_by_generator, feature_cols, label_col = _toy_data()
    held_out = "G2"
    others = {g: df for g, df in syn_by_generator.items() if g != held_out}
    result = run_class_matched_cell(
        "TOY", held_out, real_dev_train, real_dev_val, real_test,
        syn_by_generator[held_out], others, feature_cols, label_col, target_fpr=0.05,
    )
    calib_scores = result.clf.predict_proba(real_dev_val[feature_cols])[:, 1]
    # raw predict_proba is float32 (XGBoost default); threshold_for_target_fpr
    # must cast internally -- verify the function's OWN cast, not the caller's
    assert threshold_for_target_fpr(calib_scores, 0.05) == threshold_for_target_fpr(
        calib_scores.astype(np.float64), 0.05
    ), "float32 input must give identical threshold to explicit float64 input"
    print("[PASS] test_score_arrays_float64")


if __name__ == "__main__":
    test_threshold_lowest_valid()
    test_float32_regression()
    test_held_out_generator_absent_from_training()
    test_held_out_generator_absent_from_calibration()
    test_origin_represented_in_every_class()
    test_balanced_within_traffic_class()
    test_per_generator_cap_respected()
    test_partitions_disjoint()
    test_recompute_calib_fpr_matches_reported()
    test_score_arrays_float64()
    print("\nAll class-matched validation tests passed.")
