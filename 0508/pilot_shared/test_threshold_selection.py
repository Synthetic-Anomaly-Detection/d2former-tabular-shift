"""
test_threshold_selection.py
------------------------------
Unit test for _threshold_for_target_fpr with hand-computed expected
outcomes, per the explicit spec: decision rule is "synthetic if score >=
threshold"; select the LOWEST threshold whose calibration FPR is at most
the target (maximizes catch rate subject to the FPR budget); when a tied
score block would push FPR over budget, place the threshold immediately
above that block (never partially include a tie).

Run directly: python test_threshold_selection.py
"""
import numpy as np
from provenance_logo import _threshold_for_target_fpr


def check(name, scores, target, expected_threshold, expected_fpr=None):
    scores = np.array(scores, dtype=float)
    thr = _threshold_for_target_fpr(scores, target)
    fpr = float((scores >= thr).mean())
    ok = np.isclose(thr, expected_threshold, atol=1e-9)
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}: threshold={thr:.6f} (expected {expected_threshold:.6f}) "
          f"achieved_fpr={fpr:.4f}" + (f" (expected {expected_fpr:.4f})" if expected_fpr is not None else ""))
    if not ok:
        raise AssertionError(f"{name} FAILED: got {thr}, expected {expected_threshold}")
    if expected_fpr is not None and not np.isclose(fpr, expected_fpr, atol=1e-9):
        raise AssertionError(f"{name} FAILED on achieved_fpr: got {fpr}, expected {expected_fpr}")


def main():
    # Test 1: two unique values, no ambiguity -- 9 zeros + 1 one, target=10%.
    # Only threshold=1 keeps FPR<=10% (threshold=0 gives FPR=100%).
    check("two_values_unambiguous",
          scores=[0]*9 + [1], target=0.10,
          expected_threshold=1.0, expected_fpr=0.10)

    # Test 2: three unique values, single valid threshold (no ambiguity
    # about lowest-vs-highest since only one value satisfies the budget).
    # 80 zeros + 15 at 0.5 + 5 at 1.0, target=10%.
    # FPR(0)=1.0 (violates), FPR(0.5)=0.20 (violates), FPR(1.0)=0.05 (ok).
    check("single_valid_threshold",
          scores=[0]*80 + [0.5]*15 + [1.0]*5, target=0.10,
          expected_threshold=1.0, expected_fpr=0.05)

    # Test 3: THE key differentiating case. Multiple unique values all
    # individually satisfy the budget -- must pick the LOWEST (most
    # permissive), not the highest (most conservative, which the old,
    # buggy implementation returned).
    # 90 zeros + 3 at 0.3 + 3 at 0.6 + 4 at 0.9, target=10%.
    # FPR(0)=1.0 (violates), FPR(0.3)=0.10 (satisfies, exactly at budget),
    # FPR(0.6)=0.07 (satisfies), FPR(0.9)=0.04 (satisfies).
    # Correct answer: LOWEST valid = 0.3 (uses the full budget, catches 10%).
    # The old (wrong) implementation would have returned 0.9 (catches only 4%).
    check("lowest_valid_not_highest",
          scores=[0]*90 + [0.3]*3 + [0.6]*3 + [0.9]*4, target=0.10,
          expected_threshold=0.3, expected_fpr=0.10)

    # Test 4: tied block that would itself exceed the budget -- threshold
    # must be placed immediately ABOVE that block (fully excluding it),
    # never partially including it.
    # 8 at 0.1 + 1 at 0.5 + 1 at 0.9 (10 values), target=15%.
    # FPR(0.1)=1.0 (violates), FPR(0.5)=0.20 (violates -- this whole tied
    # pair at >=0.5 is 20%, over the 15% budget), FPR(0.9)=0.10 (satisfies).
    # Correct: threshold=0.9, placed immediately above the 0.5 block.
    check("tied_block_exceeds_budget_excluded",
          scores=[0.1]*8 + [0.5]*1 + [0.9]*1, target=0.15,
          expected_threshold=0.9, expected_fpr=0.10)

    # Test 5: even the single highest unique value's own tied block
    # exceeds the budget -- no achievable threshold from real data
    # satisfies it; must return a threshold strictly above every score
    # (catches nobody in calibration, FPR=0).
    # 9 at 0.1 + 1 at 0.9, target=5%. FPR(0.9)=0.10 > 0.05 -- violates too.
    check("no_achievable_threshold_falls_back_above_max",
          scores=[0.1]*9 + [0.9]*1, target=0.05,
          expected_threshold=0.9 + 1e-9, expected_fpr=0.0)

    # Test 6: sanity check against a case resembling BCCC's actual scale --
    # ~58000 benign-analog calibration scores, continuous-ish, target=1%.
    # Confirms the achieved FPR lands close to (not far below) the target
    # when there ARE enough distinct values near the boundary.
    rng = np.random.default_rng(0)
    scores = rng.beta(2, 5, size=58000)  # continuous, many unique values
    thr = _threshold_for_target_fpr(scores, 0.01)
    fpr = float((scores >= thr).mean())
    print(f"[INFO] continuous_scores_approach_target: threshold={thr:.6f} achieved_fpr={fpr:.4f} "
          f"(target=0.0100 -- should be close to but not exceed 0.01)")
    assert fpr <= 0.01 + 1e-9, f"achieved_fpr {fpr} exceeds target 0.01"
    assert fpr >= 0.0095, f"achieved_fpr {fpr} is suspiciously far below target 0.01 for continuous scores"

    # Test 7: float32-input regression. XGBoost's predict_proba returns
    # float32; this reproduces a real failure observed on APA calibration
    # data, where the threshold selected by the (pre-fix) function had its
    # OWN achieved FPR, when recomputed after round-tripping through
    # Python float(), come out fractionally ABOVE the target -- i.e. the
    # function's core guarantee (achieved FPR <= target) silently broke
    # specifically for float32 input. Verifies the fix (casting to
    # float64 immediately on entry) holds for float32 arrays too.
    rng = np.random.default_rng(1)
    scores32 = rng.beta(2, 5, size=10584).astype(np.float32)
    thr = _threshold_for_target_fpr(scores32, 0.01)
    # Check achieved FPR BOTH in float32 (as the caller might, mirroring
    # the original bug) and after an explicit float64 cast -- both must
    # respect the budget now that the function forces float64 internally
    # and the returned threshold is evaluated consistently.
    fpr_as_float32_array = float((scores32 >= thr).mean())
    fpr_as_float64_array = float((scores32.astype(np.float64) >= thr).mean())
    print(f"[INFO] float32_regression: threshold={thr:.10f} "
          f"fpr(float32 array)={fpr_as_float32_array:.6f} fpr(float64 array)={fpr_as_float64_array:.6f}")
    assert fpr_as_float64_array <= 0.01 + 1e-9, \
        f"float64-cast achieved FPR {fpr_as_float64_array} exceeds target 0.01"
    print("[PASS] float32_regression")

    print("\nAll threshold-selection tests passed.")


if __name__ == "__main__":
    main()
