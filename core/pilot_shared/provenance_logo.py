"""
provenance_logo.py
--------------------
Shared leave-one-generator-out ATTACK-VS-ATTACK provenance-filter
methodology, used by both the APA and BCCC leakage-free pilots.

SCOPE: this experiment is attack-only throughout, and specifically
ORIGIN-of-attack-only: it does not use real benign flows for training,
calibration, or the AUROC/catch-rate metrics at all. This is a deliberate
redesign (superseding an earlier version of this module) to remove a
confound: mixing real benign into the "origin=real" training/calibration
population let the classifier partly learn attack-vs-benign traffic
magnitude as a proxy for real-vs-synthetic, which is not what a
provenance filter is supposed to detect and which inflated apparent
performance on datasets (APA) where benign and attack are trivially
separable by magnitude alone.

For each held-out generator g:
  1. TRAIN a single XGBoost real-attack-vs-generated-attack classifier on:
       real ATTACK flows from dev_train (origin=0, real)
       vs. pooled GENERATED ATTACK flows from the four generators OTHER
       than g (origin=1, generated). g never appears here. The two origin
       classes are balanced (equal total count), and within the pooled
       synthetic side no single generator may supply more than an equal
       share (total_target // 4) of the training positives, so one
       generator cannot dominate the "generated" class.
  2. CALIBRATE three thresholds (targeting origin-FPR = 0.1%, 1%, 5% on
     REAL ATTACK traffic) using ONLY real ATTACK flows from dev_val (a
     split disjoint from dev_train and from the real test partition).
     g's synthetic attacks never appear here. No synthetic calibration
     slice is needed -- FPR is a negative(real)-class-only quantity, and
     the negative class here is real attack.
  3. TEST catch rate and AUROC using: real ATTACK flows from the untouched
     test partition (negative) and g's FULL generated-attack output for
     this variant (positive). Real BENIGN flows are NOT part of this
     computation.
  4. SEPARATELY, as a deployment diagnostic (not part of the provenance
     AUROC/FPR above), apply the SAME fixed threshold to real BENIGN test
     flows and report the "real-benign rejection rate" -- what fraction
     of ordinary benign traffic would be needlessly blocked if this
     attack-provenance filter were deployed on all traffic, not just
     attack-labeled traffic. Kept explicitly separate from "provenance
     FPR" (which means FPR on real ATTACK) in every output field name.

THRESHOLD SELECTION (decision rule: "synthetic if score >= threshold"):
returns the LOWEST threshold whose real-attack-validation FPR is at most
the target -- i.e. the most permissive threshold that still respects the
budget, maximizing catch rate subject to it. Tie-safe by construction: a
tied score block that would itself exceed the budget is never partially
included -- the threshold is placed immediately above it. See
test_threshold_selection.py for hand-verified test cases, including the
case that distinguishes this from two previously-shipped, incorrect
versions (one tie-unsafe and prone to catastrophic overshoot on coarse
feature spaces; one tie-safe but which picked the HIGHEST valid threshold,
needlessly collapsing the achieved FPR toward 0 instead of using the
budget).

AUROC vs. catch-rate-at-fixed-FPR are reported as DISTINCT quantities and
must not be conflated in prose: AUROC summarizes ranking quality across
all possible thresholds; catch-rate-at-a-fixed-low-FPR asks a narrower,
operationally relevant question (how many attacks get through at a
specific, strict false-positive budget).
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier

TARGET_FPRS = (0.001, 0.01, 0.05)
SEED = 42


@dataclass
class LogoCellResult:
    dataset: str
    held_out_generator: str
    variant: str
    n_train_real_attack: int
    n_train_syn_attack: int
    n_train_syn_per_generator: dict            # generator_name -> n rows contributed to training
    n_calib_real_attack: int
    n_test_real_attack: int
    n_test_real_benign: int
    n_test_syn_attack: int
    auroc: float                                # real_attack (neg) vs. g's syn_attack (pos) ONLY
    auprc: float
    thresholds: dict = field(default_factory=dict)          # target_fpr -> threshold value
    catch_rate: dict = field(default_factory=dict)           # target_fpr -> TPR on g's syn attacks
    observed_fpr_real_attack: dict = field(default_factory=dict)   # target_fpr -> observed FPR on real ATTACK
    real_benign_rejection_rate: dict = field(default_factory=dict)  # target_fpr -> frac of real BENIGN flagged (separate diagnostic)
    low_support: bool = False
    note: Optional[str] = None
    clf: object = None
    threshold_1pct: float = None
    achieved_calib_fpr: dict = field(default_factory=dict)   # target_fpr -> FPR on the EXACT calib scores used to pick that threshold (no re-inference)

    def to_flat_rows(self):
        rows = []
        for target in TARGET_FPRS:
            rows.append({
                "dataset": self.dataset,
                "held_out_generator": self.held_out_generator,
                "variant": self.variant,
                "target_fpr": target,
                "threshold": self.thresholds.get(target),
                "catch_rate": self.catch_rate.get(target),
                "observed_fpr_real_attack": self.observed_fpr_real_attack.get(target),
                "real_benign_rejection_rate": self.real_benign_rejection_rate.get(target),
                "auroc": self.auroc,
                "auprc": self.auprc,
                "n_train_real_attack": self.n_train_real_attack,
                "n_train_syn_attack": self.n_train_syn_attack,
                "n_calib_real_attack": self.n_calib_real_attack,
                "n_test_real_attack": self.n_test_real_attack,
                "n_test_real_benign": self.n_test_real_benign,
                "n_test_syn_attack": self.n_test_syn_attack,
                "low_support": self.low_support,
                "note": self.note,
            })
        return rows


def _fit_classifier(X_train, y_train):
    clf = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        eval_metric="logloss",
    )
    clf.fit(X_train, y_train)
    return clf


def _threshold_for_target_fpr(scores_neg: np.ndarray, target_fpr: float) -> float:
    """Decision rule: "synthetic if score >= threshold". Returns the LOWEST
    threshold such that fraction(scores_neg >= threshold) <= target_fpr --
    i.e. the most permissive threshold that still respects the FPR budget,
    which maximizes catch rate subject to that budget. Chosen entirely from
    a NEGATIVE-class score sample (real attacks in the current provenance
    design) -- no positive/synthetic scores are needed to define an FPR
    threshold, since FPR is a negative-class-only quantity by definition.

    TIE-SAFE by construction: walks sorted UNIQUE score values in ASCENDING
    order and returns the first (lowest) one whose own tied-block-inclusive
    FPR is <= target_fpr. A tied block that would itself push FPR over the
    budget is therefore never partially included -- the search simply
    continues to the next higher unique value, placing the threshold
    immediately above the offending block. If even the single highest
    unique value's tied block still exceeds the budget, falls back to a
    threshold strictly above every score (FPR=0 on calibration).

    Verified with hand-computed test cases in test_threshold_selection.py
    (including a float32-input regression case: XGBoost's predict_proba
    returns float32, and comparing a float32 array against a value that
    started as a float32 array element but was cast to Python float via
    float(v) can silently disagree with the same comparison done while v
    was still a raw float32 numpy scalar, depending on numpy's dtype-
    promotion path for the comparison -- observed in practice on real
    APA calibration data, where a threshold picked because its OWN
    on-the-fly frac was <= target later re-evaluated to a frac fractionally
    above target once round-tripped through float(). Forcing float64
    throughout, from the moment scores_neg enters this function, removes
    the ambiguity entirely.)"""
    if len(scores_neg) == 0:
        return float("inf")
    scores_neg = np.asarray(scores_neg, dtype=np.float64)
    sorted_unique_asc = np.sort(np.unique(scores_neg))
    for v in sorted_unique_asc:
        if float((scores_neg >= v).mean()) <= target_fpr:
            return float(v)
    return float(sorted_unique_asc[-1]) + 1e-9


def _balanced_pooled_synthetic(pooled_by_generator: dict, target_n: int, rng: np.random.Generator):
    """Caps each contributing generator's share at target_n // n_generators
    so no single generator dominates the pooled synthetic (positive) class,
    then concatenates. Returns (pooled_df, per_generator_counts)."""
    gens = list(pooled_by_generator.keys())
    per_gen_cap = max(1, target_n // max(1, len(gens)))
    parts, counts = [], {}
    for g in gens:
        df = pooled_by_generator[g]
        n = min(len(df), per_gen_cap)
        if n == 0:
            counts[g] = 0
            continue
        idx = rng.choice(len(df), n, replace=False)
        parts.append(df.iloc[idx])
        counts[g] = n
    pooled = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=next(iter(pooled_by_generator.values())).columns)
    return pooled, counts


def run_logo_cell(
    dataset_name: str,
    held_out_generator: str,
    variant: str,
    real_train_attack: pd.DataFrame,
    real_calib_attack: pd.DataFrame,
    real_test_attack: pd.DataFrame,
    real_test_benign: pd.DataFrame,
    pooled_other_generators_syn_by_gen: dict,      # generator_name -> df (already excludes held_out_generator)
    held_out_syn: pd.DataFrame,                     # held_out_generator's full output for this variant
    feature_cols: list[str],
    low_support_threshold: int = 1000,
) -> LogoCellResult:
    rng = np.random.default_rng(SEED)

    if held_out_syn is None or len(held_out_syn) == 0:
        return LogoCellResult(
            dataset=dataset_name, held_out_generator=held_out_generator, variant=variant,
            n_train_real_attack=len(real_train_attack), n_train_syn_attack=0, n_train_syn_per_generator={},
            n_calib_real_attack=len(real_calib_attack),
            n_test_real_attack=len(real_test_attack), n_test_real_benign=len(real_test_benign),
            n_test_syn_attack=0, auroc=float("nan"), auprc=float("nan"),
            low_support=True, note=f"no {variant} rows for held-out generator {held_out_generator}",
        )

    # --- Item 1: balance origin classes, cap any single generator's share
    # of the pooled synthetic (positive) class. ---
    target_n = len(real_train_attack)
    pooled_syn, per_gen_counts = _balanced_pooled_synthetic(
        {g: df[feature_cols] for g, df in pooled_other_generators_syn_by_gen.items()}, target_n, rng
    )
    n_syn_train = len(pooled_syn)
    # balance the real side down to match, if the synthetic pool ended up smaller
    if n_syn_train < len(real_train_attack):
        idx = rng.choice(len(real_train_attack), n_syn_train, replace=False)
        real_train_use = real_train_attack.iloc[idx]
    else:
        real_train_use = real_train_attack

    X_train = pd.concat([real_train_use[feature_cols], pooled_syn], ignore_index=True)
    y_train = np.array([0] * len(real_train_use) + [1] * len(pooled_syn))
    clf = _fit_classifier(X_train, y_train)

    # All predict_proba outputs are cast to float64 immediately: XGBoost
    # returns float32, and comparing a float32 array against a threshold
    # value that started as a float32 element but round-tripped through
    # Python float() can disagree with the comparison done while still in
    # float32 (numpy's dtype-promotion path for array-vs-scalar comparison
    # is not guaranteed value-preserving across that boundary) -- observed
    # in practice as a threshold whose own achieved calibration FPR, when
    # recomputed after the fact, came out fractionally above target. A
    # single consistent dtype from the moment scores exist removes the
    # ambiguity for every downstream comparison in this function.

    # --- Item 4: calibrate using REAL ATTACK validation scores only. ---
    calib_scores = clf.predict_proba(real_calib_attack[feature_cols])[:, 1].astype(np.float64)

    # --- Item 5: AUROC/AUPRC on real ATTACK (neg) vs. g's syn attack (pos)
    # ONLY -- no real benign in this computation. ---
    test_real_attack_scores = clf.predict_proba(real_test_attack[feature_cols])[:, 1].astype(np.float64)
    test_syn_scores = clf.predict_proba(held_out_syn[feature_cols])[:, 1].astype(np.float64)
    y_auc = np.array([0] * len(test_real_attack_scores) + [1] * len(test_syn_scores))
    p_auc = np.concatenate([test_real_attack_scores, test_syn_scores])
    auroc = float(roc_auc_score(y_auc, p_auc)) if len(set(y_auc)) > 1 else float("nan")
    auprc = float(average_precision_score(y_auc, p_auc)) if len(set(y_auc)) > 1 else float("nan")

    # --- Item 6: real-benign rejection rate, kept separate. ---
    test_real_benign_scores = (clf.predict_proba(real_test_benign[feature_cols])[:, 1].astype(np.float64)
                                if len(real_test_benign) else np.array([], dtype=np.float64))

    thresholds, catch_rate, obs_fpr_real_attack, benign_rejection = {}, {}, {}, {}
    achieved_calib_fpr = {}
    for target in TARGET_FPRS:
        thr = _threshold_for_target_fpr(calib_scores, target)
        thresholds[target] = thr
        # Computed from the SAME calib_scores array the threshold was chosen
        # from (not a fresh predict_proba call) -- guarantees <= target by
        # construction, immune to any floating-point non-determinism between
        # separate inference calls on the same model/data.
        achieved_calib_fpr[target] = float((calib_scores >= thr).mean())
        catch_rate[target] = float((test_syn_scores >= thr).mean())
        obs_fpr_real_attack[target] = float((test_real_attack_scores >= thr).mean())
        benign_rejection[target] = (float((test_real_benign_scores >= thr).mean())
                                     if len(test_real_benign_scores) else float("nan"))

    return LogoCellResult(
        dataset=dataset_name, held_out_generator=held_out_generator, variant=variant,
        n_train_real_attack=len(real_train_use), n_train_syn_attack=n_syn_train,
        n_train_syn_per_generator=per_gen_counts,
        n_calib_real_attack=len(real_calib_attack),
        n_test_real_attack=len(real_test_attack), n_test_real_benign=len(real_test_benign),
        n_test_syn_attack=len(held_out_syn),
        auroc=auroc, auprc=auprc,
        thresholds=thresholds, catch_rate=catch_rate,
        observed_fpr_real_attack=obs_fpr_real_attack,
        real_benign_rejection_rate=benign_rejection,
        low_support=len(held_out_syn) < low_support_threshold,
        note=(f"LOW SUPPORT: only {len(held_out_syn)} {variant} rows (<{low_support_threshold})"
              if len(held_out_syn) < low_support_threshold else None),
        clf=clf, threshold_1pct=thresholds.get(0.01),
        achieved_calib_fpr=achieved_calib_fpr,
    )


def run_full_logo(
    dataset_name: str,
    real_train_attack: pd.DataFrame,
    real_calib_attack: pd.DataFrame,
    real_test_attack: pd.DataFrame,
    real_test_benign: pd.DataFrame,
    syn_by_generator: dict,  # gen_name -> {"raw": df|None, "constraint_valid": df|None}
    feature_cols: list[str],
) -> list[LogoCellResult]:
    results = []
    generators = list(syn_by_generator.keys())
    for variant in ["raw", "constraint_valid"]:
        for held_out in generators:
            others = {g: syn_by_generator[g][variant] for g in generators
                      if g != held_out and syn_by_generator[g].get(variant) is not None
                      and len(syn_by_generator[g][variant]) > 0}
            held_out_syn = syn_by_generator[held_out].get(variant)
            if not others:
                results.append(LogoCellResult(
                    dataset=dataset_name, held_out_generator=held_out, variant=variant,
                    n_train_real_attack=len(real_train_attack), n_train_syn_attack=0, n_train_syn_per_generator={},
                    n_calib_real_attack=len(real_calib_attack),
                    n_test_real_attack=len(real_test_attack), n_test_real_benign=len(real_test_benign),
                    n_test_syn_attack=0, auroc=float("nan"), auprc=float("nan"),
                    low_support=True, note="no other-generator pool available",
                ))
                continue
            res = run_logo_cell(
                dataset_name, held_out, variant,
                real_train_attack, real_calib_attack, real_test_attack, real_test_benign,
                others, held_out_syn, feature_cols,
            )
            results.append(res)
    return results


def results_to_csv(results: list[LogoCellResult], out_path):
    rows = []
    for r in results:
        rows.extend(r.to_flat_rows())
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path
