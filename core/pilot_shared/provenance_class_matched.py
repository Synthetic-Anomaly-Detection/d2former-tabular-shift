"""
provenance_class_matched.py
------------------------------
Class-matched leave-one-generator-out provenance methodology (Protocol 3
in the audit terminology). NEW module -- does NOT modify provenance_logo.py
(which the attack-only Protocol 2 / v3 results depend on) or any of the
class-confounded Protocol 1 scripts.

Design, per spec:

For each held-out generator g:
  1. Origin-negative = real dev_train flows, ALL native traffic classes
     preserved (not collapsed to binary real/generated with class
     discarded).
  2. Origin-positive = constraint-valid generated flows from the OTHER
     FOUR generators, each of which was fit ONCE as a class-conditional
     model on the complete real dev partition (so a generator's benign
     and attack outputs come from the same fitted model, not separately
     fit sub-models).
  3. g excluded entirely from training, calibration, preprocessing, and
     threshold/model selection.
  4. Within EACH native traffic class independently: real and generated
     counts are balanced (equal N), and each of the 4 contributing
     generators is capped at (class_target_n // 4) so no generator
     dominates that class. This is done PER CLASS, not once globally --
     e.g. Benign and Attack are each separately balanced/capped, so the
     classifier cannot infer origin from the real-vs-generated class
     *proportions* the way a global-only balance could still allow.
  5. XGBoost provenance classifier: predicts real (0) vs. generated (1),
     trained on the traffic-class-balanced, per-class-capped pool
     described above (traffic class itself is NOT given to the
     classifier as a feature -- only the same feature_cols used
     throughout the pilot).

THRESHOLD: applied to the complete real dev_val partition (all native
classes together, not per-class) -- lowest threshold such that overall
real-validation FPR <= target (1% primary). Tie-safe ascending-unique-
value search identical in logic to provenance_logo.py's (deliberately
NOT imported from there, to keep this module fully independent per the
user's "keep every existing script and output unchanged" instruction --
duplicated intentionally, verified independently in
test_class_matched.py).

TESTING: on g's full constraint-valid output (all native classes) plus
the untouched real test partition (all native classes). Metrics broken
out overall and per native class throughout.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier

TARGET_FPRS = (0.001, 0.01, 0.05)
SEED = 42


def threshold_for_target_fpr(scores_neg: np.ndarray, target_fpr: float) -> float:
    """Lowest threshold s.t. mean(scores_neg >= threshold) <= target_fpr.
    Tie-safe: walks sorted UNIQUE values ascending, first value whose own
    tied-block-inclusive FPR satisfies the budget. Independent
    reimplementation of provenance_logo.py's identically-specified
    function (not imported, per the "keep existing scripts unchanged"
    constraint) -- cross-checked in test_class_matched.py against the
    same hand-computed cases used there."""
    scores_neg = np.asarray(scores_neg, dtype=np.float64)
    if len(scores_neg) == 0:
        return float("inf")
    sorted_unique_asc = np.sort(np.unique(scores_neg))
    for v in sorted_unique_asc:
        if float((scores_neg >= v).mean()) <= target_fpr:
            return float(v)
    return float(sorted_unique_asc[-1]) + 1e-9


def balanced_capped_pool_per_class(
    real_df: pd.DataFrame,
    syn_by_generator: dict,          # gen_name -> df (already excludes held-out g), all native classes present
    label_col: str,
    feature_cols: list[str],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Per native traffic class independently: balance real vs. pooled-
    generated counts, capping each contributing generator's share within
    that class at (class_target_n // n_generators). Returns
    (real_used_df, syn_used_df, count_audit) where count_audit maps
    {native_class: {"real": n, generator: n, ...}}."""
    classes = sorted(real_df[label_col].unique())
    gens = list(syn_by_generator.keys())
    real_parts, syn_parts = [], {}
    count_audit = {}

    for cls in classes:
        real_cls = real_df[real_df[label_col] == cls]
        per_gen_cls = {g: syn_by_generator[g][syn_by_generator[g][label_col] == cls] for g in gens}

        class_target_n = len(real_cls)
        per_gen_cap = max(1, class_target_n // max(1, len(gens)))
        syn_cls_parts, cls_counts = [], {}
        for g in gens:
            df_g = per_gen_cls[g][feature_cols]
            n = min(len(df_g), per_gen_cap)
            cls_counts[g] = n
            if n > 0:
                idx = rng.choice(len(df_g), n, replace=False)
                syn_cls_parts.append(df_g.iloc[idx])
        syn_cls = (pd.concat(syn_cls_parts, ignore_index=True) if syn_cls_parts
                   else pd.DataFrame(columns=feature_cols))

        # balance real side down to match the achieved synthetic pool for this class
        n_syn_cls = len(syn_cls)
        if n_syn_cls < len(real_cls):
            idx = rng.choice(len(real_cls), n_syn_cls, replace=False)
            real_cls_used = real_cls.iloc[idx]
        else:
            real_cls_used = real_cls
        cls_counts["real"] = len(real_cls_used)

        real_parts.append(real_cls_used[feature_cols])
        syn_parts[cls] = syn_cls
        count_audit[str(cls)] = cls_counts

    real_used = pd.concat(real_parts, ignore_index=True) if real_parts else pd.DataFrame(columns=feature_cols)
    syn_used = pd.concat(list(syn_parts.values()), ignore_index=True) if syn_parts else pd.DataFrame(columns=feature_cols)
    return real_used, syn_used, count_audit


@dataclass
class ClassMatchedResult:
    dataset: str
    held_out_generator: str
    training_count_audit: dict                 # {native_class: {"real": n, gen1: n, ...}}
    n_train_real: int
    n_train_syn: int
    threshold: float
    achieved_calib_fpr_overall: float
    achieved_calib_fpr_per_class: dict
    n_calib_unique_scores: int
    calib_discreteness_note: Optional[str]
    auroc_overall: float
    auroc_macro_per_class: float
    auroc_per_class: dict
    recall_overall: float
    recall_per_class: dict
    real_rejection_overall: float
    real_rejection_per_class: dict
    n_test_syn_per_class: dict
    n_test_real_per_class: dict
    clf: object = None


def run_class_matched_cell(
    dataset_name: str,
    held_out_generator: str,
    real_dev_train: pd.DataFrame,
    real_dev_val: pd.DataFrame,
    real_test: pd.DataFrame,
    held_out_syn_valid: pd.DataFrame,        # g's constraint-valid output, all native classes
    other_syn_valid_by_generator: dict,       # gen_name -> df (already excludes g), all native classes
    feature_cols: list[str],
    label_col: str,
    target_fpr: float = 0.01,
) -> ClassMatchedResult:
    rng = np.random.default_rng(SEED)

    real_used, syn_used, count_audit = balanced_capped_pool_per_class(
        real_dev_train, other_syn_valid_by_generator, label_col, feature_cols, rng
    )

    X_train = pd.concat([real_used, syn_used], ignore_index=True)
    y_train = np.array([0] * len(real_used) + [1] * len(syn_used))
    clf = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                         subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                         eval_metric="logloss")
    clf.fit(X_train, y_train)

    # --- Threshold calibration on the COMPLETE real dev_val (all classes together) ---
    calib_scores = clf.predict_proba(real_dev_val[feature_cols])[:, 1].astype(np.float64)
    threshold = threshold_for_target_fpr(calib_scores, target_fpr)
    achieved_overall = float((calib_scores >= threshold).mean())
    n_unique_calib = int(len(np.unique(calib_scores)))
    discreteness_note = None
    if achieved_overall < target_fpr * 0.5:
        discreteness_note = (f"Achieved calibration FPR ({achieved_overall:.6f}) is well below the "
                              f"target ({target_fpr}) -- likely discrete-score undershoot given "
                              f"{n_unique_calib} unique calibration scores, not a methodology error.")

    achieved_per_class = {}
    for cls in sorted(real_dev_val[label_col].unique()):
        mask = (real_dev_val[label_col] == cls).values
        s = clf.predict_proba(real_dev_val.loc[mask, feature_cols])[:, 1].astype(np.float64)
        achieved_per_class[str(cls)] = float((s >= threshold).mean()) if len(s) else float("nan")

    # --- Test: g's full constraint-valid output (all classes) + real test (all classes) ---
    test_syn_scores = clf.predict_proba(held_out_syn_valid[feature_cols])[:, 1].astype(np.float64)
    test_real_scores = clf.predict_proba(real_test[feature_cols])[:, 1].astype(np.float64)

    y_auc = np.array([0] * len(test_real_scores) + [1] * len(test_syn_scores))
    p_auc = np.concatenate([test_real_scores, test_syn_scores])
    auroc_overall = float(roc_auc_score(y_auc, p_auc)) if len(set(y_auc)) > 1 else float("nan")

    classes = sorted(set(real_test[label_col].unique()) | set(held_out_syn_valid[label_col].unique()))
    auroc_per_class = {}
    for cls in classes:
        real_mask = (real_test[label_col] == cls).values
        syn_mask = (held_out_syn_valid[label_col] == cls).values
        if real_mask.sum() == 0 or syn_mask.sum() == 0:
            auroc_per_class[str(cls)] = float("nan")
            continue
        yy = np.array([0] * int(real_mask.sum()) + [1] * int(syn_mask.sum()))
        pp = np.concatenate([test_real_scores[real_mask], test_syn_scores[syn_mask]])
        auroc_per_class[str(cls)] = float(roc_auc_score(yy, pp)) if len(set(yy)) > 1 else float("nan")
    valid_aurocs = [v for v in auroc_per_class.values() if not np.isnan(v)]
    auroc_macro = float(np.mean(valid_aurocs)) if valid_aurocs else float("nan")

    recall_overall = float((test_syn_scores >= threshold).mean())
    recall_per_class, n_test_syn_per_class = {}, {}
    for cls in classes:
        mask = (held_out_syn_valid[label_col] == cls).values
        n_test_syn_per_class[str(cls)] = int(mask.sum())
        recall_per_class[str(cls)] = (float((test_syn_scores[mask] >= threshold).mean())
                                       if mask.sum() else float("nan"))

    rejection_overall = float((test_real_scores >= threshold).mean())
    rejection_per_class, n_test_real_per_class = {}, {}
    for cls in sorted(real_test[label_col].unique()):
        mask = (real_test[label_col] == cls).values
        n_test_real_per_class[str(cls)] = int(mask.sum())
        rejection_per_class[str(cls)] = (float((test_real_scores[mask] >= threshold).mean())
                                          if mask.sum() else float("nan"))

    return ClassMatchedResult(
        dataset=dataset_name, held_out_generator=held_out_generator,
        training_count_audit=count_audit,
        n_train_real=len(real_used), n_train_syn=len(syn_used),
        threshold=threshold,
        achieved_calib_fpr_overall=achieved_overall,
        achieved_calib_fpr_per_class=achieved_per_class,
        n_calib_unique_scores=n_unique_calib,
        calib_discreteness_note=discreteness_note,
        auroc_overall=auroc_overall, auroc_macro_per_class=auroc_macro,
        auroc_per_class=auroc_per_class,
        recall_overall=recall_overall, recall_per_class=recall_per_class,
        real_rejection_overall=rejection_overall, real_rejection_per_class=rejection_per_class,
        n_test_syn_per_class=n_test_syn_per_class, n_test_real_per_class=n_test_real_per_class,
        clf=clf,
    )
