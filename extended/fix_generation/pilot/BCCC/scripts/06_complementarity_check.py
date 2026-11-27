"""
06_complementarity_check.py
------------------------------
Checks whether the provenance filter (Part D) and D2Former (Part E) make
COMPLEMENTARY errors on BCCC -- i.e. whether the attack rows the filter
misses (at its 1%-FPR threshold) are substantially DIFFERENT from the
rows D2Former misses. This is the explicit precondition the user set for
even considering a cascade: aggregate catch-rate/recall numbers alone
cannot establish this (two systems missing the same 10% of rows gives
zero complementary value; missing disjoint 10%s gives a lot), so this
computes row-level agreement on the exact same held-out-generator
constraint-valid attack sets used throughout Parts D/E.

For each held-out generator g: refit the LOGO provenance classifier
(same methodology as provenance_logo.py -- train on real dev_train +
pooled synthetic from the OTHER four generators, threshold calibrated on
real dev_val + a held-out slice of that pool), score g's constraint-valid
attack rows, and get D2Former's row-level predictions on the same rows.
Cross-tabulate: caught by both / filter-only / detector-only / missed by
both.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_curve

PILOT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PILOT_ROOT / "splits"
AUDIT_DIR = PILOT_ROOT / "audit"
GEN_DIR = PILOT_ROOT / "generators"
DET_DIR = PILOT_ROOT / "detectors"
EVAL_DIR = PILOT_ROOT / "eval"

sys.path.insert(0, str(PILOT_ROOT / "scripts"))
from inference_utils import load_and_predict_d2former

with open(AUDIT_DIR / "FEATURE_COLS.json") as f:
    fc = json.load(f)
FEATURE_COLS, LABEL_COL = fc["feature_cols"], fc["label_col"]
BENIGN = "Benign"
SEED = 42

GEN_DIRS = {
    "CTGAN":     GEN_DIR / "CTGAN" / "output_perclass_devfit",
    "TabDDPM":   GEN_DIR / "TabDDPM" / "output_perclass_devfit",
    "TabDiff":   GEN_DIR / "TabDiff" / "output_perclass_devfit",
    "TabSyn":    GEN_DIR / "TabSyn" / "output_perclass_devfit",
    "TabbyFlow": GEN_DIR / "TabbyFlow-OT" / "output_perclass_devfit",
}
FNAME_STEM = {
    "CTGAN": "synthetic_bccc_ctgan_devfit_attack", "TabDDPM": "synthetic_bccc_tabddpm_devfit_attack",
    "TabDiff": "synthetic_bccc_tabdiff_devfit_attack", "TabSyn": "synthetic_bccc_tabsyn_devfit_attack",
    "TabbyFlow": "synthetic_bccc_tabbyflow_devfit_attack",
}


def load_valid(g):
    p = GEN_DIRS[g] / f"{FNAME_STEM[g]}_constraint_valid.csv"
    return pd.read_csv(p) if p.exists() else None


def main():
    dev_train = pd.read_csv(SPLITS_DIR / "BCCC_dev_train.csv")
    dev_val = pd.read_csv(SPLITS_DIR / "BCCC_dev_val.csv")
    d2former_dir = DET_DIR / "D2Former" / "output"

    all_syn = {g: load_valid(g) for g in GEN_DIRS}
    rows = []

    for held_out in GEN_DIRS:
        others = {g: s for g, s in all_syn.items() if g != held_out and s is not None}
        held_syn = all_syn[held_out]
        if held_syn is None or not others:
            continue

        rng = np.random.default_rng(SEED)
        train_parts, val_parts = [], []
        for g, s in others.items():
            perm = rng.permutation(len(s))
            n_val = max(1, int(len(s) * 0.15))
            val_parts.append(s.iloc[perm[:n_val]])
            train_parts.append(s.iloc[perm[n_val:]])
        syn_train = pd.concat(train_parts, ignore_index=True)
        syn_val = pd.concat(val_parts, ignore_index=True)

        X_train = pd.concat([dev_train[FEATURE_COLS], syn_train[FEATURE_COLS]], ignore_index=True)
        y_train = np.array([0] * len(dev_train) + [1] * len(syn_train))
        clf = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                             subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                             eval_metric="logloss")
        clf.fit(X_train, y_train)

        calib_real = dev_val[FEATURE_COLS]
        calib_syn = syn_val[FEATURE_COLS]
        calib_scores = clf.predict_proba(pd.concat([calib_real, calib_syn], ignore_index=True))[:, 1]
        calib_y = np.array([0] * len(calib_real) + [1] * len(calib_syn))
        fpr, tpr, thr = roc_curve(calib_y, calib_scores)
        idx = np.where(fpr <= 0.01)[0]
        threshold = thr[idx[-1]] if len(idx) else thr[np.argmin(fpr)]

        filter_scores = clf.predict_proba(held_syn[FEATURE_COLS])[:, 1]
        filter_catches = filter_scores >= threshold

        det_out = load_and_predict_d2former(d2former_dir, held_syn, LABEL_COL)
        classes = det_out["classes"]
        y_pred_str = np.array([classes[i] for i in det_out["y_pred"]])
        detector_catches = y_pred_str != BENIGN

        both = int((filter_catches & detector_catches).sum())
        filter_only = int((filter_catches & ~detector_catches).sum())
        detector_only = int((~filter_catches & detector_catches).sum())
        neither = int((~filter_catches & ~detector_catches).sum())
        n = len(held_syn)

        row = {
            "held_out_generator": held_out, "n": n,
            "caught_by_both": both, "caught_by_both_pct": both / n,
            "filter_only": filter_only, "filter_only_pct": filter_only / n,
            "detector_only": detector_only, "detector_only_pct": detector_only / n,
            "missed_by_both": neither, "missed_by_both_pct": neither / n,
            "filter_catch_rate": filter_catches.mean(),
            "detector_catch_rate": detector_catches.mean(),
        }
        rows.append(row)
        print(f"{held_out:10s} n={n:6d}  both={both:5d} ({both/n:.4f})  "
              f"filter_only={filter_only:5d} ({filter_only/n:.4f})  "
              f"detector_only={detector_only:5d} ({detector_only/n:.4f})  "
              f"missed_both={neither:5d} ({neither/n:.4f})")

    df = pd.DataFrame(rows)
    out_path = EVAL_DIR / "bccc_complementarity_check.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
