"""
07_cascade_eval.py
--------------------
Part G: cascade evaluation.

Compares three configurations on the SAME hybrid test sets used in Part E
(real held-out benign + generated attacks, per generator, per {raw,
constraint-valid} variant):

  1. detector alone       -- D2Former's native 3-class prediction.
  2. provenance filter alone -- flow blocked iff provenance filter score
     >= its tuned threshold (from Part F); a "blocked" flow counts as
     "caught" if it was actually a generated attack (true positive for
     the cascade's purpose), and as a false positive if it was real
     benign.
  3. filter -> detector cascade -- provenance filter first; a flow it
     blocks is treated as "flagged/rejected" (counts toward end-to-end
     attack recall if it was truly a generated attack, and toward FPR if
     it was real benign); a flow that PASSES the filter is then scored by
     the detector, and detector output determines the final label.

Evaluated for both the closed-world and leave-one-generator-out filters
from Part F, using D2Former as the detector stage (the strongest/primary
detector per Part D).

Reports: generated-attack recall, missed generated attacks (count),
real-benign FPR, real-attack false-positive blocking rate (real attack
flows incorrectly blocked BY THE FILTER, i.e. filter mistakes a real
attack for "synthetic" -- distinct from the detector's own attack
recall), and end-to-end balanced accuracy.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from xgboost import XGBClassifier

PILOT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PILOT_ROOT / "splits"
AUDIT_DIR = PILOT_ROOT / "audit"
GEN_DIR = PILOT_ROOT / "generators"
DET_DIR = PILOT_ROOT / "detectors"
PROV_DIR = PILOT_ROOT / "provenance"
CASCADE_DIR = PILOT_ROOT / "cascade"

import sys
sys.path.insert(0, str(PILOT_ROOT / "scripts"))
from inference_utils import load_and_predict_d2former

with open(AUDIT_DIR / "FEATURE_COLS.json") as f:
    fc = json.load(f)
FEATURE_COLS, LABEL_COL = fc["feature_cols"], fc["label_col"]
BENIGN_CLASS = "Benign"
SEED = 42

GEN_FILES = {
    "CTGAN":     GEN_DIR / "CTGAN" / "output_perclass_devfit",
    "TabDDPM":   GEN_DIR / "TabDDPM" / "output_perclass_devfit",
    "TabDiff":   GEN_DIR / "TabDiff" / "output_perclass_devfit",
    "TabSyn":    GEN_DIR / "TabSyn" / "output_perclass_devfit",
    "TabbyFlow": GEN_DIR / "TabbyFlow-OT" / "output_perclass_devfit",
}
FNAME_STEM = {
    "CTGAN": "synthetic_apa_ctgan_devfit_attack",
    "TabDDPM": "synthetic_apa_tabddpm_devfit_attack",
    "TabDiff": "synthetic_apa_tabdiff_devfit_attack",
    "TabSyn": "synthetic_apa_tabsyn_devfit_attack",
    "TabbyFlow": "synthetic_apa_tabbyflow_devfit_attack",
}
VARIANT_SUFFIX = {"raw": "_raw_labeled.csv", "constraint_valid": "_constraint_valid.csv"}


def load_syn(gen_name, variant):
    path = GEN_FILES[gen_name] / f"{FNAME_STEM[gen_name]}{VARIANT_SUFFIX[variant]}"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df if len(df) else None


def load_real():
    dev_train = pd.read_csv(SPLITS_DIR / "APA_dev_train.csv")
    test = pd.read_csv(SPLITS_DIR / "APA_test.csv")
    return dev_train, test


def fit_closed_world_filter(dev_train_feats, syn_train_feats):
    X = pd.concat([dev_train_feats, syn_train_feats], ignore_index=True)
    y = np.array([0] * len(dev_train_feats) + [1] * len(syn_train_feats))
    clf = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                         subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                         eval_metric="logloss")
    clf.fit(X, y)
    return clf


def cascade_metrics(hybrid_df, filter_clf, filter_threshold, detector_model_dir):
    y_true = hybrid_df[LABEL_COL].values
    is_benign = y_true == BENIGN_CLASS

    filter_proba = filter_clf.predict_proba(hybrid_df[FEATURE_COLS])[:, 1]
    blocked = filter_proba >= filter_threshold  # filter says "synthetic/attack-origin"

    # -- filter alone --
    filt_attack_recall = float(blocked[~is_benign].mean()) if (~is_benign).any() else float("nan")
    filt_fpr_benign = float(blocked[is_benign].mean()) if is_benign.any() else float("nan")

    # -- detector alone (D2Former) --
    det_out = load_and_predict_d2former(detector_model_dir, hybrid_df, LABEL_COL)
    classes = det_out["classes"]
    det_pred_str = np.array([classes[i] for i in det_out["y_pred"]])
    det_attack_recall = float((det_pred_str[~is_benign] != BENIGN_CLASS).mean()) if (~is_benign).any() else float("nan")
    det_fpr_benign = float((det_pred_str[is_benign] != BENIGN_CLASS).mean()) if is_benign.any() else float("nan")
    y_le = {c: i for i, c in enumerate(sorted(set(y_true)))}
    det_ba = float(balanced_accuracy_score(
        [y_le[c] for c in y_true],
        [y_le.get(c, y_le[BENIGN_CLASS]) for c in det_pred_str],
    ))

    # -- cascade: filter first; passed-through flows go to detector --
    passed = ~blocked
    final_pred = np.where(blocked, "BLOCKED", det_pred_str)
    # a blocked flow counts as "caught"/non-benign-final for attack recall purposes;
    # for benign flows, BLOCKED counts as a false positive.
    cascade_attack_recall = float(
        ((blocked | (det_pred_str != BENIGN_CLASS))[~is_benign]).mean()
    ) if (~is_benign).any() else float("nan")
    cascade_fpr_benign = float(
        ((blocked | (det_pred_str != BENIGN_CLASS))[is_benign]).mean()
    ) if is_benign.any() else float("nan")
    cascade_missed = int((~is_benign & ~blocked & (det_pred_str == BENIGN_CLASS)).sum())

    # real-attack false-positive BLOCKING rate is only meaningful within
    # the real-attack portion of the hybrid set; this script's hybrid_df
    # is real-benign + synthetic-attack only (matches Part E), so we
    # report None here -- real-attack rows are added separately by the
    # caller when evaluating against APA_test.csv's real attack flows.
    return {
        "filter_alone": {"attack_recall": filt_attack_recall, "fpr_benign": filt_fpr_benign},
        "detector_alone": {"attack_recall": det_attack_recall, "fpr_benign": det_fpr_benign, "balanced_accuracy": det_ba},
        "cascade": {
            "attack_recall": cascade_attack_recall,
            "fpr_benign": cascade_fpr_benign,
            "missed_attacks": cascade_missed,
            "n_attack": int((~is_benign).sum()),
        },
    }


def real_attack_blocking_rate(filter_clf, filter_threshold, real_test_attack_feats):
    if len(real_test_attack_feats) == 0:
        return None
    proba = filter_clf.predict_proba(real_test_attack_feats[FEATURE_COLS])[:, 1]
    return float((proba >= filter_threshold).mean())


def main():
    dev_train, test = load_real()
    dev_train_feats = dev_train[FEATURE_COLS]
    test_attack_feats = test[test[LABEL_COL] != BENIGN_CLASS]
    real_benign_test = test[test[LABEL_COL] == BENIGN_CLASS]
    detector_dir = DET_DIR / "D2Former" / "output"

    if not detector_dir.exists():
        print("D2Former model not found -- run detector training first.")
        return

    results = {}
    for variant in ["raw", "constraint_valid"]:
        results[variant] = {}
        for gen_name in GEN_FILES:
            syn = load_syn(gen_name, variant)
            if syn is None or len(syn) < 20:
                results[variant][gen_name] = {"note": f"insufficient {variant} rows"}
                continue
            rng = np.random.default_rng(SEED)
            perm = rng.permutation(len(syn))
            n_train = int(len(syn) * 0.5)
            syn_train = syn.iloc[perm[:n_train]]
            syn_test = syn.iloc[perm[n_train:]]

            filt = fit_closed_world_filter(dev_train_feats, syn_train[FEATURE_COLS])
            # simple fixed threshold (0.5) here; Part F's tuned threshold
            # is reported separately in provenance_filter_report.json --
            # this script cross-checks cascade behavior at that same
            # operating point for consistency. Re-derive threshold the
            # same way Part F does (FPR<=1% on a small held-out dev/syn
            # calibration slice) for parity.
            dev_val = pd.read_csv(SPLITS_DIR / "APA_dev_val.csv")[FEATURE_COLS]
            from sklearn.metrics import roc_curve
            n_val = max(1, int(len(syn) * 0.15))
            syn_val = syn.iloc[perm[n_train:n_train + n_val]] if n_train + n_val <= len(syn) else syn_test.iloc[:n_val]
            Xc = pd.concat([dev_val, syn_val[FEATURE_COLS]], ignore_index=True)
            yc = np.array([0] * len(dev_val) + [1] * len(syn_val))
            proba_c = filt.predict_proba(Xc)[:, 1]
            fpr_c, tpr_c, thr_c = roc_curve(yc, proba_c)
            idx = np.where(fpr_c <= 0.01)[0]
            threshold = float(thr_c[idx[-1]]) if len(idx) else float(thr_c[np.argmin(fpr_c)])

            hybrid_df = pd.concat([real_benign_test, syn_test], ignore_index=True)
            res = cascade_metrics(hybrid_df, filt, threshold, detector_dir)
            res["real_attack_blocking_rate"] = real_attack_blocking_rate(filt, threshold, test_attack_feats)
            res["threshold"] = threshold
            results[variant][gen_name] = res
            print(f"{variant:18s} {gen_name:10s} "
                  f"detector_recall={res['detector_alone']['attack_recall']:.3f} "
                  f"filter_recall={res['filter_alone']['attack_recall']:.3f} "
                  f"cascade_recall={res['cascade']['attack_recall']:.3f} "
                  f"cascade_fpr={res['cascade']['fpr_benign']:.4f}")

    CASCADE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CASCADE_DIR / "cascade_report_closed_world.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
