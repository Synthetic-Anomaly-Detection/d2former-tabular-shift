"""
07_reconcile.py
------------------
Reconciles the BCCC TabSyn discrepancy and produces the single
authoritative BCCC table.

Root cause of the discrepancy (documented, not hidden): the Part D
script (provenance_logo.py::run_logo_cell) splits the pooled other-four-
generators' synthetic data into train/calibration slices by concatenating
all four generators FIRST, then taking ONE permutation over the pooled
total. The separate complementarity-check script (06_complementarity_
check.py) instead permuted EACH of the four generators' data separately
BEFORE concatenating. Same seed (42), same nominal "85/15 held-out slice
of the pooled four-generator synthetic," but mechanically different
partitions -- different rows end up in the XGBoost training set and in
the calibration set, so the two scripts fit DIFFERENT classifiers and
calibrate DIFFERENT thresholds, despite both being labeled "1% FPR."
This is why BCCC/TabSyn's reported catch rate differed so starkly
(99.1% in the Part D run vs. ~42% in the standalone complementarity
script) while every other generator's numbers happened to be close
(TabSyn's provenance filter is the most sensitive to exactly which rows
land in training, per its comparatively weak AUROC).

Fix: this script calls provenance_logo.run_logo_cell ONCE per held-out
generator (the authoritative Part D methodology) and reuses that EXACT
fitted classifier + calibrated threshold for the complementarity check,
so both analyses are guaranteed consistent by construction rather than
by two independently-seeded reimplementations.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PILOT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PILOT_ROOT / "splits"
AUDIT_DIR = PILOT_ROOT / "audit"
GEN_DIR = PILOT_ROOT / "generators"
DET_DIR = PILOT_ROOT / "detectors"
EVAL_DIR = PILOT_ROOT / "eval"

sys.path.insert(0, str(PILOT_ROOT.parent.parent / "pilot_shared"))
sys.path.insert(0, str(PILOT_ROOT / "scripts"))
from provenance_logo import run_logo_cell
from inference_utils import load_and_predict_d2former, load_and_predict_mlp, load_and_predict_tabtransformer

with open(AUDIT_DIR / "FEATURE_COLS.json") as f:
    fc = json.load(f)
FEATURE_COLS, LABEL_COL = fc["feature_cols"], fc["label_col"]
BENIGN = "Benign"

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
DETECTORS = {
    "MLP":            (load_and_predict_mlp, DET_DIR / "MLP" / "output"),
    "TabTransformer": (load_and_predict_tabtransformer, DET_DIR / "TabTransformer" / "output"),
    "D2Former":       (load_and_predict_d2former, DET_DIR / "D2Former" / "output"),
}


def load_valid(g):
    p = GEN_DIRS[g] / f"{FNAME_STEM[g]}_constraint_valid.csv"
    return pd.read_csv(p) if p.exists() else None


def detector_recall(syn_df, predict_fn, model_dir):
    out = predict_fn(model_dir, syn_df, LABEL_COL)
    classes = out["classes"]
    y_pred_str = np.array([classes[i] for i in out["y_pred"]])
    return float((y_pred_str != BENIGN).mean())


def main():
    dev_train = pd.read_csv(SPLITS_DIR / "BCCC_dev_train.csv")
    dev_val = pd.read_csv(SPLITS_DIR / "BCCC_dev_val.csv")
    test = pd.read_csv(SPLITS_DIR / "BCCC_test.csv")
    test_benign = test[test[LABEL_COL] == BENIGN]
    test_attack = test[test[LABEL_COL] != BENIGN]
    print(f"Real test partition (shared across all generators): "
          f"n_benign={len(test_benign):,} n_attack={len(test_attack):,}")

    all_syn = {g: load_valid(g) for g in GEN_DIRS}

    # Precompute D2Former's own predicted probabilities aren't needed --
    # only its class predictions (>= vs Benign) for the complementarity check.
    authoritative_rows = []
    complementarity_rows = []

    for held_out in GEN_DIRS:
        others = {g: s for g, s in all_syn.items() if g != held_out and s is not None}
        held_syn = all_syn[held_out]
        pooled = pd.concat([s[FEATURE_COLS + [LABEL_COL]] for s in others.values()], ignore_index=True)

        # === Item 1: the ONE authoritative provenance result, via the exact
        # Part D methodology (pool-then-split), same as bccc_logo_operating_
        # points.csv used. ===
        result = run_logo_cell(
            "BCCC", held_out, "constraint_valid",
            dev_train, dev_val, test_benign, test_attack,
            pooled, held_syn, FEATURE_COLS,
        )
        clf, thr = result.clf, result.threshold_1pct
        print(f"\n{held_out}: AUROC={result.auroc:.4f} AUPRC={result.auprc:.4f} "
              f"catch@1%FPR={result.catch_rate[0.01]:.4f} "
              f"obs_FPR_real_benign@1%={result.observed_fpr_real_benign[0.01]:.4f} "
              f"obs_FPR_real_attack@1%={result.observed_fpr_real_attack[0.01]:.4f} "
              f"threshold={thr:.6f}")

        # === Item 2: per-detector recall on the SAME held_syn rows ===
        det_recalls = {}
        for det_name, (predict_fn, model_dir) in DETECTORS.items():
            det_recalls[det_name] = detector_recall(held_syn, predict_fn, model_dir)
            print(f"  {det_name}: attack_recall={det_recalls[det_name]:.4f}")

        authoritative_rows.append({
            "held_out_generator": held_out,
            "n_valid_attack_flows": len(held_syn),
            "n_real_benign_test": len(test_benign),
            "n_real_attack_test": len(test_attack),
            "provenance_auroc": result.auroc,
            "provenance_auprc": result.auprc,
            "provenance_catch_rate_at_1pct_fpr": result.catch_rate[0.01],
            "provenance_observed_fpr_real_benign_at_1pct": result.observed_fpr_real_benign[0.01],
            "provenance_observed_fpr_real_attack_at_1pct": result.observed_fpr_real_attack[0.01],
            "provenance_threshold_at_1pct": thr,
            "MLP_attack_recall": det_recalls["MLP"],
            "TabTransformer_attack_recall": det_recalls["TabTransformer"],
            "D2Former_attack_recall": det_recalls["D2Former"],
        })

        # === Item 5: oracle complementarity, using the SAME clf+threshold
        # (not a reimplementation) -- reported strictly as evidence that
        # errors differ, not as a "cascade." ===
        filter_scores = clf.predict_proba(held_syn[FEATURE_COLS])[:, 1]
        filter_catches = filter_scores >= thr
        d2f_out = load_and_predict_d2former(DET_DIR / "D2Former" / "output", held_syn, LABEL_COL)
        d2f_classes = d2f_out["classes"]
        d2f_pred = np.array([d2f_classes[i] for i in d2f_out["y_pred"]])
        detector_catches = d2f_pred != BENIGN

        n = len(held_syn)
        both = int((filter_catches & detector_catches).sum())
        filter_only = int((filter_catches & ~detector_catches).sum())
        detector_only = int((~filter_catches & detector_catches).sum())
        neither = int((~filter_catches & ~detector_catches).sum())
        complementarity_rows.append({
            "held_out_generator": held_out, "n": n,
            "caught_by_both": both, "caught_by_both_pct": both / n,
            "filter_only": filter_only, "filter_only_pct": filter_only / n,
            "detector_only": detector_only, "detector_only_pct": detector_only / n,
            "missed_by_both": neither, "missed_by_both_pct": neither / n,
            "filter_catch_rate": filter_catches.mean(),
            "detector_catch_rate": detector_catches.mean(),
        })
        print(f"  [oracle complementarity, SAME clf as above] both={both/n:.4f} "
              f"filter_only={filter_only/n:.4f} detector_only={detector_only/n:.4f} "
              f"missed_both={neither/n:.4f}")

    auth_df = pd.DataFrame(authoritative_rows)
    auth_df.to_csv(EVAL_DIR / "bccc_authoritative_table.csv", index=False)
    print(f"\nSaved {EVAL_DIR / 'bccc_authoritative_table.csv'}")
    print(auth_df.to_string(index=False))

    comp_df = pd.DataFrame(complementarity_rows)
    comp_df.to_csv(EVAL_DIR / "bccc_complementarity_check_RECONCILED.csv", index=False)
    print(f"\nSaved {EVAL_DIR / 'bccc_complementarity_check_RECONCILED.csv'}")


if __name__ == "__main__":
    main()
