"""
11_attack_vs_attack_reconcile.py (APA)
-------------------------------------------
APA counterpart to BCCC's 10_attack_vs_attack_reconcile.py -- identical
methodology. Detector recall reused from apa_authoritative_table.csv
(unaffected by the provenance redesign).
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
EVAL_DIR = PILOT_ROOT / "eval"

sys.path.insert(0, str(PILOT_ROOT.parent.parent / "pilot_shared"))
from provenance_logo import run_logo_cell, run_full_logo, results_to_csv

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
    "CTGAN": "synthetic_apa_ctgan_devfit_attack", "TabDDPM": "synthetic_apa_tabddpm_devfit_attack",
    "TabDiff": "synthetic_apa_tabdiff_devfit_attack", "TabSyn": "synthetic_apa_tabsyn_devfit_attack",
    "TabbyFlow": "synthetic_apa_tabbyflow_devfit_attack",
}
VARIANT_SUFFIX = {"raw": "_raw_labeled.csv", "constraint_valid": "_constraint_valid.csv"}


def load_syn():
    out = {}
    for g, d in GEN_DIRS.items():
        out[g] = {}
        for variant, suffix in VARIANT_SUFFIX.items():
            path = d / f"{FNAME_STEM[g]}{suffix}"
            out[g][variant] = pd.read_csv(path) if path.exists() else None
    return out


def main():
    dev_train = pd.read_csv(SPLITS_DIR / "APA_dev_train.csv")
    dev_val = pd.read_csv(SPLITS_DIR / "APA_dev_val.csv")
    test = pd.read_csv(SPLITS_DIR / "APA_test.csv")

    real_train_attack = dev_train[dev_train[LABEL_COL] != BENIGN].reset_index(drop=True)
    real_calib_attack = dev_val[dev_val[LABEL_COL] != BENIGN].reset_index(drop=True)
    real_test_attack = test[test[LABEL_COL] != BENIGN].reset_index(drop=True)
    real_test_benign = test[test[LABEL_COL] == BENIGN].reset_index(drop=True)
    print(f"real_train_attack={len(real_train_attack):,} real_calib_attack={len(real_calib_attack):,} "
          f"real_test_attack={len(real_test_attack):,} real_test_benign={len(real_test_benign):,}")

    syn_by_generator = load_syn()

    print("\n=== ITEM 8 sanity check: single dry run (held_out=CTGAN, constraint_valid) ===")
    others = {g: syn_by_generator[g]["constraint_valid"] for g in GEN_DIRS if g != "CTGAN"}
    dry = run_logo_cell(
        "APA", "CTGAN", "constraint_valid",
        real_train_attack, real_calib_attack, real_test_attack, real_test_benign,
        others, syn_by_generator["CTGAN"]["constraint_valid"], FEATURE_COLS,
    )
    # Reuse the exact calibration-score-derived FPR the function itself
    # computed (see BCCC script comment for why re-inferring is unsafe).
    achieved_calib_fpr = dry.achieved_calib_fpr[0.01]
    print(f"  n_train_real_attack={dry.n_train_real_attack} n_train_syn_attack={dry.n_train_syn_attack} "
          f"per_generator={dry.n_train_syn_per_generator}")
    print(f"  threshold_1pct={dry.threshold_1pct:.6f}")
    print(f"  ACHIEVED CALIBRATION FPR (on real_calib_attack, at threshold_1pct) = {achieved_calib_fpr:.6f} "
          f"(target: 0.0100)")
    print(f"  catch_rate@1%={dry.catch_rate[0.01]:.4f} obs_fpr_real_attack@1%={dry.observed_fpr_real_attack[0.01]:.6f} "
          f"real_benign_rejection@1%={dry.real_benign_rejection_rate[0.01]:.6f}")
    assert achieved_calib_fpr <= 0.01 + 1e-9, "SANITY CHECK FAILED: calibration FPR exceeds 1% budget"
    print("  Sanity check passed. Proceeding to full run.\n")

    print("=== Full LOGO attack-vs-attack provenance analysis (APA) ===")
    results = run_full_logo(
        "APA", real_train_attack, real_calib_attack, real_test_attack, real_test_benign,
        syn_by_generator, FEATURE_COLS,
    )
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    results_to_csv(results, EVAL_DIR / "apa_logo_attack_vs_attack.csv")

    cv_results = {r.held_out_generator: r for r in results if r.variant == "constraint_valid"}
    for g, r in cv_results.items():
        print(f"{g:10s} AUROC={r.auroc:.4f} catch@1%={r.catch_rate[0.01]:.4f} "
              f"obsFPR_real_attack@1%={r.observed_fpr_real_attack[0.01]:.6f} "
              f"benign_rejection@1%={r.real_benign_rejection_rate[0.01]:.6f} "
              f"threshold={r.threshold_1pct:.6f}")

    prior = pd.read_csv(EVAL_DIR / "apa_authoritative_table.csv").set_index("held_out_generator")

    rows = []
    for g in GEN_DIRS:
        r = cv_results[g]
        rows.append({
            "held_out_generator": g,
            "n_valid_attack_flows": r.n_test_syn_attack,
            "provenance_auroc": r.auroc,
            "provenance_auprc": r.auprc,
            "catch_rate_at_1pct_origin_fpr": r.catch_rate[0.01],
            "observed_fpr_real_attack_at_1pct": r.observed_fpr_real_attack[0.01],
            "real_benign_rejection_rate_at_1pct": r.real_benign_rejection_rate[0.01],
            "provenance_threshold_at_1pct": r.threshold_1pct,
            "n_train_real_attack": r.n_train_real_attack,
            "n_train_syn_attack": r.n_train_syn_attack,
            "n_train_syn_per_generator": json.dumps(r.n_train_syn_per_generator),
            "MLP_attack_recall": prior.loc[g, "MLP_attack_recall"],
            "TabTransformer_attack_recall": prior.loc[g, "TabTransformer_attack_recall"],
            "D2Former_attack_recall": prior.loc[g, "D2Former_attack_recall"],
        })
    final_df = pd.DataFrame(rows)
    final_df.to_csv(EVAL_DIR / "apa_authoritative_table_v3.csv", index=False)
    print(f"\nSaved {EVAL_DIR / 'apa_authoritative_table_v3.csv'}")
    print(final_df.to_string(index=False))


if __name__ == "__main__":
    main()
