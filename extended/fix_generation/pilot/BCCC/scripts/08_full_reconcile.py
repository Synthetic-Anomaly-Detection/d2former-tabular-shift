"""
08_full_reconcile.py (BCCC)
------------------------------
Final reconciled BCCC analysis, addressing all corrections requested:

1. This experiment is attack-only (see provenance_logo.py module docstring);
   never described as testing generated benign flows.
2. The row-level union of provenance + detector predictions is an
   IMPLEMENTABLE OR-RULE (block if either system flags the flow), not an
   oracle -- computed via provenance_logo.py's built-in or_rule_* fields.
3. The OR-rule is evaluated on held-out real benign flows (not just
   synthetic attack coverage), using the SAME fitted models and the SAME
   fixed 1%-FPR threshold as the individual systems -- no joint
   recalibration.
4. Threshold calibration now uses ONLY the benign-labeled subset of
   dev_val (see provenance_logo.py fix) so observed FPR matches the
   nominal target.
5. Detector predictions (MLP, TabTransformer, D2Former) are computed ONCE
   per fixed row-set (real_test_benign, real_test_attack, and each
   generator's constraint-valid synthetic set) and reused across all 5
   held-out-generator LOGO iterations -- these predictions do not depend
   on which generator is held out, so recomputing them per iteration
   (the previous scripts' approach) was pure waste.

Produces:
  eval/bccc_authoritative_table.csv   (overwrites the earlier version,
      same columns, now with corrected FPR calibration)
  eval/bccc_or_rule_results.csv       (item 3: OR-rule FPR/recall/BA per
      held-out generator)
  eval/bccc_logo_operating_points_CORRECTED.csv (full 3-threshold table,
      corrected calibration)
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
from provenance_logo import run_full_logo, results_to_csv
from inference_utils import load_and_predict_mlp, load_and_predict_tabtransformer, load_and_predict_d2former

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
VARIANT_SUFFIX = {"raw": "_raw_labeled.csv", "constraint_valid": "_constraint_valid.csv"}
DETECTORS = {
    "MLP":            (load_and_predict_mlp, DET_DIR / "MLP" / "output"),
    "TabTransformer": (load_and_predict_tabtransformer, DET_DIR / "TabTransformer" / "output"),
    "D2Former":       (load_and_predict_d2former, DET_DIR / "D2Former" / "output"),
}


def nonbenign_predictions(df, predict_fn, model_dir):
    out = predict_fn(model_dir, df, LABEL_COL)
    classes = out["classes"]
    y_pred_str = np.array([classes[i] for i in out["y_pred"]])
    return y_pred_str != BENIGN


def load_syn():
    out = {}
    for g, d in GEN_DIRS.items():
        out[g] = {}
        for variant, suffix in VARIANT_SUFFIX.items():
            path = d / f"{FNAME_STEM[g]}{suffix}"
            out[g][variant] = pd.read_csv(path) if path.exists() else None
    return out


def main():
    dev_train = pd.read_csv(SPLITS_DIR / "BCCC_dev_train.csv")
    dev_val = pd.read_csv(SPLITS_DIR / "BCCC_dev_val.csv")
    test = pd.read_csv(SPLITS_DIR / "BCCC_test.csv")
    test_benign = test[test[LABEL_COL] == BENIGN].reset_index(drop=True)
    test_attack = test[test[LABEL_COL] != BENIGN].reset_index(drop=True)
    print(f"dev_val benign={int((dev_val[LABEL_COL]==BENIGN).sum()):,} "
          f"dev_val non-benign={int((dev_val[LABEL_COL]!=BENIGN).sum()):,}")
    print(f"test_benign={len(test_benign):,} test_attack={len(test_attack):,}")

    syn_by_generator = load_syn()

    # --- Precompute D2Former non-benign predictions ONCE (not per held-out
    # generator -- these don't depend on the LOGO provenance classifier at
    # all, so recomputing them 5x was wasted GPU/CPU time). ---
    print("Computing D2Former predictions once on fixed row-sets ...")
    d2f_dir = DET_DIR / "D2Former" / "output"
    det_nonbenign_test_benign = nonbenign_predictions(test_benign, load_and_predict_d2former, d2f_dir)
    det_nonbenign_test_attack = nonbenign_predictions(test_attack, load_and_predict_d2former, d2f_dir)
    det_nonbenign_syn = {}
    all_detector_recalls = {name: {} for name in DETECTORS}
    for g in GEN_DIRS:
        det_nonbenign_syn[g] = {}
        for variant in ["raw", "constraint_valid"]:
            df = syn_by_generator[g][variant]
            if df is None:
                det_nonbenign_syn[g][variant] = None
                continue
            det_nonbenign_syn[g][variant] = nonbenign_predictions(df, load_and_predict_d2former, d2f_dir)
            if variant == "constraint_valid":
                for det_name, (predict_fn, model_dir) in DETECTORS.items():
                    if det_name == "D2Former":
                        rec = float(det_nonbenign_syn[g][variant].mean())
                    else:
                        rec = float(nonbenign_predictions(df, predict_fn, model_dir).mean())
                    all_detector_recalls[det_name][g] = rec
                    print(f"  {det_name} / {g}: attack_recall={rec:.4f}")

    print(f"D2Former FPR on real test_benign: {det_nonbenign_test_benign.mean():.4f}")
    print(f"D2Former recall on real test_attack: {det_nonbenign_test_attack.mean():.4f}")

    print("\n=== Corrected LOGO provenance analysis + OR-rule ===")
    results = run_full_logo(
        "BCCC", dev_train, dev_val, test_benign, test_attack, syn_by_generator, FEATURE_COLS,
        label_col=LABEL_COL, benign_label=BENIGN,
        detector_nonbenign_test_benign=det_nonbenign_test_benign,
        detector_nonbenign_test_attack=det_nonbenign_test_attack,
        detector_nonbenign_syn_by_generator=det_nonbenign_syn,
    )
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    results_to_csv(results, EVAL_DIR / "bccc_logo_operating_points_CORRECTED.csv")

    cv_results = {r.held_out_generator: r for r in results if r.variant == "constraint_valid"}
    for g, r in cv_results.items():
        print(f"{g:10s} AUROC={r.auroc:.4f} catch@1%={r.catch_rate[0.01]:.4f} "
              f"obsFPR_benign@1%={r.observed_fpr_real_benign[0.01]:.6f} "
              f"(nominal target: 0.0100)  OR_fpr_benign={r.or_rule_fpr_real_benign:.6f} "
              f"OR_recall_syn={r.or_rule_recall_syn_attack:.4f} OR_BA={r.or_rule_balanced_accuracy:.4f}")

    auth_rows, or_rows = [], []
    for g in GEN_DIRS:
        r = cv_results[g]
        auth_rows.append({
            "held_out_generator": g,
            "n_valid_attack_flows": r.n_test_syn_attack,
            "n_real_benign_test": r.n_test_real_benign,
            "n_real_attack_test": r.n_test_real_attack,
            "provenance_auroc": r.auroc,
            "provenance_auprc": r.auprc,
            "provenance_catch_rate_at_1pct_fpr": r.catch_rate[0.01],
            "provenance_observed_fpr_real_benign_at_1pct": r.observed_fpr_real_benign[0.01],
            "provenance_observed_fpr_real_attack_at_1pct": r.observed_fpr_real_attack[0.01],
            "provenance_threshold_at_1pct": r.threshold_1pct,
            "MLP_attack_recall": all_detector_recalls["MLP"][g],
            "TabTransformer_attack_recall": all_detector_recalls["TabTransformer"][g],
            "D2Former_attack_recall": all_detector_recalls["D2Former"][g],
        })
        or_rows.append({
            "held_out_generator": g,
            "or_rule_fpr_real_benign": r.or_rule_fpr_real_benign,
            "or_rule_fpr_real_attack": r.or_rule_fpr_real_attack,
            "or_rule_recall_syn_attack": r.or_rule_recall_syn_attack,
            "or_rule_balanced_accuracy": r.or_rule_balanced_accuracy,
            "provenance_only_fpr_real_benign": r.observed_fpr_real_benign[0.01],
            "detector_only_fpr_real_benign": float(det_nonbenign_test_benign.mean()),
            "provenance_only_recall_syn_attack": r.catch_rate[0.01],
            "detector_only_recall_syn_attack": all_detector_recalls["D2Former"][g],
        })

    auth_df = pd.DataFrame(auth_rows)
    auth_df.to_csv(EVAL_DIR / "bccc_authoritative_table.csv", index=False)
    print(f"\nSaved {EVAL_DIR / 'bccc_authoritative_table.csv'}")
    print(auth_df.to_string(index=False))

    or_df = pd.DataFrame(or_rows)
    or_df.to_csv(EVAL_DIR / "bccc_or_rule_results.csv", index=False)
    print(f"\nSaved {EVAL_DIR / 'bccc_or_rule_results.csv'}")
    print(or_df.to_string(index=False))


if __name__ == "__main__":
    main()
