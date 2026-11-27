"""
08_apa_logo_corrected.py
---------------------------
Re-runs APA's leave-one-generator-out provenance analysis with the
corrected dev-only threshold-calibration methodology (see
core/pilot_shared/provenance_logo.py), reusing the ALREADY-TRAINED
detectors and ALREADY-GENERATED synthetic attacks from the completed
APA pilot (Parts A-D) -- no retraining, no regeneration.

Produces:
  eval/apa_logo_operating_points.csv   -- Part G.1
  eval/apa_detector_recall_on_logo_sets.json -- MLP/TabTransformer/D2Former
      generated-attack recall on EXACTLY the held-out-generator attack
      sets used as the LOGO test set above (same rows, both raw and
      constraint-valid variants).
  eval/apa_comparison_table.csv -- per held-out generator: provenance
      catch rate @ 1% benign FPR, MLP/TabTransformer/D2Former attack
      recall, n valid attack samples.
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
from provenance_logo import run_full_logo, results_to_csv, TARGET_FPRS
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
    "CTGAN": "synthetic_apa_ctgan_devfit_attack",
    "TabDDPM": "synthetic_apa_tabddpm_devfit_attack",
    "TabDiff": "synthetic_apa_tabdiff_devfit_attack",
    "TabSyn": "synthetic_apa_tabsyn_devfit_attack",
    "TabbyFlow": "synthetic_apa_tabbyflow_devfit_attack",
}
VARIANT_SUFFIX = {"raw": "_raw_labeled.csv", "constraint_valid": "_constraint_valid.csv"}
DETECTORS = {
    "MLP":            (load_and_predict_mlp, DET_DIR / "MLP" / "output"),
    "TabTransformer": (load_and_predict_tabtransformer, DET_DIR / "TabTransformer" / "output"),
    "D2Former":       (load_and_predict_d2former, DET_DIR / "D2Former" / "output"),
}


def load_syn():
    out = {}
    for g, d in GEN_DIRS.items():
        out[g] = {}
        for variant, suffix in VARIANT_SUFFIX.items():
            path = d / f"{FNAME_STEM[g]}{suffix}"
            out[g][variant] = pd.read_csv(path) if path.exists() else None
    return out


def detector_recall_on_syn(syn_df, predict_fn, model_dir):
    """Recall = fraction of these (all-attack) rows NOT predicted Benign."""
    if syn_df is None or len(syn_df) == 0:
        return None
    out = predict_fn(model_dir, syn_df, LABEL_COL)
    classes = out["classes"]
    y_pred_str = np.array([classes[i] for i in out["y_pred"]])
    y_true_str = syn_df[LABEL_COL].values
    recall_overall = float((y_pred_str != BENIGN).mean())
    per_class = {}
    for c in sorted(set(y_true_str)):
        m = y_true_str == c
        per_class[c] = float((y_pred_str[m] != BENIGN).mean())
    return {"recall_overall": recall_overall, "per_class_recall": per_class, "n": int(len(syn_df))}


def main():
    dev_train = pd.read_csv(SPLITS_DIR / "APA_dev_train.csv")
    dev_val = pd.read_csv(SPLITS_DIR / "APA_dev_val.csv")
    test = pd.read_csv(SPLITS_DIR / "APA_test.csv")
    test_benign = test[test[LABEL_COL] == BENIGN]
    test_attack = test[test[LABEL_COL] != BENIGN]

    syn_by_generator = load_syn()

    print("=== Running corrected LOGO provenance analysis ===")
    results = run_full_logo("APA", dev_train, dev_val, test_benign, test_attack, syn_by_generator, FEATURE_COLS)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = results_to_csv(results, EVAL_DIR / "apa_logo_operating_points.csv")
    print(f"Saved {csv_path}")
    for r in results:
        print(f"  {r.held_out_generator:10s} {r.variant:18s} AUROC={r.auroc:.4f} AUPRC={r.auprc:.4f} "
              f"catch@1%={r.catch_rate.get(0.01, float('nan')):.4f} "
              f"obsFPR_benign@1%={r.observed_fpr_real_benign.get(0.01, float('nan')):.4f}"
              f"{'  [LOW SUPPORT]' if r.low_support else ''}")

    print("\n=== Detector recall on the SAME held-out-generator attack sets ===")
    det_recall = {}
    for det_name, (predict_fn, model_dir) in DETECTORS.items():
        det_recall[det_name] = {}
        for g in GEN_DIRS:
            det_recall[det_name][g] = {}
            for variant in ["raw", "constraint_valid"]:
                res = detector_recall_on_syn(syn_by_generator[g][variant], predict_fn, model_dir)
                det_recall[det_name][g][variant] = res
                if res:
                    print(f"  {det_name:15s} {g:10s} {variant:18s} recall={res['recall_overall']:.4f} n={res['n']}")

    with open(EVAL_DIR / "apa_detector_recall_on_logo_sets.json", "w") as f:
        json.dump(det_recall, f, indent=2)

    # Comparison table: per held-out generator (constraint-valid variant),
    # provenance catch rate @ 1% benign FPR + each detector's recall + n.
    rows = []
    by_gen = {r.held_out_generator: r for r in results if r.variant == "constraint_valid"}
    for g in GEN_DIRS:
        r = by_gen.get(g)
        row = {
            "held_out_generator": g,
            "provenance_catch_rate_at_1pct_fpr": r.catch_rate.get(0.01) if r else None,
            "n_valid_attack_samples": r.n_test_syn_attack if r else 0,
            "low_support": r.low_support if r else True,
        }
        for det_name in DETECTORS:
            cv = det_recall[det_name][g]["constraint_valid"]
            row[f"{det_name}_attack_recall"] = cv["recall_overall"] if cv else None
        rows.append(row)
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(EVAL_DIR / "apa_comparison_table.csv", index=False)
    print(f"\nSaved {EVAL_DIR / 'apa_comparison_table.csv'}")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
