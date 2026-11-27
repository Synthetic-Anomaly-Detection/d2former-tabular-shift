"""
05_bccc_logo_and_behavioral.py
---------------------------------
Parts D + E for BCCC, mirroring APA's 08_apa_logo_corrected.py.

Part D: leave-one-generator-out provenance filter (via
core/pilot_shared/provenance_logo.py -- same dev-only threshold
calibration methodology used for APA's corrected re-run: thresholds for
0.1%/1%/5% target FPR are chosen on real dev_val + a held-out slice of
the pooled OTHER-FOUR-generators' synthetic attacks, never touching the
held-out generator g or the real test partition; test-set FPR at each
threshold is then an observed outcome, not re-optimized).
  -> eval/bccc_logo_operating_points.csv

Part E: MLP / TabTransformer / D2Former recall on the SAME held-out-
generator constraint-valid attack sets used as Part D's LOGO test data
for that generator (same rows, per F.1-F.2 fairness requirements: same
feature columns, same generated-attack rows for every detector, no
per-model resampling).
  -> eval/bccc_behavioral_attack_recall.csv

Part G (partial): combined per-held-out-generator comparison table.
  -> eval/bccc_comparison_table.csv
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
    "CTGAN": "synthetic_bccc_ctgan_devfit_attack",
    "TabDDPM": "synthetic_bccc_tabddpm_devfit_attack",
    "TabDiff": "synthetic_bccc_tabdiff_devfit_attack",
    "TabSyn": "synthetic_bccc_tabsyn_devfit_attack",
    "TabbyFlow": "synthetic_bccc_tabbyflow_devfit_attack",
}
VARIANT_SUFFIX = {"raw": "_raw_labeled.csv", "constraint_valid": "_constraint_valid.csv"}
DETECTORS = {
    "MLP":            (load_and_predict_mlp, DET_DIR / "MLP" / "output"),
    "TabTransformer": (load_and_predict_tabtransformer, DET_DIR / "TabTransformer" / "output"),
    "D2Former":       (load_and_predict_d2former, DET_DIR / "D2Former" / "output"),
}
LOW_SUPPORT_THRESHOLD = 1000


def load_syn():
    out = {}
    for g, d in GEN_DIRS.items():
        out[g] = {}
        for variant, suffix in VARIANT_SUFFIX.items():
            path = d / f"{FNAME_STEM[g]}{suffix}"
            out[g][variant] = pd.read_csv(path) if path.exists() else None
            if out[g][variant] is not None:
                print(f"  loaded {g}/{variant}: {len(out[g][variant]):,} rows")
    return out


def detector_recall_on_syn(syn_df, predict_fn, model_dir):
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
    return {"recall_overall": recall_overall, "per_class_recall": per_class, "n": int(len(syn_df)),
            "low_support": len(syn_df) < LOW_SUPPORT_THRESHOLD}


def hybrid_balanced_accuracy(real_benign_df, syn_df, predict_fn, model_dir):
    from sklearn.metrics import balanced_accuracy_score
    hybrid = pd.concat([real_benign_df, syn_df], ignore_index=True)
    out = predict_fn(model_dir, hybrid, LABEL_COL)
    classes = out["classes"]
    y_pred_str = np.array([classes[i] for i in out["y_pred"]])
    y_true_str = hybrid[LABEL_COL].values
    le = {c: i for i, c in enumerate(sorted(set(y_true_str)))}
    y_true_i = [le[c] for c in y_true_str]
    y_pred_i = [le.get(c, le[BENIGN]) for c in y_pred_str]
    fpr = float((y_pred_str[y_true_str == BENIGN] != BENIGN).mean())
    return float(balanced_accuracy_score(y_true_i, y_pred_i)), fpr


def main():
    print("Loading real dev/test partitions ...")
    dev_train = pd.read_csv(SPLITS_DIR / "BCCC_dev_train.csv")
    dev_val = pd.read_csv(SPLITS_DIR / "BCCC_dev_val.csv")
    test = pd.read_csv(SPLITS_DIR / "BCCC_test.csv")
    test_benign = test[test[LABEL_COL] == BENIGN]
    test_attack = test[test[LABEL_COL] != BENIGN]
    print(f"  dev_train={len(dev_train):,} dev_val={len(dev_val):,} "
          f"test_benign={len(test_benign):,} test_attack={len(test_attack):,}")

    print("Loading synthetic generator outputs (raw_labeled + constraint_valid) ...")
    syn_by_generator = load_syn()

    print("\n=== Part D: LOGO provenance analysis ===")
    results = run_full_logo("BCCC", dev_train, dev_val, test_benign, test_attack, syn_by_generator, FEATURE_COLS)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = results_to_csv(results, EVAL_DIR / "bccc_logo_operating_points.csv")
    print(f"Saved {csv_path}")
    for r in results:
        print(f"  {r.held_out_generator:10s} {r.variant:18s} AUROC={r.auroc:.4f} AUPRC={r.auprc:.4f} "
              f"catch@1%={r.catch_rate.get(0.01, float('nan')):.4f} "
              f"obsFPR_benign@1%={r.observed_fpr_real_benign.get(0.01, float('nan')):.4f}"
              f"{'  [LOW SUPPORT]' if r.low_support else ''}")

    print("\n=== Part E: behavioral detector recall on the SAME held-out sets ===")
    det_recall = {}
    behavioral_rows = []
    for det_name, (predict_fn, model_dir) in DETECTORS.items():
        det_recall[det_name] = {}
        for g in GEN_DIRS:
            det_recall[det_name][g] = {}
            for variant in ["raw", "constraint_valid"]:
                syn_df = syn_by_generator[g][variant]
                res = detector_recall_on_syn(syn_df, predict_fn, model_dir)
                det_recall[det_name][g][variant] = res
                if res:
                    print(f"  {det_name:15s} {g:10s} {variant:18s} recall={res['recall_overall']:.4f} "
                          f"n={res['n']}{'  [LOW SUPPORT]' if res['low_support'] else ''}")
                    if variant == "constraint_valid":
                        ba, fpr = hybrid_balanced_accuracy(test_benign, syn_df, predict_fn, model_dir)
                        row = {
                            "detector": det_name, "held_out_generator": g,
                            "generated_attack_recall": res["recall_overall"],
                            "attack_miss_rate": 1.0 - res["recall_overall"],
                            "real_benign_fpr": fpr,
                            "hybrid_balanced_accuracy": ba,
                            "n_valid_attack_samples": res["n"],
                            "low_support": res["low_support"],
                        }
                        for cls, rec in res["per_class_recall"].items():
                            row[f"recall_{cls}"] = rec
                        behavioral_rows.append(row)

    with open(EVAL_DIR / "bccc_detector_recall_on_logo_sets.json", "w") as f:
        json.dump(det_recall, f, indent=2)
    behav_df = pd.DataFrame(behavioral_rows)
    behav_df.to_csv(EVAL_DIR / "bccc_behavioral_attack_recall.csv", index=False)
    print(f"\nSaved {EVAL_DIR / 'bccc_behavioral_attack_recall.csv'}")

    print("\n=== Combined comparison table (constraint-valid variant) ===")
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
    comp_df.to_csv(EVAL_DIR / "bccc_comparison_table.csv", index=False)
    print(comp_df.to_string(index=False))
    print(f"\nSaved {EVAL_DIR / 'bccc_comparison_table.csv'}")


if __name__ == "__main__":
    main()
