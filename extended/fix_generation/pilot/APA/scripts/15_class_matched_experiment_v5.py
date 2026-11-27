"""
15_class_matched_experiment_v5.py (APA)
---------------------------------------------
v5: class-matched LOGO provenance filtering using the ORIGINAL,
complete-real-dataset-fit generator outputs (NOT refit -- reused as-is,
per explicit user instruction). Structurally identical protocol to v4
(13_class_matched_experiment.py): same run_class_matched_cell from
provenance_class_matched.py, same saved/frozen behavioural detectors
(MLP/TabTransformer/D2Former) run WITHOUT retraining on the same v5
constraint-valid rows, same operational binary decision rule
(predicted_class != "Benign").

The only difference from v4 is the DATA SOURCE: v5's synthetic inputs
come from 14_check_validity_v5_original.py's output
(generators_v5_original/{gen}_v5_constraint_valid.csv), which wraps the
pre-pilot generator files that were fit on the COMPLETE real dataset
(train+val+test all together) -- NOT leakage-free. This is a disclosed,
deliberate property of v5 (reusing already-existing generator outputs
rather than refitting), not an oversight; every v5 output file carries
this caveat explicitly.

Outputs (new, non-overwriting -- does not touch any v3 or v4 file):
  eval/apa_authoritative_table_v5_class_matched.csv
  eval/apa_v5_per_class_detail.csv
  eval/apa_v5_training_count_audit.json
  eval/apa_v5_calibration_audit.csv
  eval/apa_v5_behavioral_comparison.csv
  eval/apa_v5_operational_comparison.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score

PILOT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PILOT_ROOT / "splits"
AUDIT_DIR = PILOT_ROOT / "audit"
GEN_DIR = PILOT_ROOT / "generators_v5_original"
DET_DIR = PILOT_ROOT / "detectors"
EVAL_DIR = PILOT_ROOT / "eval"

sys.path.insert(0, str(PILOT_ROOT.parent.parent / "pilot_shared"))
sys.path.insert(0, str(PILOT_ROOT / "scripts"))
from provenance_class_matched import run_class_matched_cell
from inference_utils import load_and_predict_mlp, load_and_predict_tabtransformer, load_and_predict_d2former

with open(AUDIT_DIR / "FEATURE_COLS.json") as f:
    fc = json.load(f)
FEATURE_COLS, LABEL_COL = fc["feature_cols"], fc["label_col"]
BENIGN = "Benign"

GENERATORS = ["CTGAN", "TabDDPM", "TabDiff", "TabSyn", "TabbyFlow"]
DETECTORS = {
    "MLP":            (load_and_predict_mlp, DET_DIR / "MLP" / "output"),
    "TabTransformer": (load_and_predict_tabtransformer, DET_DIR / "TabTransformer" / "output"),
    "D2Former":       (load_and_predict_d2former, DET_DIR / "D2Former" / "output"),
}


def load_valid_syn():
    out = {}
    for g in GENERATORS:
        p = GEN_DIR / f"{g}_v5_constraint_valid.csv"
        out[g] = pd.read_csv(p) if p.exists() else None
        if out[g] is not None:
            print(f"  loaded {g}: {len(out[g]):,} rows, classes={dict(out[g][LABEL_COL].value_counts())}")
        else:
            print(f"  [missing] {g}: {p} not found -- run 14_check_validity_v5_original.py first")
    return out


def behavioral_metrics(df, predict_fn, model_dir):
    out = predict_fn(model_dir, df, LABEL_COL)
    classes = out["classes"]
    y_pred_str = np.array([classes[i] for i in out["y_pred"]])
    y_true_str = df[LABEL_COL].values

    le = {c: i for i, c in enumerate(sorted(set(y_true_str) | set(y_pred_str)))}
    y_true_i = [le[c] for c in y_true_str]
    y_pred_i = [le[c] for c in y_pred_str]
    ba = float(balanced_accuracy_score(y_true_i, y_pred_i))
    macro_recall = float(recall_score(y_true_i, y_pred_i, average="macro", zero_division=0))

    benign_mask = y_true_str == BENIGN
    benign_recall = float((y_pred_str[benign_mask] == BENIGN).mean()) if benign_mask.any() else float("nan")
    attack_mask = ~benign_mask
    agg_attack_recall = float((y_pred_str[attack_mask] != BENIGN).mean()) if attack_mask.any() else float("nan")

    per_class_recall = {}
    for cls in sorted(set(y_true_str)):
        m = y_true_str == cls
        per_class_recall[cls] = float((y_pred_str[m] == cls).mean())

    return {
        "balanced_accuracy": ba, "macro_recall": macro_recall,
        "benign_recall": benign_recall, "aggregate_attack_recall": agg_attack_recall,
        "per_class_recall": per_class_recall,
    }


def main():
    real_dev_train = pd.read_csv(SPLITS_DIR / "APA_dev_train.csv")
    real_dev_val = pd.read_csv(SPLITS_DIR / "APA_dev_val.csv")
    real_test = pd.read_csv(SPLITS_DIR / "APA_test.csv")
    print(f"real_dev_train={len(real_dev_train):,} classes={dict(real_dev_train[LABEL_COL].value_counts())}")
    print(f"real_dev_val={len(real_dev_val):,} real_test={len(real_test):,}")

    print("\nLoading v5 (original, complete-data-fit) constraint-valid synthetic ...")
    syn_valid = load_valid_syn()

    results = {}
    for held_out in GENERATORS:
        if syn_valid[held_out] is None:
            print(f"[skip] {held_out}: no constraint-valid data")
            continue
        others = {g: df for g, df in syn_valid.items() if g != held_out and df is not None}
        print(f"\n=== Held out: {held_out} ===")
        res = run_class_matched_cell(
            "APA", held_out, real_dev_train, real_dev_val, real_test,
            syn_valid[held_out], others, FEATURE_COLS, LABEL_COL, target_fpr=0.01,
        )
        results[held_out] = res
        print(f"  threshold={res.threshold:.6f} achieved_calib_fpr_overall={res.achieved_calib_fpr_overall:.6f} "
              f"n_unique_calib_scores={res.n_calib_unique_scores}")
        print(f"  achieved_calib_fpr_per_class={res.achieved_calib_fpr_per_class}")
        print(f"  AUROC_overall={res.auroc_overall:.4f} AUROC_macro={res.auroc_macro_per_class:.4f} "
              f"AUROC_per_class={res.auroc_per_class}")
        print(f"  recall_overall={res.recall_overall:.4f} recall_per_class={res.recall_per_class}")
        print(f"  real_rejection_overall={res.real_rejection_overall:.4f} "
              f"real_rejection_per_class={res.real_rejection_per_class}")
        if res.calib_discreteness_note:
            print(f"  NOTE: {res.calib_discreteness_note}")

    print("\n=== Behavioral comparison (SAME saved detectors, no retraining) ===")
    behav = {}
    for det_name, (predict_fn, model_dir) in DETECTORS.items():
        behav[det_name] = {}
        for held_out in GENERATORS:
            if syn_valid[held_out] is None:
                continue
            m = behavioral_metrics(syn_valid[held_out], predict_fn, model_dir)
            behav[det_name][held_out] = m
            print(f"  {det_name}/{held_out}: BA={m['balanced_accuracy']:.4f} "
                  f"macro_recall={m['macro_recall']:.4f} benign_recall={m['benign_recall']:.4f} "
                  f"agg_attack_recall={m['aggregate_attack_recall']:.4f} per_class={m['per_class_recall']}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    auth_rows, per_class_rows, calib_rows = [], [], []
    for g, r in results.items():
        auth_rows.append({
            "held_out_generator": g,
            "n_test_syn_total": sum(r.n_test_syn_per_class.values()),
            "n_test_real_total": sum(r.n_test_real_per_class.values()),
            "threshold": r.threshold,
            "achieved_calib_fpr_overall": r.achieved_calib_fpr_overall,
            "auroc_overall": r.auroc_overall,
            "auroc_macro_per_class": r.auroc_macro_per_class,
            "recall_overall": r.recall_overall,
            "real_rejection_overall": r.real_rejection_overall,
            "n_train_real": r.n_train_real,
            "n_train_syn": r.n_train_syn,
            "generator_leakage_free": False,
        })
        for cls in set(r.n_test_syn_per_class) | set(r.n_test_real_per_class):
            per_class_rows.append({
                "held_out_generator": g, "native_class": cls,
                "n_test_syn": r.n_test_syn_per_class.get(cls, 0),
                "n_test_real": r.n_test_real_per_class.get(cls, 0),
                "auroc": r.auroc_per_class.get(cls),
                "recall_syn_origin": r.recall_per_class.get(cls),
                "real_rejection_rate": r.real_rejection_per_class.get(cls),
                "achieved_calib_fpr": r.achieved_calib_fpr_per_class.get(cls),
            })
        calib_rows.append({
            "held_out_generator": g, "threshold": r.threshold,
            "achieved_calib_fpr_overall": r.achieved_calib_fpr_overall,
            "n_unique_calib_scores": r.n_calib_unique_scores,
            "discreteness_note": r.calib_discreteness_note,
        })

    auth_df = pd.DataFrame(auth_rows)
    auth_df.to_csv(EVAL_DIR / "apa_authoritative_table_v5_class_matched.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(EVAL_DIR / "apa_v5_per_class_detail.csv", index=False)
    pd.DataFrame(calib_rows).to_csv(EVAL_DIR / "apa_v5_calibration_audit.csv", index=False)
    with open(EVAL_DIR / "apa_v5_training_count_audit.json", "w") as f:
        json.dump({g: r.training_count_audit for g, r in results.items()}, f, indent=2)

    behav_rows = []
    for det_name, per_gen in behav.items():
        for g, m in per_gen.items():
            row = {"detector": det_name, "held_out_generator": g,
                   "balanced_accuracy": m["balanced_accuracy"], "macro_recall": m["macro_recall"],
                   "benign_recall": m["benign_recall"], "aggregate_attack_recall": m["aggregate_attack_recall"]}
            for cls, rec in m["per_class_recall"].items():
                row[f"recall_{cls}"] = rec
            behav_rows.append(row)
    behav_df = pd.DataFrame(behav_rows)
    behav_df.to_csv(EVAL_DIR / "apa_v5_behavioral_comparison.csv", index=False)

    op_rows = []
    for g, r in results.items():
        non_benign_classes = [c for c in r.n_test_syn_per_class if c != BENIGN]
        n_attack_syn = sum(r.n_test_syn_per_class[c] for c in non_benign_classes)
        attack_recall_syn_provenance = (
            sum(r.recall_per_class[c] * r.n_test_syn_per_class[c] for c in non_benign_classes) / n_attack_syn
            if n_attack_syn else float("nan")
        )
        row = {
            "held_out_generator": g,
            "provenance_generated_attack_coverage": attack_recall_syn_provenance,
            "provenance_real_benign_rejection": r.real_rejection_per_class.get(BENIGN, float("nan")),
        }
        for det_name in DETECTORS:
            m = behav[det_name].get(g)
            if m:
                row[f"{det_name}_aggregate_attack_recall"] = m["aggregate_attack_recall"]
                row[f"{det_name}_benign_rejection"] = 1.0 - m["benign_recall"]
        op_rows.append(row)
    pd.DataFrame(op_rows).to_csv(EVAL_DIR / "apa_v5_operational_comparison.csv", index=False)

    print(f"\nSaved v5 outputs to {EVAL_DIR}")
    print(auth_df.to_string(index=False))


if __name__ == "__main__":
    main()
