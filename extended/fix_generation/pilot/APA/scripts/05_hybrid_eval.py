"""
05_hybrid_eval.py
------------------
Part E: hybrid generated-attack evaluation.

For each detector (MLP, TabTransformer, D2Former) x each generator x
{raw, constraint-valid} generated attacks, builds a hybrid test set =
held-out REAL benign flows (from APA_test.csv, the untouched 30%
partition -- never used for any training) + GENERATED attack flows
(fit only on the dev partition, per Part C), and reports:

  - real-benign false-positive rate (real benign flows classified as
    non-Benign)
  - generated-attack recall (per attack class, and macro over attack
    classes only)
  - generated-attack miss rate (1 - recall, i.e. attacks classified as
    Benign or as the wrong attack class)
  - hybrid balanced accuracy (macro recall over Benign + both attack
    classes, computed on the hybrid set)
  - macro-F1 on the hybrid set

Real benign flows are reused identically across every generator/variant
cell (same 22,680-row real-benign block from APA_test.csv every time) so
comparisons across generators isolate the generated-attack side only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

PILOT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PILOT_ROOT / "splits"
AUDIT_DIR = PILOT_ROOT / "audit"
GEN_DIR = PILOT_ROOT / "generators"
DET_DIR = PILOT_ROOT / "detectors"
EVAL_DIR = PILOT_ROOT / "eval"

sys.path.insert(0, str(PILOT_ROOT / "scripts"))
from inference_utils import load_and_predict_mlp, load_and_predict_tabtransformer, load_and_predict_d2former

with open(AUDIT_DIR / "FEATURE_COLS.json") as f:
    fc = json.load(f)
FEATURE_COLS, LABEL_COL = fc["feature_cols"], fc["label_col"]
ATTACK_CLASSES = ["DDoS-ACK", "DDoS-PSH-ACK"]
BENIGN_CLASS = "Benign"

DETECTORS = {
    "MLP":            (load_and_predict_mlp, DET_DIR / "MLP" / "output"),
    "TabTransformer": (load_and_predict_tabtransformer, DET_DIR / "TabTransformer" / "output"),
    "D2Former":       (load_and_predict_d2former, DET_DIR / "D2Former" / "output"),
}

GEN_FILES = {
    "CTGAN":     GEN_DIR / "CTGAN" / "output_perclass_devfit",
    "TabDDPM":   GEN_DIR / "TabDDPM" / "output_perclass_devfit",
    "TabDiff":   GEN_DIR / "TabDiff" / "output_perclass_devfit",
    "TabSyn":    GEN_DIR / "TabSyn" / "output_perclass_devfit",
    "TabbyFlow": GEN_DIR / "TabbyFlow-OT" / "output_perclass_devfit",
}
VARIANTS = {
    "raw":            "_raw_labeled.csv",
    "constraint_valid": "_constraint_valid.csv",
}
FNAME_STEM = {
    "CTGAN": "synthetic_apa_ctgan_devfit_attack",
    "TabDDPM": "synthetic_apa_tabddpm_devfit_attack",
    "TabDiff": "synthetic_apa_tabdiff_devfit_attack",
    "TabSyn": "synthetic_apa_tabsyn_devfit_attack",
    "TabbyFlow": "synthetic_apa_tabbyflow_devfit_attack",
}


def load_real_benign() -> pd.DataFrame:
    test_df = pd.read_csv(SPLITS_DIR / "APA_test.csv")
    return test_df[test_df[LABEL_COL] == BENIGN_CLASS].reset_index(drop=True)


def run_one(predict_fn, model_dir, hybrid_df) -> dict:
    out = predict_fn(model_dir, hybrid_df, LABEL_COL)
    y_true_str = hybrid_df[LABEL_COL].values  # ground-truth strings, same row order as input
    classes = out["classes"]
    y_pred_str = np.array([classes[i] for i in out["y_pred"]])

    is_benign = y_true_str == BENIGN_CLASS
    fpr = float((y_pred_str[is_benign] != BENIGN_CLASS).mean()) if is_benign.any() else float("nan")

    is_attack = ~is_benign
    per_class_recall = {}
    for c in ATTACK_CLASSES:
        m = y_true_str == c
        if m.any():
            per_class_recall[c] = float((y_pred_str[m] == c).mean())
    attack_recall_macro = float(np.mean(list(per_class_recall.values()))) if per_class_recall else float("nan")
    attack_miss_rate = 1.0 - attack_recall_macro if per_class_recall else float("nan")

    # hybrid balanced accuracy / macro-F1 over the classes present (Benign + attack classes)
    le_map = {c: i for i, c in enumerate(sorted(set(y_true_str) | {BENIGN_CLASS} | set(ATTACK_CLASSES)))}
    y_true_i = np.array([le_map[c] for c in y_true_str])
    y_pred_i = np.array([le_map.get(c, le_map[BENIGN_CLASS]) for c in y_pred_str])
    hybrid_ba = float(balanced_accuracy_score(y_true_i, y_pred_i))
    hybrid_macro_f1 = float(f1_score(y_true_i, y_pred_i, average="macro", zero_division=0))

    return {
        "n_benign": int(is_benign.sum()),
        "n_attack": int(is_attack.sum()),
        "real_benign_fpr": fpr,
        "per_attack_class_recall": per_class_recall,
        "generated_attack_recall_macro": attack_recall_macro,
        "generated_attack_miss_rate": attack_miss_rate,
        "hybrid_balanced_accuracy": hybrid_ba,
        "hybrid_macro_f1": hybrid_macro_f1,
    }


def main():
    real_benign = load_real_benign()
    print(f"Real held-out benign block: {len(real_benign)} rows (from APA_test.csv)")

    results = {}
    for det_name, (predict_fn, model_dir) in DETECTORS.items():
        if not model_dir.exists():
            print(f"[skip] {det_name}: model dir not found ({model_dir})")
            continue
        results[det_name] = {}
        for gen_name, gen_dir in GEN_FILES.items():
            results[det_name][gen_name] = {}
            for variant, suffix in VARIANTS.items():
                path = gen_dir / f"{FNAME_STEM[gen_name]}{suffix}"
                if not path.exists():
                    print(f"[skip] {det_name}/{gen_name}/{variant}: {path} not found")
                    continue
                attack_df = pd.read_csv(path)
                if len(attack_df) == 0:
                    print(f"[skip] {det_name}/{gen_name}/{variant}: 0 rows")
                    results[det_name][gen_name][variant] = {"n_attack": 0, "note": "empty constraint-valid set"}
                    continue
                hybrid_df = pd.concat([real_benign, attack_df], ignore_index=True)
                res = run_one(predict_fn, model_dir, hybrid_df)
                results[det_name][gen_name][variant] = res
                print(f"{det_name:15s} {gen_name:10s} {variant:18s} "
                      f"n_attack={res['n_attack']:6d} FPR={res['real_benign_fpr']:.4f} "
                      f"attack_recall={res['generated_attack_recall_macro']:.4f} "
                      f"hybrid_BA={res['hybrid_balanced_accuracy']:.4f}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVAL_DIR / "hybrid_eval_report.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
