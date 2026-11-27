"""
06_provenance_filter.py
--------------------------
Part F: provenance-filter baselines (closed-world + leave-one-generator-out).

Positive class = generated attack flow. Negative class = any REAL flow
(benign or attack). Trained only on development real data + the
dev-fit-only generated attacks from Part C; the untouched real test
partition (APA_test.csv) is used ONLY for FPR evaluation, never for
training or threshold selection.

Leakage rules enforced by construction:
  - Real-origin training rows come only from APA_dev.csv (dev_train_idx
    subset specifically, so the SAME real rows never appear in both
    provenance-filter training and the dev_val-based threshold tuning).
  - Real-origin FPR evaluation rows come only from APA_test.csv (disjoint
    from APA_dev.csv by construction -- see split_manifest.json).
  - The blocking threshold (for TPR@FPR operating points) is chosen on
    APA_dev_val.csv (real) + a held-out slice of dev-fit generated
    attacks, never on APA_test.csv.

Closed-world: train on real (dev_train) + synthetic-attack-from-generator-g
(a train-fraction slice of g's dev-fit output), test on real (test) +
synthetic-attack-from-generator-g (the held-out remainder of g's output).

Leave-one-generator-out (LOGO): train on real (dev_train) + synthetic-
attack pooled from 4 generators, test on real (test) + synthetic-attack
from the 5th (excluded) generator. Repeated once per held-out generator.

Run separately on {raw, constraint-valid} generated attacks (per Part F's
"raw" and "constraint-valid" requirement).

Reports per cell: AUROC, AUPRC, generated-attack catch rate (TPR at the
tuned operating threshold), FPR on real benign, FPR on real attacks,
and TPR at FPR = 0.1%, 1%, 5% (computed directly off the ROC curve, no
retraining needed per operating point).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from xgboost import XGBClassifier

PILOT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PILOT_ROOT / "splits"
AUDIT_DIR = PILOT_ROOT / "audit"
GEN_DIR = PILOT_ROOT / "generators"
PROV_DIR = PILOT_ROOT / "provenance"

with open(AUDIT_DIR / "FEATURE_COLS.json") as f:
    fc = json.load(f)
FEATURE_COLS, LABEL_COL = fc["feature_cols"], fc["label_col"]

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

SEED = 42
TPR_AT_FPR_TARGETS = [0.001, 0.01, 0.05]


def load_syn(gen_name, variant):
    path = GEN_FILES[gen_name] / f"{FNAME_STEM[gen_name]}{VARIANT_SUFFIX[variant]}"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df[FEATURE_COLS] if len(df) else None


def load_real():
    dev_train = pd.read_csv(SPLITS_DIR / "APA_dev_train.csv")[FEATURE_COLS]
    dev_val = pd.read_csv(SPLITS_DIR / "APA_dev_val.csv")[FEATURE_COLS]
    test = pd.read_csv(SPLITS_DIR / "APA_test.csv")
    test_feats = test[FEATURE_COLS]
    test_labels = test[LABEL_COL]
    return dev_train, dev_val, test_feats, test_labels


def fit_filter(X_train, y_train):
    clf = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        eval_metric="logloss",
    )
    clf.fit(X_train, y_train)
    return clf


def tune_threshold(clf, X_val_real, X_val_syn):
    """Threshold tuned on development data ONLY (dev_val real + a held-out
    slice of synthetic attacks), targeting FPR<=1% on real dev_val while
    maximizing catch rate. Returns the chosen probability threshold."""
    X = pd.concat([X_val_real, X_val_syn], ignore_index=True)
    y = np.array([0] * len(X_val_real) + [1] * len(X_val_syn))
    proba = clf.predict_proba(X)[:, 1]
    fpr, tpr, thr = roc_curve(y, proba)
    # smallest threshold achieving FPR <= 1% on this dev-only calibration set
    idx = np.where(fpr <= 0.01)[0]
    chosen = thr[idx[-1]] if len(idx) else thr[np.argmin(fpr)]
    return float(chosen)


def eval_filter(clf, threshold, X_test_real_benign, X_test_real_attack, X_test_syn):
    out = {}
    proba_syn = clf.predict_proba(X_test_syn)[:, 1]
    proba_rb = clf.predict_proba(X_test_real_benign)[:, 1]
    proba_ra = clf.predict_proba(X_test_real_attack)[:, 1] if len(X_test_real_attack) else np.array([])

    y_all = np.array([0] * len(X_test_real_benign) + [0] * len(X_test_real_attack) + [1] * len(X_test_syn))
    p_all = np.concatenate([proba_rb, proba_ra, proba_syn]) if len(proba_ra) else np.concatenate([proba_rb, proba_syn])

    out["auroc"] = float(roc_auc_score(y_all, p_all))
    out["auprc"] = float(average_precision_score(y_all, p_all))
    out["generated_attack_catch_rate_at_threshold"] = float((proba_syn >= threshold).mean())
    out["fpr_real_benign_at_threshold"] = float((proba_rb >= threshold).mean())
    out["fpr_real_attack_at_threshold"] = float((proba_ra >= threshold).mean()) if len(proba_ra) else None

    fpr_curve, tpr_curve, _ = roc_curve(y_all, p_all)
    for target in TPR_AT_FPR_TARGETS:
        idx = np.searchsorted(fpr_curve, target, side="right") - 1
        idx = max(idx, 0)
        out[f"tpr_at_fpr_{target}"] = float(tpr_curve[idx])

    out["n_real_benign"] = int(len(X_test_real_benign))
    out["n_real_attack"] = int(len(X_test_real_attack))
    out["n_syn_attack"] = int(len(X_test_syn))
    out["threshold"] = float(threshold)
    return out


def closed_world(variant):
    dev_train, dev_val, test_feats, test_labels = load_real()
    results = {}
    for gen_name in GEN_FILES:
        syn = load_syn(gen_name, variant)
        if syn is None or len(syn) < 20:
            results[gen_name] = {"note": f"insufficient {variant} rows for generator {gen_name}"}
            continue
        n = len(syn)
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(n)
        n_train = int(n * 0.5)
        n_val = int(n * 0.15)
        syn_train = syn.iloc[perm[:n_train]]
        syn_val = syn.iloc[perm[n_train:n_train + n_val]]
        syn_test = syn.iloc[perm[n_train + n_val:]]

        X_train = pd.concat([dev_train, syn_train], ignore_index=True)
        y_train = np.array([0] * len(dev_train) + [1] * len(syn_train))
        clf = fit_filter(X_train, y_train)
        threshold = tune_threshold(clf, dev_val, syn_val)

        test_rb = test_feats[test_labels == "Benign"]
        test_ra = test_feats[test_labels != "Benign"]
        results[gen_name] = eval_filter(clf, threshold, test_rb, test_ra, syn_test)
    return results


def leave_one_generator_out(variant):
    dev_train, dev_val, test_feats, test_labels = load_real()
    all_syn = {g: load_syn(g, variant) for g in GEN_FILES}
    results = {}
    for held_out in GEN_FILES:
        others = {g: s for g, s in all_syn.items() if g != held_out and s is not None and len(s) >= 20}
        if all_syn[held_out] is None or len(all_syn[held_out]) < 20 or not others:
            results[held_out] = {"note": f"insufficient {variant} rows to run LOGO for held-out={held_out}"}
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
        syn_test = all_syn[held_out]  # entire held-out generator's output is the LOGO test set

        X_train = pd.concat([dev_train, syn_train], ignore_index=True)
        y_train = np.array([0] * len(dev_train) + [1] * len(syn_train))
        clf = fit_filter(X_train, y_train)
        threshold = tune_threshold(clf, dev_val, syn_val)

        test_rb = test_feats[test_labels == "Benign"]
        test_ra = test_feats[test_labels != "Benign"]
        results[held_out] = eval_filter(clf, threshold, test_rb, test_ra, syn_test)
    return results


def main():
    PROV_DIR.mkdir(parents=True, exist_ok=True)
    report = {"closed_world": {}, "leave_one_generator_out": {}}
    for variant in ["raw", "constraint_valid"]:
        print(f"=== Closed-world, {variant} ===")
        cw = closed_world(variant)
        report["closed_world"][variant] = cw
        for g, r in cw.items():
            if "note" in r:
                print(f"  {g}: {r['note']}")
            else:
                print(f"  {g}: AUROC={r['auroc']:.4f} catch_rate={r['generated_attack_catch_rate_at_threshold']:.4f} "
                      f"FPR_benign={r['fpr_real_benign_at_threshold']:.4f}")

        print(f"=== Leave-one-generator-out, {variant} ===")
        logo = leave_one_generator_out(variant)
        report["leave_one_generator_out"][variant] = logo
        for g, r in logo.items():
            if "note" in r:
                print(f"  held_out={g}: {r['note']}")
            else:
                print(f"  held_out={g}: AUROC={r['auroc']:.4f} catch_rate={r['generated_attack_catch_rate_at_threshold']:.4f} "
                      f"FPR_benign={r['fpr_real_benign_at_threshold']:.4f}")

    out_path = PROV_DIR / "provenance_filter_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
