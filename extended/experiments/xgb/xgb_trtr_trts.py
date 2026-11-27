"""Tuned XGBoost baseline under the standardized TRTR/TRTS protocol.

Same split manifests and the same preprocessing functions as the standardized MLP
(`preprocess_train_from_manifest` / `preprocess_eval_from_manifest`). Hyperparameters
are selected ONLY on real validation balanced accuracy (small grid + early stopping).
Class-balanced sample weights from the real training partition. Saved per-row
predictions on every synthetic set are reused as the real-trained "oracle" for the
synthetic-label validity analysis.
"""
import argparse, itertools, json, os, sys, time
import numpy as np, pandas as pd, joblib
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

R = "/path/to/repo/0508/"
sys.path[:0] = [R + "_shared_detector_src", R + "_shared_split_src"]
from detector_common import (preprocess_train_from_manifest, preprocess_eval_from_manifest,
                             compute_metrics, save_json, save_summary_csv)
from split_manifest import load_canonical, load_manifest_ids

GRID = {"max_depth": [6, 10], "learning_rate": [0.1, 0.05], "min_child_weight": [1, 5]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--synthetic", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max_train_rows", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.output, exist_ok=True)
    dev = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"

    real = load_canonical(a.dataset)
    tr, va, te = (load_manifest_ids(a.dataset, s) for s in ("train", "val", "test"))
    if a.max_train_rows and len(tr) > a.max_train_rows:  # same cap as MLP/TabTransformer on CIC
        tr = np.sort(np.random.default_rng(a.seed).choice(tr, a.max_train_rows, replace=False))
    Xtr, ytr, Xva, yva, Xte, yte, le, scaler, feats, meta = preprocess_train_from_manifest(
        real, tr, va, test_row_ids=te)
    w = compute_sample_weight("balanced", ytr)
    nc = len(le.classes_)

    best, log = None, []
    for md, lr, mcw in itertools.product(*GRID.values()):
        t0 = time.time()
        clf = xgb.XGBClassifier(n_estimators=2000, max_depth=md, learning_rate=lr, min_child_weight=mcw,
                                subsample=0.8, colsample_bytree=0.8, tree_method="hist", device=dev,
                                objective="multi:softprob" if nc > 2 else "binary:logistic",
                                eval_metric="mlogloss" if nc > 2 else "logloss",
                                early_stopping_rounds=50, random_state=a.seed)
        clf.fit(Xtr, ytr, sample_weight=w, eval_set=[(Xva, yva)], verbose=False)
        ba = balanced_accuracy_score(yva, clf.predict(Xva))
        log.append(dict(max_depth=md, learning_rate=lr, min_child_weight=mcw,
                        best_iteration=int(clf.best_iteration), val_ba=float(ba), sec=round(time.time() - t0, 1)))
        print(log[-1], flush=True)
        if best is None or ba > best[0]:
            best = (ba, clf, log[-1])
    clf = best[1]
    json.dump({"grid": log, "selected": best[2]}, open(os.path.join(a.output, "hparam_search.json"), "w"), indent=1)
    joblib.dump(clf, os.path.join(a.output, "xgb_model.joblib"))
    joblib.dump((feats, scaler, list(le.classes_)), os.path.join(a.output, "preproc.joblib"))

    rows, done_real = [], False
    for sp in a.synthetic:
        syn = pd.read_csv(sp, low_memory=False, on_bad_lines="skip")
        Xt, yt, Xs, ys, le2 = preprocess_eval_from_manifest(real, syn, feats, scaler, list(le.classes_), tr, te)
        if not done_real:
            m = compute_metrics(yt, clf.predict(Xt), le2); m["classes"] = list(le2.classes_)
            save_json(m, os.path.join(a.output, "metrics_real.json"))
            rows.append({"generator": "REAL_TEST_30", **{k: m[k] for k in ["accuracy", "balanced_accuracy", "macro_f1"]}})
            done_real = True
        g = os.path.splitext(os.path.basename(sp))[0]
        ps = clf.predict(Xs)
        m = compute_metrics(ys, ps, le2); m["classes"] = list(le2.classes_)
        save_json(m, os.path.join(a.output, f"metrics_{g}.json"))
        np.savez_compressed(os.path.join(a.output, f"oracle_pred_{g}.npz"), y_gen=ys, y_oracle=ps,
                            proba=clf.predict_proba(Xs).astype(np.float32))
        rows.append({"generator": g, **{k: m[k] for k in ["accuracy", "balanced_accuracy", "macro_f1"]}})
        print(rows[-1], flush=True)
    save_summary_csv(rows, os.path.join(a.output, "final_eval_summary.csv"))


if __name__ == "__main__":
    main()
