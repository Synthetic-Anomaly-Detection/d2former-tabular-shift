# -*- coding: utf-8 -*-
"""Train Random Forest detector on real data only (70% train / 30% test split)."""

import argparse
import copy
import os
import sys

SHARED_SRC = os.path.dirname(os.path.abspath(__file__))
if SHARED_SRC not in sys.path:
    sys.path.insert(0, SHARED_SRC)

import joblib
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

from detector_common import (
    set_seed, preprocess_train, compute_metrics,
    save_json, save_confusion, save_summary_csv,
)


def save_rf_oob_curve(out_dir, curve_rows):
    if not curve_rows:
        return
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(curve_rows)
    df.to_csv(os.path.join(out_dir, "training_loss.csv"), index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(df["n_estimators"], df["oob_error"])
    plt.xlabel("n_estimators")
    plt.ylabel("oob_error")
    plt.title("RF OOB Error Curve")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_curve.png"), dpi=160, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label_col", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_rows", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    set_seed(args.seed)

    real_df = pd.read_csv(args.real, low_memory=False, nrows=args.max_train_rows)
    X_train, X_test, y_train, y_test, le, scaler, feature_names, meta = preprocess_train(
        real_df, seed=args.seed, label_col_override=args.label_col
    )

    model = RandomForestClassifier(
        n_estimators=0,
        max_depth=None,
        min_samples_split=2,
        class_weight="balanced_subsample",
        bootstrap=True,
        oob_score=True,
        warm_start=True,
        n_jobs=-1,
        random_state=args.seed,
    )

    curve_rows = []
    best_model = None
    best_oob_error = float("inf")
    best_n_estimators = None
    for n_trees in [20, 40, 80, 120, 160, 200, 250, 300, 350, 400]:
        model.set_params(n_estimators=n_trees)
        model.fit(X_train, y_train)
        oob_error = 1.0 - float(model.oob_score_)
        curve_rows.append({"n_estimators": n_trees, "oob_error": oob_error})
        if oob_error < best_oob_error:
            best_oob_error = oob_error
            best_n_estimators = n_trees
            best_model = copy.deepcopy(model)

    if best_model is None:
        best_model = model

    pred_real = best_model.predict(X_test)
    metrics_real = compute_metrics(y_test, pred_real, le)

    joblib.dump(model, os.path.join(args.output, "model.joblib"))
    joblib.dump(best_model, os.path.join(args.output, "model_best.joblib"))
    save_json({
        "model_type": "rf",
        "selection_metric": "oob_error",
        "train_fraction": 0.7,
        "uses_internal_validation_split": False,
        "best_oob_error": float(best_oob_error),
        "best_n_estimators": int(best_n_estimators) if best_n_estimators is not None else None,
    }, os.path.join(args.output, "model_meta.json"))
    joblib.dump(scaler, os.path.join(args.output, "scaler.pkl"))
    joblib.dump(feature_names, os.path.join(args.output, "feature_names.pkl"))
    joblib.dump(list(le.classes_), os.path.join(args.output, "classes.pkl"))
    save_json(meta, os.path.join(args.output, "split_info.json"))
    save_json(metrics_real, os.path.join(args.output, "metrics_real.json"))
    save_confusion(metrics_real["confusion_matrix"], le.classes_, "RF: Real 30% test",
                   os.path.join(args.output, "cm_real.png"))
    save_rf_oob_curve(args.output, curve_rows)
    save_summary_csv(
        [{"split": "real_test_30", **{k: metrics_real[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}}],
        os.path.join(args.output, "summary_metrics.csv")
    )
    print(f"Saved RF outputs to {args.output}")


if __name__ == "__main__":
    main()
