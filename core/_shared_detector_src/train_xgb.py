# -*- coding: utf-8 -*-
"""Train XGBoost detector on real data only (70% train / 30% test split)."""

import argparse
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
from xgboost import XGBClassifier

from detector_common import (
    set_seed, preprocess_train, compute_metrics,
    save_json, save_confusion, save_summary_csv,
)


def save_xgb_training_curve(model, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    evals = model.evals_result() if hasattr(model, "evals_result") else {}
    if not evals:
        return

    rows = []
    plt.figure(figsize=(8, 5))
    for split_name, metrics in evals.items():
        for metric_name, values in metrics.items():
            for i, v in enumerate(values, start=1):
                rows.append({"round": i, "split": split_name, "metric": metric_name, "value": float(v)})
            plt.plot(range(1, len(values) + 1), values, label=f"{split_name}:{metric_name}")

    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "training_loss.csv"), index=False)
        plt.xlabel("boosting_round")
        plt.ylabel("metric")
        plt.title("XGB Training Curve")
        plt.legend()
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

    n_classes = len(le.classes_)
    model = XGBClassifier(
        n_estimators=400,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob" if n_classes > 2 else "binary:logistic",
        eval_metric="mlogloss" if n_classes > 2 else "logloss",
        tree_method="hist",
        random_state=args.seed,
        n_jobs=8,
    )
    model.fit(X_train, y_train, eval_set=[(X_train, y_train)], verbose=False)

    pred_real = model.predict(X_test)
    metrics_real = compute_metrics(y_test, pred_real, le)

    joblib.dump(model, os.path.join(args.output, "model.joblib"))
    joblib.dump(model, os.path.join(args.output, "model_best.joblib"))
    save_json({
        "model_type": "xgb",
        "selection_metric": "train_logloss_curve",
        "train_fraction": 0.7,
        "uses_internal_validation_split": False,
        "best_artifact": "model_best.joblib",
        "note": "XGB fits on the full 0.7 real training split and stores that trained model as the best checkpoint artifact.",
    }, os.path.join(args.output, "model_meta.json"))
    joblib.dump(scaler, os.path.join(args.output, "scaler.pkl"))
    joblib.dump(feature_names, os.path.join(args.output, "feature_names.pkl"))
    joblib.dump(list(le.classes_), os.path.join(args.output, "classes.pkl"))
    save_json(meta, os.path.join(args.output, "split_info.json"))
    save_json(metrics_real, os.path.join(args.output, "metrics_real.json"))
    save_confusion(metrics_real["confusion_matrix"], le.classes_, "XGB: Real 30% test",
                   os.path.join(args.output, "cm_real.png"))
    save_xgb_training_curve(model, args.output)
    save_summary_csv(
        [{"split": "real_test_30", **{k: metrics_real[k] for k in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]}}],
        os.path.join(args.output, "summary_metrics.csv")
    )
    print(f"Saved XGB outputs to {args.output}")


if __name__ == "__main__":
    main()
