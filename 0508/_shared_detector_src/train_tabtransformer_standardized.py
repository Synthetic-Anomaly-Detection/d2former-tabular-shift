# -*- coding: utf-8 -*-
"""
train_tabtransformer_standardized.py
--------------------------------------------
Standardized-protocol TabTransformer training. See
train_mlp_standardized.py for the full design rationale (identical
manifest-driven split + val-BA checkpoint selection); this file mirrors
it exactly except for the model class and its architecture flags. New
file -- does not modify or replace train_tabtransformer.py.
"""
import argparse
import os
import sys

SHARED_SRC = os.path.dirname(os.path.abspath(__file__))
if SHARED_SRC not in sys.path:
    sys.path.insert(0, SHARED_SRC)
SHARED_SPLIT_SRC = os.path.join(os.path.dirname(SHARED_SRC), "_shared_split_src")
if SHARED_SPLIT_SRC not in sys.path:
    sys.path.insert(0, SHARED_SPLIT_SRC)

import joblib
import numpy as np
import torch
import warnings

warnings.filterwarnings("ignore")

from detector_common import (
    set_seed, preprocess_train_from_manifest, compute_metrics,
    save_json, save_confusion, save_summary_csv, save_training_curve,
    predict_torch, train_torch_model_valselect, clean_df,
)
from train_tabtransformer import TabTransformer
from split_manifest import load_canonical, load_manifest_ids, join_by_row_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True,
                         choices=["APA", "SDN", "CICDDoS2019", "CRCDDoS2022", "BCCC"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=256)
    parser.add_argument("--max_train_rows", type=int, default=None,
                         help="Cap the TRAIN partition to this many rows (val/test untouched). "
                              "Preserves the original per-dataset recipe (e.g. CICDDoS2019's "
                              "--max_train_rows 500000) under the standardized protocol.")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    real_df = load_canonical(args.dataset)
    train_ids = load_manifest_ids(args.dataset, "train")
    val_ids = load_manifest_ids(args.dataset, "val")
    test_ids = load_manifest_ids(args.dataset, "test")
    if args.max_train_rows is not None and len(train_ids) > args.max_train_rows:
        _rng = np.random.default_rng(args.seed)
        train_ids = np.sort(_rng.choice(train_ids, size=args.max_train_rows, replace=False))
        print(f"[max_train_rows] capped train partition to {len(train_ids):,} rows "
              f"(seed={args.seed})")

    X_train, y_train, X_val, y_val, X_test, y_test, le, scaler, feature_names, meta = (
        preprocess_train_from_manifest(real_df, train_ids, val_ids, test_row_ids=test_ids)
    )

    model = TabTransformer(X_train.shape[1], len(le.classes_), d_model=args.d_model,
                            n_heads=args.n_heads, n_layers=args.n_layers, d_ff=args.d_ff)
    model, history = train_torch_model_valselect(
        model, X_train, y_train, X_val, y_val, seed=args.seed,
        batch_size=args.batch_size, max_epochs=args.epochs, patience=args.patience,
        lr=args.lr, weight_decay=args.weight_decay, device=device,
    )

    # X_test/y_test come from preprocess_train_from_manifest's SAME cleaned
    # frame that produced feature_names/scaler (never a second, separately-
    # scoped clean_df(test_df) call -- see train_mlp_standardized.py for why
    # that pattern silently corrupts features that are constant only within
    # the test partition).
    pred_test = predict_torch(model, X_test, batch_size=1024, device=device)
    metrics_test = compute_metrics(y_test, pred_test, le)

    state_dict = model.state_dict()
    torch.save(state_dict, os.path.join(args.output, "model.pt"))
    torch.save(state_dict, os.path.join(args.output, "model_best.pt"))
    save_training_curve(history, os.path.join(args.output, "training_curve.png"),
                         "TabTransformer training curve (standardized protocol)")
    save_json(history, os.path.join(args.output, "training_history.json"))
    save_json({
        "model_type": "tabtransformer",
        "protocol": "standardized_v1",
        "n_features": X_train.shape[1],
        "n_classes": len(le.classes_),
        "d_model": args.d_model, "n_heads": args.n_heads,
        "n_layers": args.n_layers, "d_ff": args.d_ff,
        "selection_metric": "val_balanced_accuracy",
        "patience": args.patience,
        "split_source": "manifest",
        "train_fraction_of_total": len(train_ids) / meta["n_real_total"],
        "val_fraction_of_total": len(val_ids) / meta["n_real_total"],
        "test_fraction_of_total": len(test_ids) / meta["n_real_total"],
        "best_val_balanced_accuracy": max(history["val_balanced_accuracy"]),
        "best_artifact": "model_best.pt",
    }, os.path.join(args.output, "model_meta.json"))
    joblib.dump(scaler, os.path.join(args.output, "scaler.pkl"))
    joblib.dump(feature_names, os.path.join(args.output, "feature_names.pkl"))
    joblib.dump(list(le.classes_), os.path.join(args.output, "classes.pkl"))
    save_json(meta, os.path.join(args.output, "split_info.json"))
    save_json(metrics_test, os.path.join(args.output, "metrics_real_test.json"))
    save_confusion(metrics_test["confusion_matrix"], le.classes_,
                    "TabTransformer (standardized): Real test partition",
                    os.path.join(args.output, "cm_real_test.png"))
    save_summary_csv(
        [{"split": "real_test_standardized",
          **{k: metrics_test[k] for k in
             ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
              "macro_f1", "weighted_f1"]}}],
        os.path.join(args.output, "summary_metrics.csv")
    )
    print(f"Saved standardized-protocol TabTransformer outputs to {args.output}")
    print(f"  best_val_BA={max(history['val_balanced_accuracy']):.4f}  "
          f"test_BA={metrics_test['balanced_accuracy']:.4f}  "
          f"epochs_run={len(history['train_loss'])}")


if __name__ == "__main__":
    main()
